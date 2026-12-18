"""Evaluate lifelong SRMT on matched warehouse instances and probe its sector messages."""
import argparse
import json
import re
from collections import Counter, defaultdict
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from env.create_env import create_env_base
from env.custom_maps import MAPS_REGISTRY
from sample_factory.algo.utils.rl_utils import prepare_and_normalize_obs
from sample_factory.model.actor_critic import create_actor_critic
from sample_factory.model.model_utils import get_rnn_size
from sample_factory.utils.attr_dict import AttrDict
from srmt.preprocessing import PreprocessorConfig, ProgressReward, wrap_preprocessors
from srmt.register_training_utils import register_custom_core, register_custom_model
from srmt.training_config import EnvironmentBtlnck


def make_env(cfg, name, preprocess):
    settings = deepcopy(cfg.environment)
    settings["with_animation"] = False
    settings["grid_config"]["map_name"] = "^" + re.escape(name) + "$"
    env = create_env_base(EnvironmentBtlnck(**settings))
    if preprocess:
        env = wrap_preprocessors(env, preprocess, auto_reset=False)
    return env


def ghost_deliveries(base):
    """Consume this isolated reset's real per-agent goal streams at shortest-path speed."""
    grid = base.grid
    positions, targets = grid.get_agents_xy(), grid.get_targets_xy()
    distance = ProgressReward(grid.get_obstacles(), base.grid_config.MOVES, positions, targets)
    count = 0
    for i, (position, target) in enumerate(zip(positions, targets)):
        elapsed = 0
        while elapsed < base.grid_config.max_episode_steps:
            d = distance.distance_to_target(position, tuple(target))
            if d is None:
                break
            elapsed += max(1, d)  # Even an already occupied new goal needs one env.step.
            if elapsed > base.grid_config.max_episode_steps:
                break
            count += 1
            position = grid.positions_xy[i] = tuple(target)
            target = base._generate_new_target(i)
    return count


def load_policy(cfg, env, path, device):
    register_custom_model()
    register_custom_core()
    model = create_actor_critic(cfg, env.observation_space, env.action_space)
    # Training checkpoints contain optimizer and NumPy metadata. Only load one's own runs.
    state = torch.load(path, map_location="cpu", weights_only=False)["model"]
    if not model.core.use_sector_comm or "core.sector_embed.weight" not in state:
        raise ValueError(f"Нужен секторный чекпойнт. Проверь config.json и веса {path}.")
    model.load_state_dict(state, strict=True)
    model.model_to_device(device)
    return model.eval()


def initial_state(cfg, n, hidden, device):
    def zeros(width):
        return torch.zeros(n, width, device=device)

    return dict(rnn_states=zeros(get_rnn_size(cfg)),
                agent_memory=zeros(hidden) if cfg.core_memory else None,
                global_memory=zeros(n * hidden) if cfg.use_global_memory else None,
                history_seq=zeros(cfg.rollout * hidden) if cfg.attn_core else None)


def policy_step(model, head, state, ids):
    out, rn, extra = model.forward_core(head, **state, env_agent_buffer_rollout_info=ids)
    logits = model.forward_tail(out, values_only=False, sample_actions=False)["action_logits"]
    next_state = dict(rnn_states=rn, agent_memory=extra["agent_new_memory"],
                      global_memory=extra["new_global_memory"], history_seq=extra["new_history_seq"])
    return logits.softmax(-1), next_state, extra["global_state_indices"]


def peer_permutation(n, device):
    # In lifelong environments every agent is active until the horizon.
    rows = np.tile(np.arange(n), (n, 1))
    for reader in range(n):
        peers = np.flatnonzero(np.arange(n) != reader)
        rows[reader, peers] = np.roll(peers, -1)
    return torch.as_tensor(rows, device=device)


def probe(model, head, state, ids, probs, sectors, perm, positions, stats, counts):
    core = model.core
    xy = np.asarray(positions)
    delta = xy[None, :, :] - xy[:, None, :]
    expected = (np.sign(delta[..., 0]) + 1) * 3 + np.sign(delta[..., 1]) + 1
    expected[np.abs(delta).max(-1) > core.near_radius] = 9
    counts["slots"] += expected.size
    counts["sector_errors"] += np.count_nonzero(sectors.cpu().numpy() != expected)

    near = ((sectors != 4) & (sectors != 9)).any(1)
    counts["sampled"] += len(near)
    counts["near"] += int(near.sum())
    if not near.any():
        return

    # Permuting labels and permuting intents are inverse tests of the same binding.
    # Use rows with a changed label assignment for both, to exclude no-op permutations.
    swapped = sectors.gather(1, perm)
    changed = near & (swapped != sectors).any(1)
    far = torch.where(sectors == 4, sectors, torch.full_like(sectors, 9))
    original_gather = core._gather_global_memory

    def swap_messages(*args, **kwargs):
        messages, indices = original_gather(*args, **kwargs)
        return messages.gather(1, perm.unsqueeze(-1).expand_as(messages)), indices

    for name, selected in (("near_to_far", near), ("sector_swap", changed), ("intent_swap", changed)):
        if not selected.any():
            continue
        with ExitStack() as stack:
            if name == "intent_swap":
                stack.enter_context(patch.object(core, "_gather_global_memory", swap_messages))
            else:
                replacement = far if name == "near_to_far" else swapped
                stack.enter_context(core.sector_embed.register_forward_pre_hook(
                    lambda module, args: (replacement,)))
            altered, _, _ = policy_step(model, head, state, ids)
        diff = (altered - probs).abs().amax(-1)[selected]
        stats[name].extend(diff.cpu().tolist())
        counts[name] += int((altered.argmax(-1) != probs.argmax(-1))[selected].sum())


@torch.inference_mode()
def evaluate_episode(cfg, env, model, seed, mode, interval, device, stats, counts):
    obs, _ = env.reset(seed=seed)
    base = env.unwrapped
    n = len(obs)
    if obs[0]["obs"].shape != env.observation_space["obs"].shape:
        raise ValueError("Actual observation shape disagrees with observation_space; check both radii.")
    state = initial_state(cfg, n, model.core.layer_size, device)
    ids = torch.ones(n, n + 3, device=device)
    ids[:, 1] = torch.arange(n, device=device)
    perm = peer_permutation(n, device)
    rng = np.random.default_rng(seed)
    deliveries = 0
    for step in range(base.grid_config.max_episode_steps):
        ids[:, 2] = step
        batch = {k: np.stack([o[k] for o in obs]) for k in env.observation_space.spaces}
        head = model.forward_head(prepare_and_normalize_obs(model, batch))
        do_probe = (mode == "argmax" and model.core.use_sector_comm and step % interval == 0)
        recorded = []
        with ExitStack() as stack:
            if do_probe:
                def capture(module, args):
                    recorded.append(args[0])
                stack.enter_context(model.core.sector_embed.register_forward_pre_hook(capture))
            probs, next_state, writers = policy_step(model, head, state, ids)
        before = np.asarray(base.grid.get_agents_xy())
        if do_probe:
            # One row per agent, in environment order. Compare the core's actual gather
            # indices to that order even when multiple agents have the same sector.
            expected_writers = torch.arange(n, device=device).expand(n, n)
            counts["writer_errors"] += int((writers != expected_writers).sum())
            probe(model, head, state, ids, probs, recorded[0], perm, before, stats, counts)
        if mode == "argmax":
            actions = probs.argmax(-1).cpu().numpy()
        else:
            p = probs.cpu().numpy().astype(float)
            actions = np.array([rng.choice(len(row), p=row / row.sum()) for row in p])
        obs, _, terminated, truncated, infos = env.step(actions.tolist())
        state = next_state
        moved = (np.asarray(base.grid.get_agents_xy()) != before).any(1)
        counts["decisions"] += n
        counts["wait"] += np.count_nonzero(actions == 0)
        counts["blocked"] += sum(bool(info["step_collision"]) for info in infos)
        counts["failed_move"] += np.count_nonzero((actions != 0) & ~moved)
        deliveries += sum(base.is_on_goal)
        if all(terminated) or all(truncated):
            rate = deliveries / (step + 1)
            metric = infos[0].get("metrics", {}).get("avg_throughput")
            if metric is not None and not np.isclose(metric, rate):
                raise RuntimeError(f"Delivery rate {rate} disagrees with POGEMA metric {metric}.")
            return rate
    raise RuntimeError("Environment did not finish at its configured horizon.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp_dir", type=Path, help="Experiment containing config.json")
    parser.add_argument("--ckpt", type=Path, help="Exact .pth; its experiment is inferred if --exp_dir is omitted")
    parser.add_argument("--episodes", type=int, default=17, help="Total cases per mode, maps round-robin")
    parser.add_argument("--seed", type=int, default=1000, help="First reset seed on each map")
    parser.add_argument("--probe-every", type=int, default=8)
    parser.add_argument("--ghost-only", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.episodes, args.probe_every) < 1 or args.seed < 0:
        parser.error("Use positive --episodes and --probe-every, and a nonnegative --seed.")
    if args.ckpt is not None:
        args.ckpt = args.ckpt.expanduser().resolve()
        if not args.ckpt.is_file():
            parser.error(f"Чекпойнт не найден: {args.ckpt}")
        if args.exp_dir is None:
            args.exp_dir = next((p for p in args.ckpt.parents if (p / "config.json").is_file()), None)
    if args.exp_dir is None or not (args.exp_dir / "config.json").is_file():
        parser.error("Укажи --exp_dir с config.json или --ckpt внутри папки эксперимента.")
    cfg = AttrDict(json.loads((args.exp_dir / "config.json").read_text(encoding="utf-8-sig")))
    settings = cfg.environment["grid_config"]
    if settings["on_target"] != "restart" or not cfg.environment.get("use_maps", True):
        parser.error("This diagnostic requires lifelong restart with registered maps.")
    names = [n for n in sorted(MAPS_REGISTRY) if re.match(settings["map_name"], n)]
    if not names:
        parser.error(f"No registered maps match {settings['map_name']!r}.")
    cases = [(names[i % len(names)], args.seed + i // len(names)) for i in range(args.episodes)]
    pre = PreprocessorConfig(**cfg.preprocessing)
    if pre.network_input_radius > settings["obs_radius"]:
        parser.error("network_input_radius exceeds the available obs_radius.")
    results = defaultdict(lambda: defaultdict(list))
    stats = defaultdict(list)
    counters = defaultdict(Counter)
    modes = [] if args.ghost_only else ["stochastic", "argmax"]
    model = None
    path = args.ckpt
    if modes and path is None:
        checkpoint_dir = args.exp_dir / "checkpoint_p0"
        paths = sorted(checkpoint_dir.glob("best_*.pth")) or sorted(checkpoint_dir.glob("checkpoint_*.pth"))
        if not paths:
            parser.error(f"No checkpoint in {checkpoint_dir}. Supply --ckpt or --ghost-only.")
        path = paths[-1]
    print(f"{len(cases)} cases, {len(set(n for n, _ in cases))}/{len(names)} maps, "
          f"agents={settings['num_agents']}, collision={settings['collision_system']}, "
          f"obs_radius={settings['obs_radius']}, network_input_radius={pre.network_input_radius}, "
          f"sector={pre.include_sector_comm}, near_radius={pre.near_radius}, "
          f"goal_dist={pre.include_dist_to_goal}, record_progress_reward={pre.record_progress_reward}", flush=True)
    for name in dict.fromkeys(n for n, _ in cases):
        ghost = make_env(cfg, name, None)
        env = make_env(cfg, name, pre) if modes else None
        try:
            if env is not None and model is None:
                model = load_policy(cfg, env, path, args.device)
                model.core.num_agents = settings["num_agents"]
                if model.core.use_sector_comm and not (model.core.sync_comm and model.core.use_global_memory):
                    parser.error("Sector probes require sync_comm and use_global_memory.")
                print(f"checkpoint={path.resolve()}, obs={env.observation_space['obs'].shape}, "
                      f"history={cfg.rollout if cfg.attn_core else 0}", flush=True)
                if model.core.use_sector_comm:
                    print("sector_embed norms [NW N NE W self E SW S SE far]:",
                          model.core.sector_embed.weight.detach().norm(dim=1).cpu().numpy().round(2))
            for _, seed in (case for case in cases if case[0] == name):
                ghost.reset(seed=seed)
                base = ghost.unwrapped
                upper = ghost_deliveries(base) / base.grid_config.max_episode_steps
                results[name]["ghost"].append(upper)
                for mode in modes:
                    rate = evaluate_episode(cfg, env, model, seed, mode, args.probe_every, args.device,
                                            stats, counters[mode])
                    if rate > upper + 1e-8:
                        raise RuntimeError(f"{name}, seed {seed}: policy exceeded matched ghost bound.")
                    results[name][mode].append(rate)
            print(name, " ".join(f"{k}={np.mean(v):.4f}" for k, v in results[name].items()), flush=True)
        finally:
            ghost.close()
            if env is not None:
                env.close()
    def mean(mode):
        return np.mean([rate for item in results.values() for rate in item[mode]])

    upper = mean("ghost")
    print(f"Ghost upper bound on these cases: {upper:.5f} deliveries/step")
    for mode in modes:
        c = counters[mode]
        rate = mean(mode)
        ratio = f"{100 * rate / upper:.1f}%" if upper else "n/a"
        print(f"{mode}: avg_throughput={rate:.5f}, fraction of ghost={ratio}, "
              f"WAIT={c['wait']/c['decisions']:.1%}, step_collision={c['blocked']/c['decisions']:.1%}, "
              f"failed non-WAIT={c['failed_move']/c['decisions']:.1%} of all decisions")
    if model is not None and model.core.use_sector_comm:
        c = counters["argmax"]
        print(f"Nearby peer: {c['near']}/{c['sampled']} sampled readers. "
              f"Wrong memory writers: {c['writer_errors']}/{c['slots']}. "
              f"Sector IDs inconsistent with true positions: {c['sector_errors']}/{c['slots']}.")
        for key in ("near_to_far", "sector_swap", "intent_swap"):
            values = stats[key]
            if values:
                print(f"{key}: mean max|delta p|={np.mean(values):.5f}, p90={np.percentile(values, 90):.5f}, "
                      f"argmax flips={c[key]}/{len(values)} ({c[key]/len(values):.2%})")
            else:
                print(f"{key}: no eligible reader states")


if __name__ == "__main__":
    main()
