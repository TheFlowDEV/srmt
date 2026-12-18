"""Compare two-agent Bottleneck rollouts with and without partner cross-attention."""

import argparse
from contextlib import contextmanager
from pathlib import Path
import re
from statistics import mean

import numpy as np
import torch

from example import create_custom_env
from sample_factory.algo.utils.rl_utils import prepare_and_normalize_obs
from sample_factory.utils.attr_dict import AttrDict
from srmt.inference import AttnCoreMemInference, AttnCoreMemInferenceConfig
from srmt.preprocessing import follower_preprocessor


@contextmanager
def mask_partner(core):
    saved = [(block, block.forward) for block in core.core_transformer]

    def wrap(original):
        def forward(*args, **kwargs):
            mask = kwargs.get("encoder_attention_mask")
            mask = args[0].new_zeros((2, 1, 1, 2)) if mask is None else mask.clone()
            if mask.shape != (2, 1, 1, 2) or kwargs["encoder_hidden_states"].shape[
                :2
            ] != (2, 2):
                raise ValueError(
                    "This probe needs two reader rows and two memory slots."
                )
            limit = torch.finfo(mask.dtype).min
            mask[0, 0, 0, 1] = limit
            mask[1, 0, 0, 0] = limit
            return original(*args, **{**kwargs, "encoder_attention_mask": mask})

        return forward

    try:
        for block, original in saved:
            block.forward = wrap(original)
        yield
    finally:
        for block, original in saved:
            block.forward = original


def facing_in_corridor(observations):
    for observation in observations:
        walls, agents = observation["obs"][:2]
        mid = walls.shape[0] // 2
        if not (walls[mid, mid - 1] < 0 and walls[mid, mid + 1] < 0):
            return False
        if not any(
            agents[row, mid] > 0 for row in range(agents.shape[0]) if row != mid
        ):
            return False
    return True


def policy_logits(algo, observations, previous):
    rnn, own, shared, history = previous
    obs = AttrDict(algo.transform_dict_observations(observations))
    head = algo.net.forward_head(prepare_and_normalize_obs(algo.net, obs))
    out, _, _ = algo.net.forward_core(
        head,
        rnn,
        agent_memory=own,
        global_memory=shared,
        history_seq=history,
        env_agent_buffer_rollout_info=algo.env_agent_buffer_rollout_info,
    )
    return algo.net.forward_tail(out, values_only=False, sample_actions=False)[
        "action_logits"
    ]


def relative_probabilities(logits, forward):
    probs = torch.as_tensor(logits).double().softmax(-1).cpu().numpy()
    return np.asarray(
        [[p[f], p[3 - f], p[0], p[3] + p[4]] for p, f in zip(probs, forward)]
    )


def symmetry_stats(probabilities):
    gap = np.abs(probabilities[0] - probabilities[1]).sum() * 0.5
    both_forward = probabilities[:, 0].prod()
    return [float(gap), float(both_forward), *probabilities[:, 0]]


@torch.inference_mode()
def run_trial(algo, config, map_name, seed, capture):
    scenario = argparse.Namespace(
        map_name=f"^{re.escape(map_name)}$", seed=seed, animation=False
    )
    env = follower_preprocessor(create_custom_env(scenario), config)
    try:
        algo.algo_cfg.seed = seed
        algo.reset_states()
        obs, _ = env.reset(seed=seed)
        forward = [2 if x["target_xy"][0] > 0 else 1 for x in obs]
        infos = None
        blocked = mutual = step = 0
        probes = []
        while True:
            step += 1
            previous = (
                algo.rnn_states,
                algo.agent_memory,
                algo.global_memory,
                algo.history_seq,
            )
            actions, result = algo.act(obs, infos=infos)
            if (
                capture
                and len(probes) < 4
                and previous[2] is not None
                and facing_in_corridor(obs)
            ):
                original = np.asarray(result["action_logits"])
                reproduced = policy_logits(algo, obs, previous).cpu().numpy()
                np.testing.assert_allclose(reproduced, original, atol=5e-5, rtol=0)
                with mask_partner(algo.net.core):
                    changed = policy_logits(algo, obs, previous)
                    if not probes:
                        altered = previous[2].clone().view(2, 2, -1)
                        altered[0, 1, ::2].add_(8)
                        altered[1, 0, ::2].sub_(8)
                        perturbed = (
                            previous[0],
                            previous[1],
                            altered.flatten(1),
                            previous[3],
                        )
                        torch.testing.assert_close(
                            policy_logits(algo, obs, perturbed),
                            changed,
                            atol=1e-5,
                            rtol=0,
                        )
                probes.append(
                    [
                        symmetry_stats(relative_probabilities(original, forward)),
                        symmetry_stats(relative_probabilities(changed, forward)),
                    ]
                )

            obs, _, done, truncated, infos = env.step(actions.tolist())
            clashes = [bool(agent["step_collision"]) for agent in infos]
            blocked += int(any(clashes))
            mutual += int(all(clashes))
            if all(done) or all(truncated):
                return (
                    int(all(x["on_goal"] for x in infos)),
                    step,
                    blocked,
                    mutual,
                ), probes
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--checkpoint")
    parser.add_argument("--lengths", nargs="+", type=int, default=[30, 40, 50])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--yield-maps", action="store_true")
    args = parser.parse_args()

    weights_dir = args.experiment / "checkpoint_p0"
    if args.checkpoint:
        ckpt = weights_dir / args.checkpoint
        if not ckpt.is_file():
            parser.error(f"Checkpoint does not exist: {ckpt}")
    else:
        weights = sorted(weights_dir.glob("best_*.pth"))
        if not weights:
            parser.error(f"No best checkpoint in {weights_dir}")
        ckpt = weights[-1]

    torch.set_num_threads(1)
    config = AttnCoreMemInferenceConfig(
        path_to_weights=str(args.experiment),
        custom_path_to_weights=str(ckpt),
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    algo = AttnCoreMemInference(config)
    if not algo.cfg.use_global_memory or algo.env_num_agents != 2:
        parser.error("The checkpoint needs shared memory and two agents.")
    print(f"ABLAT checkpoint={ckpt.name} device={algo.device}", flush=True)
    scenarios = [
        (f"bottlenecks9-v_corr-{n}_len", seed)
        for n in args.lengths
        for seed in args.seeds
    ]
    if args.yield_maps:
        scenarios += [
            (f"bottlenecks9-v-yield-5-{side}", args.seeds[0])
            for side in ("top", "bottom")
        ]
    pairs = []
    for map_name, seed in scenarios:
        full, probes = run_trial(algo, config, map_name, seed, capture=True)
        with mask_partner(algo.net.core):
            masked, _ = run_trial(algo, config, map_name, seed, capture=False)
        quick = np.mean(probes, axis=0).round(4).tolist() if probes else None
        print(
            f"ABLAT {map_name.removeprefix('bottlenecks9-v')}/{seed} full={full} masked={masked}",
            flush=True,
        )
        print(f"REPLAY n={len(probes)} [TV,pBoth,pA,pB]={quick}", flush=True)
        pairs.append((full, masked))
    for index, name in enumerate(("full", "masked")):
        rows = [pair[index] for pair in pairs]
        solved = [row[1] for row in rows if row[0]]
        print(
            f"TOTAL {name} CSR={sum(row[0] for row in rows)}/{len(rows)} "
            f"successful_steps={round(mean(solved), 1) if solved else None} "
            f"blocked={sum(row[2] for row in rows)} mutual={sum(row[3] for row in rows)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
