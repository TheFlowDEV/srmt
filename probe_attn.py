"""Inspect cross-attention and replay the longest stationary pair encounter in a sector SRMT rollout."""
import argparse
import json
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from sample_factory.algo.utils.rl_utils import prepare_and_normalize_obs
from sample_factory.utils.attr_dict import AttrDict

from diag_sector import initial_state, load_policy, make_env, policy_step
from env.custom_maps import MAPS_REGISTRY
from srmt.preprocessing import PreprocessorConfig, ProgressReward


DEFAULT_EXPERIMENT = Path("/content/drive/MyDrive/SRMT/experiments/srmt_new_comm_architecture_5_agents_sector")
DEFAULT_CHECKPOINT = DEFAULT_EXPERIMENT / "checkpoint_p0" / "checkpoint_000012152_3888640.pth"
DIRECTIONS = {(0, 0): "WAIT", (-1, 0): "N", (1, 0): "S", (0, -1): "W", (0, 1): "E"}
SECTORS = ("NW", "N", "NE", "W", "self", "E", "SW", "S", "SE", "far")


class AttentionProbe:
    """Observe the actual eager GPT-2 cross-attention used by the project's Transformers 4.43."""
    def __init__(self, core, layer, hooks):
        block = core.core_transformer[layer]
        hooks.enter_context(core.sector_embed.register_forward_pre_hook(self.sector_hook))
        hooks.enter_context(block.crossattention.attn_dropout.register_forward_hook(self.weights_hook))
        hooks.enter_context(block.ln_cross_attn.register_forward_pre_hook(self.residual_hook))
        hooks.enter_context(block.crossattention.register_forward_hook(self.output_hook))
        self.weights = None

    def sector_hook(self, module, args):
        self.sectors = args[0]

    def weights_hook(self, module, args, output):
        self.weights = output[:, :, -1, :].mean(dim=1)

    def residual_hook(self, module, args):
        self.residual_norm = args[0][:, -1].norm(dim=-1)

    def output_hook(self, module, args, output):
        self.norm_ratio = output[0][:, -1].norm(dim=-1) / self.residual_norm.clamp_min(1e-8)

    def read(self):
        if self.weights is None:
            raise RuntimeError("Веса cross-attention недоступны. Для этого зонда нужен GPT-2 eager attention.")
        weights = self.weights.cpu().numpy()
        self.weights = None
        return weights, self.sectors.cpu().numpy(), self.norm_ratio.cpu().numpy()


@dataclass
class Step:
    xy: np.ndarray
    goals: np.ndarray
    after: np.ndarray
    probs: np.ndarray
    actions: np.ndarray
    requested_xy: np.ndarray
    blocked: np.ndarray
    weights: np.ndarray


@dataclass
class Encounter:
    pair: tuple
    start: int
    end: int       # exclusive
    hits: list     # (step, cell for agent i, cell for agent j)


def longest_encounter(frames, walls):
    """Require a recorded pair conflict, or report an adjacent stationary pair as a fallback."""
    best = fallback = None
    for i, j in combinations(range(len(frames[0].xy)), 2):
        current = None
        for t, frame in enumerate(frames):
            a, b = frame.xy[[i, j]]
            da, db = frame.requested_xy[[i, j]]
            gap = np.abs(a - b).sum()
            stationary = np.array_equal(frame.xy[[i, j]], frame.after[[i, j]])
            shared = (gap == 2 and frame.blocked[[i, j]].all() and np.array_equal(da, db)
                      and not walls[tuple(da)] and not (frame.xy == da).all(axis=1).any())
            occupied = gap == 1 and ((frame.blocked[i] and np.array_equal(da, b))
                                     or (frame.blocked[j] and np.array_equal(db, a)))
            # After contesting a free cell, include immobile WAIT steps at the same positions.
            if not stationary or not (gap == 1 or shared or current is not None):
                current = None
                continue
            if current is None:
                current = Encounter((i, j), t, t, [])
            current.end = t + 1
            if shared or occupied:
                current.hits.append((t, da if shared else b, db if shared else a))
            length = current.end - current.start
            if current.hits:
                if best is None or length > best.end - best.start:
                    best = current
            elif gap == 1 and (fallback is None or length > fallback.end - fallback.start):
                fallback = current
    return best if best is not None else fallback


def attention_summary(rows, intents, role_norm):
    data = np.concatenate(rows)
    near = data[:, 3] > 0
    print(f"Решения с ближним соседом {near.sum()}/{len(near)}. "
          f"Средняя норма intent {np.mean(intents):.2f}, средняя норма sector_embed {role_norm:.2f}.")
    if near.any():
        own, close, far, n_close, ratio = data[near].T
        print(f"Вес на self {own.mean():.3f}, на всех ближних {close.mean():.3f}, "
              f"на всех дальних {far.mean():.3f}, на один ближний слот {(close.sum()/n_close.sum()):.3f}. "
              f"Норма выхода cross-attention / норма residual {ratio.mean():.3f}.")


def print_encounter(event, frames, walls, moves, border, trace_steps):
    if event is None:
        print("Парной остановки по критериям зонда не было.")
        return
    i, j = event.pair
    start, end = event.start, event.end
    first = event.hits[0][0] if event.hits else start
    print(f"Агенты {i} и {j} стоят {end-start} тактов, t={start}..{end-1}. "
          f"Тактов с подтверждённым конфликтом этой пары {len(event.hits)}.")
    if event.hits:
        print(f"Первый конфликт t={first}. Повтор на следующем такте после собственного заблокированного запроса:")
        for index, agent in enumerate(event.pair):
            retries, top_retries, probabilities = 0, 0, []
            for t, *cells in event.hits:
                frame = frames[t]
                if (t+1 >= len(frames) or not frame.blocked[agent]
                        or not np.array_equal(frame.requested_xy[agent], cells[index])):
                    continue
                action = frame.actions[agent]
                following = frames[t+1]
                probabilities.append(following.probs[agent, action])
                top_retries += int(following.probs[agent].argmax() == action)
                retries += int(following.actions[agent] == action)
            if probabilities:
                print(f"  агент {agent}: тот же ход был argmax {top_retries}/{len(probabilities)}, "
                      f"выбран {retries}/{len(probabilities)}, средняя P повтора {np.mean(probabilities):.3f}.")
            else:
                print(f"  агент {agent}: нет собственного блокированного запроса с наблюдаемым следующим шагом.")
    else:
        print("Это соседство двух неподвижных агентов. Запроса в клетку соседа или спора за клетку не зафиксировано.")
    # Include the first collision, its aftermath, the end of the stall and the next action.
    times = {start, end-1, *range(first-1, min(first+trace_steps, end))}
    if start > 0:
        times.add(start-1)
    if end < len(frames):
        times.add(end)
    focus = {t: (cell_i, cell_j) for t, cell_i, cell_j in event.hits}
    default_cells = focus[first] if event.hits else (frames[start].xy[j], frames[start].xy[i])
    distance = ProgressReward(walls, moves, [], [])
    names = [DIRECTIONS[tuple(move)] for move in moves]
    print("t agent xy->xy' goal top/request block | P(клетка конфликта) P(WAIT) P(отступить) | "
          "attn[сосед] | " + " ".join(names))
    wait = names.index("WAIT")
    for t in sorted(v for v in times if 0 <= v < len(frames)):
        frame = frames[t]
        for agent, peer, focus_cell in zip((i, j), (j, i), focus.get(t, default_cells)):
            xy = frame.xy[agent]
            goal = tuple(frame.goals[agent])
            next_cells = xy + moves
            probs = frame.probs[agent]
            current_d = distance.distance_to_target(xy, goal)
            retreat = 0.0
            occupied = set(map(tuple, frame.xy))
            for cell, p in zip(next_cells, probs):
                target = tuple(cell)
                if target in occupied or walls[target]:
                    continue
                d = distance.distance_to_target(cell, goal)
                if current_d is not None and d is not None and d > current_d:
                    retreat += p
            direction = np.flatnonzero((next_cells == focus_cell).all(axis=1))
            p_conflict = f"{probs[direction[0]]:.3f}" if len(direction) and direction[0] != wait else "-"
            fmt = lambda cell: tuple(int(v) for v in cell - border)
            print(f"{t:3} {agent} {fmt(xy)}->{fmt(frame.after[agent])} {fmt(frame.goals[agent])} "
                  f"{names[probs.argmax()]}/{names[frame.actions[agent]]} {int(frame.blocked[agent])} | "
                  f"{p_conflict:>5} {probs[wait]:.3f} {retreat:.3f} | {frame.weights[agent,peer]:.3f} | "
                  + " ".join(f"{p:.3f}" for p in probs))


def message_tests(model, probe, head, state, ids, frame, previous_frame, reader, sender, action, moves, border):
    """Change only what one reader receives from one sender, keeping pre-action history fixed."""
    core = model.core
    n = len(frame.xy)
    names = [DIRECTIONS[tuple(move)] for move in moves]
    p0, next_state, _ = policy_step(model, head, state, ids)
    weights, sectors, _ = probe.read()
    baseline = p0.cpu().numpy()
    np.testing.assert_allclose(baseline, frame.probs, atol=2e-6, rtol=1e-5)
    np.testing.assert_allclose(weights, frame.weights, atol=2e-6, rtol=1e-5)
    actual = int(sectors[reader, sender])
    step = int(ids[0, 2])
    current = next_state["global_memory"].reshape(n, n, -1)[reader, sender]
    print(f"\nПодмены t={step}, читатель {reader} {tuple(frame.xy[reader]-border)}, "
          f"отправитель {sender} {tuple(frame.xy[sender]-border)}, сектор {SECTORS[actual]}.")
    if previous_frame is not None:
        previous = state["global_memory"].reshape(n, n, -1)[reader, sender]
        print(f"Цель отправителя t-1 → t: {tuple(previous_frame.goals[sender]-border)} → "
              f"{tuple(frame.goals[sender]-border)}. Изменение intent ||v(t)-v(t-1)||={float((current-previous).norm()):.3f}, "
              f"cos={float(torch.nn.functional.cosine_similarity(current, previous, dim=0)):.4f}.")
    print(f"вариант | P({names[action]}) | изменение, п.п. | attn[{sender}] | argmax")
    def report(label, p, attn):
        row = p[reader]
        print(f"{label:20} {row[action]:.6f} {(row[action]-baseline[reader,action])*100:+.3f} "
              f"{attn[reader,sender]:.5f} {names[int(row.argmax())]}")

    report("исходное решение", baseline, weights)
    other_readers = np.arange(n) != reader
    def measure(label):
        p, _, _ = policy_step(model, head, state, ids)
        attn, _, _ = probe.read()
        p = p.cpu().numpy()
        np.testing.assert_allclose(p[other_readers], baseline[other_readers], atol=2e-6, rtol=1e-5)
        report(label, p, attn)

    for sector, label in enumerate(SECTORS):
        if sector in (4, actual):
            continue
        def replace_sector(module, args):
            changed = args[0].clone()
            changed[reader, sender] = sector
            return (changed,)
        with core.sector_embed.register_forward_pre_hook(replace_sector):
            measure("sector=" + label)

    if previous_frame is None:
        print("t=0: предшествующего сообщения нет.")
        return
    gather = core._gather_global_memory
    def previous_intent(*args, **kwargs):
        messages, indices = gather(*args, **kwargs)
        torch.testing.assert_close(messages[reader, sender], current)
        changed = messages.clone()
        changed[reader, sender] = previous
        return changed, indices
    with patch.object(core, "_gather_global_memory", previous_intent):
        measure(f"intent с t={step-1}")


def replay_probes(model, cfg, args, frames, heads, event, moves, walls, border):
    n = len(frames[0].xy)
    queries = set()
    if 0 < args.probe_step < len(frames) and n > 4:
        south = next(i for i, move in enumerate(moves) if tuple(move) == (1, 0))
        queries.add((args.probe_step, 3, 4, south))
    if event and event.hits:
        t, *cells = event.hits[0]
        for reader, sender, cell in zip(event.pair, event.pair[::-1], cells):
            delta = cell - frames[t].xy[reader]
            action = int(np.flatnonzero((moves == delta).all(axis=1))[0])
            queries.add((t, reader, sender, action))
    # Also test a genuine goal change directly preceding two requests for a free cell.
    for t in range(1, len(frames)):
        f = frames[t]
        changed = (f.goals != frames[t-1].goals).any(axis=1)
        found = False
        for sender in np.flatnonzero(changed & f.blocked):
            target = f.requested_xy[sender]
            if walls[tuple(target)] or (f.xy == target).all(axis=1).any():
                continue
            for reader in np.flatnonzero(f.blocked & (f.requested_xy == target).all(axis=1)):
                if reader != sender:
                    queries.add((t, reader, sender, f.actions[reader]))
                    found = True
        if found:
            print(f"Оспаривание клетки сразу после смены цели отправителя обнаружено при t={t}.")
            break
    if not queries:
        print("Столкновения с предшествующим intent и запрошенного шага в записи нет.")
        return
    state = initial_state(cfg, n, model.core.layer_size, args.device)
    ids = torch.ones(n, n+3, device=args.device)
    ids[:, 1] = torch.arange(n, device=args.device)
    with ExitStack() as hooks:
        probe = AttentionProbe(model.core, args.layer, hooks)
        for t in range(max(q[0] for q in queries)+1):
            ids[:, 2] = t
            for step, reader, sender, action in sorted(queries):
                if step == t:
                    message_tests(model, probe, heads[t], state, ids, frames[t], frames[t-1] if t else None,
                                  reader, sender, action, moves, border)
            _, state, _ = policy_step(model, heads[t], state, ids)


def try_one_yield(env, model, cfg, seed, args, frames, event):
    """Replay the prefix, arbitrate one free-cell contest, then release the policy."""
    if not event or not event.hits:
        return
    t, cell, other_cell = event.hits[0]
    if not np.array_equal(cell, other_cell):
        print("Первая коллизия пары произошла с занятой клеткой. Однократный пропуск здесь неприменим.")
        return
    original = frames[t]
    bidders = np.flatnonzero((original.requested_xy == cell).all(axis=1))
    n = len(original.actions)
    wait = list(map(tuple, env.unwrapped.grid_config.MOVES)).index((0, 0))
    for winner in bidders:
        obs, _ = env.reset(seed=seed)
        ids = torch.ones(n, n+3, device=args.device)
        ids[:, 1] = torch.arange(n, device=args.device)
        state = initial_state(cfg, n, model.core.layer_size, args.device)
        total = 0
        for step, frame in enumerate(frames):
            ids[:, 2] = step
            batch = {k: np.stack([o[k] for o in obs]) for k in env.observation_space.spaces}
            head = model.forward_head(prepare_and_normalize_obs(model, batch))
            p, state, _ = policy_step(model, head, state, ids)
            actions = p.argmax(dim=1).cpu().numpy()
            if step <= t:
                np.testing.assert_array_equal(actions, frame.actions)
            if step == t:
                np.testing.assert_array_equal(env.unwrapped.grid.get_agents_xy(), frame.xy)
                np.testing.assert_array_equal(env.unwrapped.grid.get_targets_xy(), frame.goals)
                actions[bidders[bidders != winner]] = wait
            obs, _, done, truncated, infos = env.step(actions.tolist())
            if step == t:
                np.testing.assert_array_equal(env.unwrapped.grid.get_agents_xy()[winner], cell)
            total += sum(env.unwrapped.is_on_goal)
            if all(done) or all(truncated):
                break
        rate = total / (step+1)
        metric = infos[0].get("metrics", {}).get("avg_throughput")
        if metric is not None:
            np.testing.assert_allclose(rate, metric)
        print(f"Одно вмешательство t={t}, прошёл агент {winner}; итог {total}/{step+1} = {rate:.5f}.")


@torch.inference_mode()
def run_episode(env, model, cfg, seed, mode, args):
    obs, _ = env.reset(seed=seed)
    base = env.unwrapped
    n = len(obs)
    moves = np.asarray(base.grid_config.MOVES)
    walls = base.grid.get_obstacles()
    ids = torch.ones(n, n + 3, device=args.device)
    ids[:, 1] = torch.arange(n, device=args.device)
    state = initial_state(cfg, n, model.core.layer_size, args.device)
    rng = np.random.default_rng(seed)
    frames, rows, intents = [], [], []
    heads = []
    deliveries = 0
    horizon = base.grid_config.max_episode_steps
    with ExitStack() as hooks:
        probe = AttentionProbe(model.core, args.layer, hooks)
        for t in range(min(args.steps or horizon, horizon)):
            ids[:, 2] = t
            batch = {k: np.stack([o[k] for o in obs]) for k in env.observation_space.spaces}
            head = model.forward_head(prepare_and_normalize_obs(model, batch))
            if mode == "argmax":
                heads.append(head)
            probs, state, writers = policy_step(model, head, state, ids)
            if writers is None or not torch.equal(writers, ids[:, 1].long().expand(n, n)):
                raise RuntimeError("Слот памяти расходится с индексом отправителя. Веса по соседям неоднозначны.")
            weights, sectors, ratio = probe.read()
            near = (sectors != 4) & (sectors != 9)
            rows.append(np.column_stack(((weights*(sectors == 4)).sum(1), (weights*near).sum(1),
                                         (weights*(sectors == 9)).sum(1), near.sum(1), ratio)))
            intents.append(state["global_memory"][0].reshape(n, -1).norm(dim=-1).mean().item())
            p = probs.cpu().numpy().astype(float)
            if mode == "argmax":
                actions = p.argmax(axis=1)
            else:
                actions = np.array([rng.choice(len(row), p=row/row.sum()) for row in p])
            xy = np.asarray(base.grid.get_agents_xy())
            goals = np.asarray(base.grid.get_targets_xy())
            obs, _, terminated, truncated, infos = env.step(actions.tolist())
            frames.append(Step(xy, goals, np.asarray(base.grid.get_agents_xy()), p, actions,
                               xy + moves[actions], np.array([info["step_collision"] for info in infos]), weights))
            deliveries += sum(base.is_on_goal)
            if all(terminated) or all(truncated):
                break
    rate = deliveries / len(frames)
    official = infos[0].get("metrics", {}).get("avg_throughput")
    if official is not None and not np.isclose(rate, official):
        raise RuntimeError(f"Расхождение с метрикой среды: {rate} и {official}.")
    print(f"\n{base.grid_config.map_name} seed={seed} {mode}: {deliveries}/{len(frames)} "
          f"= {rate:.5f} доставок/такт, step_collision={np.mean([f.blocked for f in frames]):.1%}.")
    role_norm = model.core.sector_embed.weight.detach().norm(dim=-1).mean().item()
    attention_summary(rows, intents, role_norm)
    event = longest_encounter(frames, walls)
    print_encounter(event, frames, walls, moves, base.grid_config.obs_radius, args.trace_steps)
    if heads:
        replay_probes(model, cfg, args, frames, heads, event, moves, walls, base.grid_config.obs_radius)
        if args.try_yield:
            try_one_yield(env, model, cfg, seed, args, frames, event)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--exp_dir", type=Path, help="Directory containing config.json if weights were copied out")
    parser.add_argument("--maps", nargs="+", default=["warehouse-2route-20-vertical"])
    parser.add_argument("--seeds", "--seed", type=int, nargs="+", default=[1000])
    parser.add_argument("--mode", choices=("argmax", "stochastic", "both"), default="both")
    parser.add_argument("--steps", type=int, help="Limit the rollout (by default use the entire episode)")
    parser.add_argument("--trace-steps", type=int, default=5, help="Steps to print starting at the first pair collision")
    parser.add_argument("--probe-step", type=int, default=141, help="Also probe P(S) for reader 3 and sender 4 at this argmax step")
    parser.add_argument("--try-yield", action="store_true", help="Test each winner at the first free-cell contest of the selected argmax stall")
    parser.add_argument("--layer", type=int, default=0, help="Zero-based cross-attention layer")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if (args.steps is not None and args.steps < 1) or args.trace_steps < 1 or min(args.seeds) < 0:
        parser.error("Число шагов должно быть положительным, seed — неотрицательным.")
    path = args.ckpt.expanduser().resolve()
    if not path.is_file():
        parser.error(f"Чекпойнт не найден. Укажи --ckpt: {path}")
    exp = args.exp_dir or next((p for p in path.parents if (p / "config.json").is_file()), None)
    if exp is None or not (exp / "config.json").is_file():
        parser.error("Укажи --exp_dir с config.json этого чекпойнта.")
    cfg = AttrDict(json.loads((exp / "config.json").read_text(encoding="utf-8-sig")))
    grid = cfg.environment["grid_config"]
    if grid["on_target"] != "restart" or grid["collision_system"] != "block_both":
        parser.error("Разбор конфликтов рассчитан на lifelong restart и block_both.")
    for name in args.maps:
        if name not in MAPS_REGISTRY:
            parser.error(f"Неизвестная карта: {name}")
    print(f"Чекпойнт {path}\nСлой cross-attention {args.layer}, t начинается с 0. "
          "P(отступить) суммирует ходы в свободные сейчас клетки с ростом BFS-расстояния до своей цели.", flush=True)
    modes = ("argmax", "stochastic") if args.mode == "both" else (args.mode,)
    pre = PreprocessorConfig(**cfg.preprocessing)
    model = None
    for name in args.maps:
        env = make_env(cfg, name, pre)
        try:
            if model is None:
                model = load_policy(cfg, env, path, args.device)
                model.core.num_agents = grid["num_agents"]
                if not (model.core.sync_comm and model.core.use_global_memory):
                    parser.error("Нужен чекпойнт с синхронной общей памятью.")
                if not 0 <= args.layer < len(model.core.core_transformer):
                    parser.error(f"--layer должен быть от 0 до {len(model.core.core_transformer)-1}.")
            for seed in args.seeds:
                for mode in modes:
                    run_episode(env, model, cfg, seed, mode, args)
        finally:
            env.close()


if __name__ == "__main__":
    main()
