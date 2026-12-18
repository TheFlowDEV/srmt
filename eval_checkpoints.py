import argparse
import json
import re
from itertools import product
from pathlib import Path
from shutil import copy2
from statistics import mean
from tempfile import TemporaryDirectory


def find_checkpoints(experiments):
    patterns = ("best_*.pth", "checkpoint_*.pth", "milestones/checkpoint_*.pth")
    for experiment in experiments:
        directory = experiment / "checkpoint_p0"
        checkpoints = sorted(
            {path for pattern in patterns for path in directory.glob(pattern)}
        )
        if not checkpoints:
            raise ValueError(f"No checkpoints found in {directory}")
        yield from checkpoints


def score(episodes):
    successes = [episode["makespan"] for episode in episodes if episode["CSR"] == 1]
    return len(successes), mean(successes) if successes else float("inf")


def find_experiment(checkpoint):
    for parent in checkpoint.parents:
        if (parent / "config.json").is_file():
            return parent
    raise ValueError(f"No experiment config.json found above {checkpoint}")


def archive_winner(checkpoint, destination, successes, makespan, scenarios):
    if destination.exists():
        raise FileExistsError(f"Winner directory already exists: {destination}")
    experiment = find_experiment(checkpoint)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        archive = Path(directory) / "winner"
        weights_dir = archive / "checkpoint_p0"
        weights_dir.mkdir(parents=True)
        copy2(checkpoint, weights_dir / checkpoint.name)
        copy2(experiment / "config.json", archive / "config.json")
        report = {
            "checkpoint": checkpoint.name,
            "source": str(checkpoint),
            "CSR": successes / len(scenarios),
            "successes": successes,
            "mean_successful_makespan": makespan,
            "scenarios": [{"map": name, "seed": seed} for name, seed in scenarios],
        }
        (archive / "validation.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        archive.rename(destination)


def evaluate(checkpoint, scenarios, device):
    from env.custom_maps import MAPS_REGISTRY
    from example import create_custom_env
    from srmt.inference import AttnCoreMemInference, AttnCoreMemInferenceConfig
    from srmt.preprocessing import follower_preprocessor
    from utils.eval_utils import run_episode

    for map_name, _ in scenarios:
        if map_name not in MAPS_REGISTRY:
            raise ValueError(f"Unknown map: {map_name}")

    experiment = find_experiment(checkpoint)
    config = AttnCoreMemInferenceConfig(
        path_to_weights=str(experiment),
        custom_path_to_weights=str(checkpoint),
        device=device,
    )
    algo = AttnCoreMemInference(config)
    episodes = []
    for map_name, seed in scenarios:
        algo.algo_cfg.seed = seed
        scenario = argparse.Namespace(
            map_name=f"^{re.escape(map_name)}$", seed=seed, animation=False
        )
        env = create_custom_env(scenario)
        try:
            result = run_episode(follower_preprocessor(env, config), algo)
        finally:
            env.close()
        episodes.append(result)
        print(
            f"  {map_name} seed={seed} CSR={result['CSR']:.0f} makespan={result['makespan']}",
            flush=True,
        )
    return score(episodes)


def main():
    parser = argparse.ArgumentParser(
        description="Rank SRMT checkpoints by CSR, then by successful makespan."
    )
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument(
        "--experiment",
        type=Path,
        nargs="+",
        help="Experiment directories with checkpoint_p0",
    )
    sources.add_argument(
        "--checkpoint", type=Path, nargs="+", help="Explicit .pth files"
    )
    parser.add_argument(
        "--maps",
        nargs="+",
        default=[f"bottlenecks9-v_corr-{length}_len" for length in (30, 40, 50)],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument(
        "--device", choices=["cpu", "cuda"], help="Defaults to CUDA when available"
    )
    parser.add_argument(
        "--save-winner",
        type=Path,
        help="New directory for the winning weights and validation report",
    )
    args = parser.parse_args()
    if args.save_winner is not None and args.save_winner.exists():
        parser.error(f"Winner directory already exists: {args.save_winner}")

    checkpoints = args.checkpoint or list(find_checkpoints(args.experiment))
    checkpoints = list(dict.fromkeys(path.resolve(strict=True) for path in checkpoints))
    for checkpoint in checkpoints:
        if not checkpoint.is_file() or checkpoint.suffix != ".pth":
            parser.error(f"Expected a .pth checkpoint: {checkpoint}")

    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    scenarios = list(product(dict.fromkeys(args.maps), dict.fromkeys(args.seeds)))
    scores = []
    for checkpoint in checkpoints:
        print(f"\nEvaluating {checkpoint}", flush=True)
        successes, makespan = evaluate(checkpoint, scenarios, device)
        scores.append((successes, makespan, checkpoint))

    scores.sort(key=lambda row: (-row[0], row[1]))
    print("\nCSR      Mean makespan (successful)   Checkpoint")
    for successes, makespan, checkpoint in scores:
        average = f"{makespan:.2f}" if successes else "-"
        print(
            f"{successes / len(scenarios):.3f}    {average:>8}                    {checkpoint}"
        )
    successes, makespan, winner = scores[0]
    if successes:
        print(f"\nBest checkpoint: {winner}")
        if args.save_winner is not None:
            archive_winner(winner, args.save_winner, successes, makespan, scenarios)
            print(f"Saved validation winner to {args.save_winner}")
    else:
        print("\nNo checkpoint completed an episode.")


if __name__ == "__main__":
    main()
