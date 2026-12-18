import argparse
import json
import os

from env.create_env import create_env_base
from utils.eval_utils import run_episode
from srmt.training_config import EnvironmentBtlnck
from srmt.inference import AttnCoreMemInferenceConfig, AttnCoreMemInference
from srmt.preprocessing import follower_preprocessor


def create_custom_env(cfg, render_dir="renders", toolbox_env=False, path_to_weights=None):
    env_cfg = EnvironmentBtlnck(with_animation=cfg.animation)
    if path_to_weights:
        cfg_path = os.path.join(path_to_weights, "config.json")
        if os.path.isfile(cfg_path):
            with open(cfg_path, "r") as f:
                saved = json.load(f)
            saved_env = saved.get("environment", {})
            saved_gc = saved_env.get("grid_config", {})
            for key in ("num_agents", "on_target", "max_episode_steps", "obs_radius", "collision_system"):
                if key in saved_gc and saved_gc[key] is not None:
                    setattr(env_cfg.grid_config, key, saved_gc[key])
            if "episode_steps_slack" in saved_env:
                env_cfg.episode_steps_slack = saved_env["episode_steps_slack"]

    if getattr(cfg, "num_agents", None) is not None:
        env_cfg.grid_config.num_agents = cfg.num_agents
    env_cfg.grid_config.map_name = cfg.map_name
    env_cfg.grid_config.seed = cfg.seed

    return create_env_base(env_cfg, render_dir=render_dir)


def run(
    env,
    path_to_weights,
    checkpoint_type,
    log_path=None,
    custom_path_to_weights=None,
    seed=42,
    deterministic=True
):
    cfg = AttnCoreMemInferenceConfig(
        path_to_weights=path_to_weights,
        custom_path_to_weights=custom_path_to_weights,
        checkpoint_type=checkpoint_type,
        seed=seed,
        deterministic=deterministic
    )
    algo = AttnCoreMemInference(cfg)
    env = follower_preprocessor(env, cfg)
    res = run_episode(env, algo, log_path=log_path)
    try:
        env.close()
    except Exception:
        pass
    return res


def main():
    parser = argparse.ArgumentParser(description="Example Inference Script")
    parser.add_argument(
        "--num_agents",
        type=int,
        default=None,
        help="Number of agents (default: from checkpoint config.json)",
    )
    parser.add_argument(
        "--animation",
        action="store_false",
        help="Enable animation (default: %(default)s)",
    )
    parser.add_argument("--deterministic", action="store_true", help="argmax action choose")
    parser.add_argument("--ckpt", type=str, default="", help="experiment folder name")
    parser.add_argument("--ckpt_file", type=str, default="", help="ckpt file name")
    parser.add_argument(
        "--ckpt_type",
        type=str,
        default="latest",
        help="loading latest or best-score ckpt",
    )
    parser.add_argument(
        "--seed", type=int, default=5, help="Random seed (default: %(default)d)"
    )
    parser.add_argument(
        "--map_name",
        type=str,
        default="bottlenecks9-v-20",
        help="Map name (default: %(default)s)",
    )
    args = parser.parse_args()

    if args.ckpt == "":
        print("Set ckpt folder name in <experiments/train_dir> and retry")
        return

    if os.path.isabs(args.ckpt) or os.path.exists(args.ckpt):
        path_to_weights = args.ckpt
    elif os.path.exists(f"experiments/train_dir/{args.ckpt}"):
        path_to_weights = f"experiments/train_dir/{args.ckpt}"
    else:
        path_to_weights = f"experiments/train_dir/{args.ckpt}"

    if args.ckpt_file == "latest":
        custom_path_to_weights = None
        ckpt_file_short_name = "latest"
    elif args.ckpt_file != "":
        custom_path_to_weights = (
            path_to_weights + f"/checkpoint_p0/{args.ckpt_file}.pth"
        )
        ckpt_file_short_name = args.ckpt_file.replace("checkpoint", "ckpt")
    else:
        custom_path_to_weights = None
        ckpt_file_short_name = ""

    render_dir = (
        os.path.join(path_to_weights, ckpt_file_short_name)
        if ckpt_file_short_name
        else path_to_weights
    )
    os.makedirs(render_dir, exist_ok=True)

    ckpt_suffix = f"_{ckpt_file_short_name}" if ckpt_file_short_name else ""
    log_path = os.path.join(
        path_to_weights,
        f"episode_log_{args.map_name}{ckpt_suffix}_seed_{args.seed}.npy",
    )
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)

    print(
        run(
            create_custom_env(
                args,
                render_dir=render_dir,
                toolbox_env=True,
                path_to_weights=path_to_weights,
            ),
            path_to_weights,
            args.ckpt_type,
            log_path=log_path,
            custom_path_to_weights=custom_path_to_weights,
            seed=args.seed,
            deterministic=args.deterministic
        )
    )


if __name__ == "__main__":
    main()
