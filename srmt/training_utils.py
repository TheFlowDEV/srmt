import json
from argparse import Namespace
from copy import deepcopy
from pathlib import Path

import yaml
from sample_factory.cfg.arguments import parse_sf_args, parse_full_cfg

from sample_factory.train import make_runner
from sample_factory.algo.utils.misc import ExperimentStatus

import wandb

from srmt.training_config import Experiment

from sample_factory.utils.utils import cfg_file, log

from srmt.register_env import register_custom_components
from srmt.register_training_utils import (
    register_custom_model,
    register_msg_handlers,
    register_custom_core,
)


def create_sf_config(exp: Experiment):
    custom_argv = [f"--env={exp.env}"]
    parser, partial_cfg = parse_sf_args(argv=custom_argv, evaluation=False)
    parser.set_defaults(**exp.dict())
    final_cfg = parse_full_cfg(parser, argv=custom_argv)
    return final_cfg


def apply_cli_overrides(cfg, overrides):
    saved_config = {}
    if cfg.restart_behavior == "resume" and any(len(path) > 1 for path in overrides):
        path = Path(cfg_file(cfg))
        if path.is_file():
            saved_config = json.loads(path.read_text(encoding="utf-8"))

    # Sample Factory replaces top-level settings on resume. Merge nested overrides
    # into the saved section first so settings omitted from the command survive.
    for (field, *nested), value in overrides.items():
        if nested:
            if field not in cfg.cli_args:
                cfg.cli_args[field] = deepcopy(
                    saved_config.get(field, getattr(cfg, field))
                )
            section = cfg.cli_args[field]
            for key in nested[:-1]:
                section = section.setdefault(key, {})
            section[nested[-1]] = value
        else:
            cfg.cli_args[field] = value

    for field, value in cfg.cli_args.items():
        setattr(cfg, field, value)


def run(config=None, cli_overrides=None):

    register_custom_model()

    if config is None:
        import argparse

        parser = argparse.ArgumentParser(description="Process training config.")

        parser.add_argument(
            "--config_path",
            type=str,
            action="store",
            default="train-debug.yaml",
            help="path to yaml file with single run configuration",
            required=False,
        )

        parser.add_argument(
            "--raw_config",
            type=str,
            action="store",
            help="raw json config",
            required=False,
        )

        parser.add_argument(
            "--wandb_thread_mode",
            type=bool,
            action="store",
            default=False,
            help="Run wandb in thread mode. Usefull for some setups.",
            required=False,
        )

        params = parser.parse_args()
        if params.raw_config:
            params.raw_config = params.raw_config.replace("'", '"')
            config = json.loads(params.raw_config)
        else:
            if params.config_path is None:
                raise ValueError(
                    "You should specify --config_path or --raw_config argument!"
                )
            with open(params.config_path, "r") as f:
                config = yaml.safe_load(f)
    else:
        params = Namespace(**config)
        params.wandb_thread_mode = False

    if str(config.get("attn_core", None)).lower() == "true":
        register_custom_core()

    exp = Experiment(**config)
    flat_config = Namespace(**exp.dict())
    env_name = exp.environment.env
    log.debug(f"env_name = {env_name}")
    register_custom_components(env_name)

    log.info(flat_config)

    if exp.train_for_env_steps == 1_000_000:
        exp.use_wandb = False

    if exp.use_wandb:
        wandb_run_name = exp.experiment
        import os

        if params.wandb_thread_mode:
            os.environ["WANDB_START_METHOD"] = "thread"
        wandb_project_name = getattr(exp, "wandb_project", "srmt")
        wandb.init(
            project=wandb_project_name,
            config=exp.dict(),
            save_code=False,
            sync_tensorboard=True,
            anonymous="allow",
            job_type=exp.environment.env,
            group="train",
            name=wandb_run_name,
        )
    sfconfig = create_sf_config(exp)
    if cli_overrides:
        apply_cli_overrides(sfconfig, cli_overrides)

    flat_config, runner = make_runner(sfconfig)
    log.info(
        "Checkpoint settings: save_best_metric=%s, save_best_after=%s, save_every_sec=%s, save_milestones_sec=%s",
        flat_config.save_best_metric,
        flat_config.save_best_after,
        flat_config.save_every_sec,
        flat_config.save_milestones_sec,
    )
    register_msg_handlers(flat_config, runner)
    status = runner.init()
    if status == ExperimentStatus.SUCCESS:
        status = runner.run()

    return status


def run_hparams(config=None):

    register_custom_model()

    if config is None:
        import argparse

        parser = argparse.ArgumentParser(description="Process training config.")

        parser.add_argument(
            "--config_path",
            type=str,
            action="store",
            default="train-debug.yaml",
            help="path to yaml file with single run configuration",
            required=False,
        )

        parser.add_argument(
            "--raw_config",
            type=str,
            action="store",
            help="raw json config",
            required=False,
        )

        parser.add_argument(
            "--wandb_thread_mode",
            type=bool,
            action="store",
            default=False,
            help="Run wandb in thread mode. Usefull for some setups.",
            required=False,
        )

        params = parser.parse_args()
        if params.raw_config:
            params.raw_config = params.raw_config.replace("'", '"')
            config = json.loads(params.raw_config)
        else:
            if params.config_path is None:
                raise ValueError(
                    "You should specify --config_path or --raw_config argument!"
                )
            with open(params.config_path, "r") as f:
                config = yaml.safe_load(f)
    else:
        params = Namespace(**config)
        params.wandb_thread_mode = False

    if str(config.get("attn_core", None)).lower() == "true":
        register_custom_core()

    exp = Experiment(**config)
    flat_config = Namespace(**exp.dict())
    env_name = exp.environment.env
    log.debug(f"env_name = {env_name}")
    register_custom_components(env_name)

    log.info(flat_config)

    if exp.train_for_env_steps == 1_000_000:
        exp.use_wandb = False

    sfconfig = create_sf_config(exp)

    flat_config, runner = make_runner(sfconfig)
    register_msg_handlers(flat_config, runner)
    status = runner.init()
    if status == ExperimentStatus.SUCCESS:
        status = runner.run()

    return status
