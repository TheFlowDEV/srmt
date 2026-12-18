from copy import copy

from srmt.model import ResnetEncoder, TransformerCore

from sample_factory.algo.utils.context import global_model_factory
from sample_factory.model.actor_critic import default_make_actor_critic_func
from sample_factory.utils.typing import ObsSpace
from sample_factory.model.encoder import Encoder, MultiInputEncoder
from sample_factory.model.core import ModelCore
from tensorboardX import SummaryWriter
from sample_factory.utils.typing import Config, PolicyID
from sample_factory.algo.runners.runner import AlgoObserver, Runner

import numpy as np

from sample_factory.utils.utils import log


def pogema_extra_episodic_stats_processing(*args, **kwargs):
    pass


def pogema_extra_summaries(
    runner: Runner, policy_id: PolicyID, summary_writer: SummaryWriter, env_steps: int
):
    policy_avg_stats = runner.policy_avg_stats
    for key in policy_avg_stats:
        if key in ["reward", "len", "true_reward", "Done"]:
            continue

        avg = np.mean(np.array(policy_avg_stats[key][policy_id]))
        summary_writer.add_scalar(key, avg, env_steps)
        log.debug(f"{policy_id}-{key}: {round(float(avg), 3)}")


class CustomExtraSummariesObserver(AlgoObserver):
    def extra_summaries(
        self, runner: Runner, policy_id: PolicyID, writer: SummaryWriter, env_steps: int
    ) -> None:
        pogema_extra_summaries(runner, policy_id, writer, env_steps)


def register_msg_handlers(cfg: Config, runner: Runner):
    runner.register_episodic_stats_handler(pogema_extra_episodic_stats_processing)
    runner.register_observer(CustomExtraSummariesObserver())


def make_custom_encoder(cfg: Config, obs_space: ObsSpace) -> Encoder:
    """Factory function as required by the API."""
    # print(f"\n\n\nenvoder cfg {cfg.env}, {cfg.env == 'PogemaTMaze-v0' }")

    if cfg.env == "PogemaTMaze-v0":
        if getattr(cfg, "preprocessing", {}).get("agent_tag_bits", 0):
            raise ValueError("Agent tags require a POGEMA environment with spatial agent observations")
        return MultiInputEncoder(cfg, obs_space)
    return ResnetEncoder(cfg, obs_space)


def make_custom_core(cfg: Config, input_size: int) -> ModelCore:
    """Factory function as required by the API."""
    return TransformerCore(cfg, input_size)


def make_actor_critic(cfg, obs_space, action_space):
    if "self_tag" in obs_space.spaces and cfg.normalize_input:
        # A sender's radio ID must be identical across batches and at inference.
        cfg = copy(cfg)
        keys = cfg.normalize_input_keys
        if keys is None:
            keys = obs_space.spaces
        cfg.normalize_input_keys = [key for key in keys if key != "self_tag"]
    return default_make_actor_critic_func(cfg, obs_space, action_space)


def patch_actor_critic():
    try:
        from sample_factory.model.actor_critic import ActorCriticSharedWeights

        if not hasattr(ActorCriticSharedWeights, "_srmt_patched"):
            _orig_forward = ActorCriticSharedWeights.forward

            def _patched_forward(self, *args, **kwargs):
                custom_num_agents = kwargs.pop("custom_num_agents", None)
                if (
                    custom_num_agents is not None
                    and hasattr(self, "core")
                    and hasattr(self.core, "num_agents")
                ):
                    self.core.num_agents = custom_num_agents
                return _orig_forward(self, *args, **kwargs)

            ActorCriticSharedWeights.forward = _patched_forward
            ActorCriticSharedWeights._srmt_patched = True
    except Exception:
        pass


def register_custom_model():
    patch_actor_critic()
    global_model_factory().register_actor_critic_factory(make_actor_critic)
    global_model_factory().register_encoder_factory(make_custom_encoder)


def register_custom_core():
    print("register_custom_core")
    global_model_factory().register_model_core_factory(make_custom_core)
