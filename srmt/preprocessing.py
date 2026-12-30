from collections import deque

import numpy as np
import gymnasium
from gymnasium import ObservationWrapper
from gymnasium.spaces import Box, Dict
from pydantic import Field
from copy import deepcopy
from srmt.planning import ResettablePlanner, PlannerConfig


class PreprocessorConfig(PlannerConfig):
    network_input_radius: int = 5
    intrinsic_target_reward: float = 0.01
    anontargets: bool = False
    target_reward: bool = True
    reversed_reward: bool = False
    const_reward: bool = False
    positive_reward: bool = False
    record_progress_reward: bool = False
    blocked_move_penalty: float = Field(default=0.0, ge=0.0)
    penalize_wall_bump: bool = True
    step_penalty: float = -0.001
    any_move_reward: bool = False
    meta_agent: bool = False
    include_action_feedback: bool = False
    teammate_finish_bonus: float = 0.0
    include_sector_comm: bool = False
    near_radius: int = 3
    sector_rings: int = Field(default=1, ge=1, le=2)
    include_dist_to_goal: bool = False
    alpha = 1.0



def follower_preprocessor(env, algo_config):
    env = wrap_preprocessors(env, algo_config.training_config.preprocessing)
    return env


def wrap_preprocessors(env, config: PreprocessorConfig, auto_reset=False):
    env = FollowerWrapper(env=env, config=config)
    if config.anontargets:
        env = AnonymousTargetsWrapper(env)
    env = CutObservationWrapper(
        env, target_observation_radius=config.network_input_radius
    )
    env = ConcatPositionalFeatures(env)
    if config.meta_agent:
        env = SingleAgentEnvWrapper(env=env, config=config)
    if auto_reset:
        env = AutoResetWrapper(env)
    return env


def wrap_pogematmaze_preprocessors(env, config: PreprocessorConfig, auto_reset=False):
    if config.anontargets:
        env = AnonymousTargetsWrapper(env)
    env = CutObservationWrapper(
        env, target_observation_radius=config.network_input_radius
    )
    env = ConcatPositionalFeatures(env)
    if auto_reset:
        env = AutoResetWrapper(env)
    return env


class ProgressReward:
    """Track each agent's progress from its start using static walls."""

    def __init__(self, obstacles, moves, positions, targets, *, record_only=False):
        self.obstacles = np.asarray(obstacles)
        self.record_only = record_only
        self.moves = [(dx, dy) for dx, dy in moves if dx or dy]
        self.distances = {}
        self.targets = [tuple(target) for target in targets]
        self.start_distances = [
            self.distance_to_target(position, target)
            for position, target in zip(positions, self.targets)
        ]
        self.progress = [0] * len(self.targets)

    def distance_to_target(self, position, target):
        if target not in self.distances:
            height, width = self.obstacles.shape
            distances = {target: 0}
            queue = deque([target])
            while queue:
                x, y = queue.popleft()
                distance = distances[x, y] + 1
                for dx, dy in self.moves:
                    px, py = x - dx, y - dy
                    if (
                        0 <= px < height
                        and 0 <= py < width
                        and not self.obstacles[px, py]
                        and (px, py) not in distances
                    ):
                        distances[px, py] = distance
                        queue.append((px, py))
            self.distances[target] = distances
        return self.distances[target].get(tuple(position))

    def update(self, positions, targets):
        changes = []
        for agent, (position, target) in enumerate(zip(positions, targets)):
            target = tuple(target)
            distance = self.distance_to_target(position, target)
            if target != self.targets[agent]:
                self.targets[agent] = target
                self.start_distances[agent] = distance
                self.progress[agent] = 0
            start_distance = self.start_distances[agent]
            progress = 0
            if start_distance is not None and distance is not None:
                progress = max(0, start_distance - distance)
            if self.record_only:
                progress = max(self.progress[agent], progress)
            changes.append(progress - self.progress[agent])
            self.progress[agent] = progress
        return changes


class FollowerWrapper(ObservationWrapper):
    def __init__(self, env, config: PreprocessorConfig):
        super().__init__(env)
        self._cfg: PreprocessorConfig = config
        self.re_plan = ResettablePlanner(self._cfg)
        self.prev_goals = None
        self.intrinsic_reward = None
        self.progress_reward = None
        self.episode_rewards = []
        # self.turned_agent_idx = None

        self._num_actions = len(self.grid_config.MOVES)
        self._feedback_dim = self._num_actions + 2  # one-hot(prev_action) + blocked + moved
        self._action_feedback = None
        self._prev_xy = None

        if self._cfg.include_action_feedback:
            self.observation_space = deepcopy(self.observation_space)
            self.observation_space["action_feedback"] = Box(
                0.0, 1.0, shape=(self._feedback_dim,), dtype=np.float32
            )
        if self._cfg.include_sector_comm:
            self.observation_space = deepcopy(self.observation_space)
            self.observation_space["radio_xy"] = Box(
                -1e4, 1e4, shape=(2,), dtype=np.float32
            )

        if self._cfg.include_dist_to_goal:
            self.observation_space = deepcopy(self.observation_space)
            self.observation_space["goal_dist"] = Box(
                0.0, 1.0, shape=(2,), dtype=np.float32
            )

    def _update_action_feedback(self, action, observations, info):
        feedback = []
        new_xy = []
        for agent_idx, obs in enumerate(observations):
            vec = np.zeros(self._feedback_dim, dtype=np.float32)
            act = int(action[agent_idx])
            if 0 <= act < self._num_actions:
                vec[act] = 1.0

            agent_info = (
                info[agent_idx]
                if isinstance(info, (list, tuple)) and agent_idx < len(info)
                else {}
            )
            was_on_goal = bool(agent_info.get("was_on_goal", False))
            wall_hit = self._cfg.penalize_wall_bump and bool(
                agent_info.get("wall_collision", False)
            )
            blocked = (
                bool(agent_info.get("step_collision", False)) or wall_hit
            ) and not was_on_goal

            cur_xy = tuple(obs["xy"])
            prev_xy = self._prev_xy[agent_idx] if self._prev_xy is not None else cur_xy
            moved = cur_xy != prev_xy

            vec[self._num_actions] = 1.0 if blocked else 0.0
            vec[self._num_actions + 1] = 1.0 if moved else 0.0
            feedback.append(vec)
            new_xy.append(cur_xy)

        self._action_feedback = feedback
        self._prev_xy = new_xy

    @staticmethod
    def get_relative_xy(x, y, tx, ty, obs_radius):
        dx, dy = x - tx, y - ty
        if dx > obs_radius or dx < -obs_radius or dy > obs_radius or dy < -obs_radius:
            return None, None
        return obs_radius - dx, obs_radius - dy

    def observation(self, observations):
        # Update cost penalties based on the current observations, independently for each agent.
        self.re_plan.update(observations)

        # Retrieve the shortest path to the global target for each agent.
        paths = self.re_plan.get_path()

        new_goals = []  # Initialize a list to store new goals for each agent.
        intrinsic_rewards = []  # Initialize a list to store intrinsic rewards for each agent.

        agents_xy = (
            self.env.get_agents_xy()
            if (self._cfg.include_sector_comm or self._cfg.include_dist_to_goal)
            else None
        )
        targets_xy = (
            self.env.get_targets_xy()
            if self._cfg.include_dist_to_goal
            else None
        )
        for k, path in enumerate(paths):
            obs = observations[k]

            position = tuple(obs["xy"])
            subgoal_achieved = (
                self.prev_goals is not None and position == self.prev_goals[k]
            )
            intrinsic_rewards.append(
                self._cfg.intrinsic_target_reward if subgoal_achieved else 0.0
            )

            path = path or []
            next_subgoal = tuple(path[1] if len(path) > 1 else obs["target_xy"])
            # The planner can keep a cached path after an agent reaches its goal.
            new_goals.append(next_subgoal if next_subgoal != position else None)

            # Set obstacle values to -1.0 in the observation.
            obs["obstacles"][obs["obstacles"] > 0] *= -1

            # Adding path to the observation, setting path values to +1.0.
            r = obs["obstacles"].shape[0] // 2
            for idx, (gx, gy) in enumerate(path):
                x, y = self.get_relative_xy(*obs["xy"], gx, gy, r)
                if x is not None and y is not None:
                    obs["obstacles"][x, y] = 1.0  # * 1e-2
                else:
                    break
            if self._cfg.include_action_feedback:
                obs["action_feedback"] = self._action_feedback[k].copy()

            if self._cfg.include_sector_comm:
                obs["radio_xy"] = np.asarray(agents_xy[k], dtype=np.float32)

            if self._cfg.include_dist_to_goal:
                dist = None
                if self.progress_reward is not None:
                    dist = self.progress_reward.distance_to_target(
                        agents_xy[k], targets_xy[k]
                    )
                if dist is None:
                    if path:
                        dist = max(0, len(path) - 1)
                    else:
                        dist = abs(obs["xy"][0] - obs["target_xy"][0]) + abs(
                            obs["xy"][1] - obs["target_xy"][1]
                        )
                inv_dist = 1.0 / (1.0 + float(dist))
                norm_dist = min(float(dist), 32.0) / 32.0
                obs["goal_dist"] = np.array([inv_dist, norm_dist], dtype=np.float32)

        self.prev_goals = new_goals
        if self.progress_reward is not None:
            changes = self.progress_reward.update(
                self.env.get_agents_xy(), self.env.get_targets_xy()
            )
            intrinsic_rewards = [
                self._cfg.intrinsic_target_reward * change for change in changes
            ]
        self.intrinsic_reward = intrinsic_rewards
        return observations

    def get_intrinsic_rewards(self, reward, action=None, obs=None):
        num_agents = len(reward)
        finished_now = [i for i in range(num_agents) if reward[i] == 1.0]
        # 1. Запоминаем, кто наступил на финиш
        for i in finished_now:
            self.reached_target[i] = True

        if self.progress_reward is not None:
            team_intrinsic = sum(self.intrinsic_reward) / num_agents
            alpha = self._cfg.alpha

            for agent_idx, intrinsic in enumerate(self.intrinsic_reward):
                base_reward = reward[agent_idx]
                
                if base_reward == -1:
                    reward[agent_idx] = 0.0
                    continue
                    
                if self._cfg.target_reward and base_reward == 1:
                    reward[agent_idx] = 1.0
                    continue

                blended_intrinsic = (alpha * intrinsic) + ((1.0 - alpha) * team_intrinsic)
                reward[agent_idx] = self._cfg.step_penalty + blended_intrinsic

        elif self._cfg.network_input_radius == 5:
            for agent_idx in range(num_agents):
                reward[agent_idx] = self.intrinsic_reward[agent_idx]

        else:
            for agent_idx, r in enumerate(reward):
                upd_reward = None
                if (self._cfg.any_move_reward is True) and (action is not None):
                    if reward[agent_idx] != 1:
                        if action[agent_idx] == 0:
                            upd_reward = -self._cfg.intrinsic_target_reward / 2.0
                        else:
                            upd_reward = -self._cfg.intrinsic_target_reward
                elif self._cfg.const_reward is True:
                    upd_reward = -self._cfg.intrinsic_target_reward
                elif self._cfg.reversed_reward is True:
                    if self.intrinsic_reward[agent_idx] == 0:
                        upd_reward = -self._cfg.intrinsic_target_reward
                    else:
                        upd_reward = -self._cfg.intrinsic_target_reward / 2.0
                elif self._cfg.positive_reward is True:
                    upd_reward = self.intrinsic_reward[agent_idx]
                else:
                    if self.intrinsic_reward[agent_idx] == 0:
                        upd_reward = -self._cfg.intrinsic_target_reward / 2.0
                    else:
                        upd_reward = -self.intrinsic_reward[agent_idx]

                if upd_reward is not None:
                    if self._cfg.target_reward:
                        if reward[agent_idx] != 1:
                            reward[agent_idx] = upd_reward
                    else:
                        reward[agent_idx] = upd_reward

        if self._cfg.teammate_finish_bonus > 0.0 and finished_now:
            num_finished = len(finished_now)
            for agent_idx in range(num_agents):
                others_finished = num_finished - (1 if agent_idx in finished_now else 0)
                if others_finished > 0:
                    reward[agent_idx] += self._cfg.teammate_finish_bonus * others_finished

        if self.grid_config.on_target != "restart" and all(self.reached_target) and not self.team_bonus_given:
            self.team_bonus_given = True
            team_bonus = 1.0
            for agent_idx in range(num_agents):
                reward[agent_idx] += team_bonus

        return reward

    def step(self, action):

        requested_action = list(action)
        observation, reward, done, tr, info = self.env.step(list(action))
        raw_obs = observation.copy()
        if self._cfg.include_action_feedback:
            self._update_action_feedback(requested_action, observation, info)
        observation = self.observation(observation)
        reward = self.get_intrinsic_rewards(reward, action=action, obs=raw_obs)
        if self._cfg.blocked_move_penalty:
            for agent_idx, agent_info in enumerate(info):
                was_on_goal = bool(agent_info.get("was_on_goal", False))
                agent_hit = bool(agent_info.get("step_collision", False))
                wall_hit = self._cfg.penalize_wall_bump and bool(
                    agent_info.get("wall_collision", False)
                )
                if (agent_hit or wall_hit) and not was_on_goal:
                    reward[agent_idx] -= self._cfg.blocked_move_penalty

        return (
            observation,
            reward,
            done,
            tr,
            info,
        )

    def reset_state(self):
        self.re_plan.reset_states()
        obstacles = self.get_global_obstacles()
        positions = self.get_global_agents_xy()
        self.re_plan._agent.add_grid_obstacles(obstacles, positions)

        if self._cfg.record_progress_reward:
            self.progress_reward = ProgressReward(
                obstacles,
                self.grid_config.MOVES,
                positions,
                self.env.get_targets_xy(),
                record_only=self._cfg.record_progress_reward,
            )

        self.prev_goals = None
        self.intrinsic_reward = None

        self.reached_target = [False] * self.grid_config.num_agents
        self.team_bonus_given = False
        # self.turned_agent_idx = None

        if self._cfg.include_action_feedback:
            self._action_feedback = [
                np.zeros(self._feedback_dim, dtype=np.float32)
                for _ in range(self.grid_config.num_agents)
            ]
            self._prev_xy = None
        
    def reset(self, **kwargs):
        observations, infos = self.env.reset(**kwargs)
        self.episode_rewards = []
        self.reset_state()
        if self._cfg.include_action_feedback:
            self._prev_xy = [tuple(obs["xy"]) for obs in observations]
        return self.observation(observations), infos


class AnonymousTargetsWrapper(ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        full_size = self.grid_config.obs_radius * 2 + 1
        self.observation_space["anonymous_targets"] = gymnasium.spaces.Box(
            0.0, 1.0, shape=(full_size, full_size)
        )

    def observation(self, observations):
        targets_xy = self.env.get_targets_xy()
        # Placing targets on global grid
        for tx, ty in targets_xy:
            self._anonymous_targets[tx, ty] = 1.0

        agents_xy = self.env.get_agents_xy()
        for agent_idx, obs in enumerate(observations):
            x, y = agents_xy[agent_idx]
            r = self.grid_config.obs_radius
            # Removing own target
            self._anonymous_targets[targets_xy[agent_idx]] = 0.0
            obs["anonymous_targets"] = self._anonymous_targets[
                x - r : x + r + 1, y - r : y + r + 1
            ].astype(np.float32)
            self._anonymous_targets[targets_xy[agent_idx]] = 1.0
        # Removing targets on global grid
        for tx, ty in targets_xy:
            self._anonymous_targets[tx, ty] = 0.0

        return observations

    def step(self, action):
        observation, reward, done, tr, info = self.env.step(action)
        return self.observation(observation), reward, done, tr, info

    def reset(self, **kwargs):
        observations, infos = self.env.reset(**kwargs)
        self.reset_state()
        return self.observation(observations), infos

    def reset_state(self):
        self._anonymous_targets = np.zeros_like(
            self.env.get_obstacles(), dtype=np.float32
        )


class CutObservationWrapper(ObservationWrapper):
    def __init__(self, env, target_observation_radius):
        super().__init__(env)
        self._target_obs_radius = target_observation_radius
        self._initial_obs_radius = self.env.observation_space["obstacles"].shape[0] // 2

        for key, value in self.observation_space.items():
            d = self._initial_obs_radius * 2 + 1
            if value.shape == (d, d):
                r = self._target_obs_radius
                self.observation_space[key] = Box(
                -1.0, 1.0, shape=(r * 2 + 1, r * 2 + 1)
                )

    def observation(self, observations):
        tr = self._target_obs_radius
        ir = self._initial_obs_radius
        d = ir * 2 + 1

        for obs in observations:
            for key, value in obs.items():
                if hasattr(value, "shape") and value.shape == (d, d):
                    obs[key] = value[ir - tr : ir + tr + 1, ir - tr : ir + tr + 1]

        return observations


class ConcatPositionalFeatures(ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.to_concat = []

        observation_space = Dict()
        full_size = self.env.observation_space["obstacles"].shape[0]

        for key, value in self.observation_space.items():
            if value.shape == (full_size, full_size):
                self.to_concat.append(key)
            else:
                observation_space[key] = value

        obs_shape = (len(self.to_concat), full_size, full_size)
        observation_space["obs"] = Box(-1.0, 1.0, shape=obs_shape)
        self.to_concat.sort(key=self.key_comparator)
        self.observation_space = observation_space
        # print(f"to_concat features {self.to_concat}")

    def observation(self, observations):

        for agent_idx, obs in enumerate(observations):
            main_obs = np.concatenate([obs[key][None] for key in self.to_concat])
            for key in self.to_concat:
                del obs[key]

            for key in obs:
                obs[key] = np.array(obs[key], dtype=np.float32)
            observations[agent_idx]["obs"] = main_obs.astype(np.float32)
        return observations

    @staticmethod
    def key_comparator(x):
        if x == "obstacles":
            return "0_" + x
        elif "agents" in x:
            return "1_" + x
        return "2_" + x


class AutoResetWrapper(gymnasium.Wrapper):
    def step(self, action):
        observations, rewards, terminated, truncated, infos = self.env.step(action)
        if all(terminated) or all(truncated):
            observations, _ = self.env.reset()
        return observations, rewards, terminated, truncated, infos


class SingleAgentEnvWrapper(ObservationWrapper):
    def __init__(self, env, config: PreprocessorConfig):
        super().__init__(env)
        self._cfg: PreprocessorConfig = config
        if not config.meta_agent:
            raise ValueError(
                f"meta_agent is True but SingleAgentEnvWrapper is called with Prepro cfg: {config}"
            )

        self.inner_num_agents = env.grid_config.num_agents
        full_size = self.observation_space["obs"].shape[-1]

        observation_space = Dict()
        self.obs_keys = []
        for key, value in self.observation_space.items():
            self.obs_keys.append(key)

            new_shape = (self.inner_num_agents,) + value.shape

            if value.shape[-2:] == (full_size, full_size):
                self.observation_space[key] = Box(0.0, 1.0, shape=new_shape)
            else:
                self.observation_space[key] = Box(
                    low=-1024, high=1024, shape=new_shape, dtype=int
                )
        self.observation_space = observation_space

    def observation(self, observations):
        # making a single stacked obs from the vanilla multiagent obs lists
        new_observations = {}
        for key in self.obs_keys():
            new_observations[key] = np.stack([obs[key] for obs in observations])
        return [new_observations]

    def step(self, action):
        # incoming action is a list of per-agent actions but for a single agent it is what? a dict of actions per each agent?
        observation, reward, done, tr, info = self.env.step(action)
        raw_obs = observation.copy()
        return (
            self.observation(observation),
            self.get_intrinsic_rewards(reward, action=action, obs=raw_obs),
            done,
            tr,
            info,
        )

    def reset_state(self):
        self.re_plan.reset_states()
        self.re_plan._agent.add_grid_obstacles(
            self.get_global_obstacles(), self.get_global_agents_xy()
        )

        self.prev_goals = None
        self.intrinsic_reward = None

    def reset(self, **kwargs):
        observations, infos = self.env.reset(**kwargs)
        self.reset_state()
        return self.observation(observations), infos
