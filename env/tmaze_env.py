try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    import gym
    from gym import spaces

import numpy as np


class TMazeEnv(gym.Env):
    """
    Multi-Agent / Single-Agent T-Maze memory benchmark environment:
    - Corridor length: maze_length
    - Step 0 (start): agent observes cue (UP=0 or DOWN=1)
    - Steps 1..maze_length-1: corridor (no cue, indicator only)
    - Step maze_length: T-junction where agent must choose UP (action 1) or DOWN (action 2)
      corresponding to the cue seen maze_length steps ago.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, maze_length: int = 10, num_agents: int = 2, grid_config=None):
        super().__init__()
        self.maze_length = int(maze_length)
        self.num_agents = int(num_agents)
        self.grid_config = grid_config

        # 5 actions: 0: hold/stay, 1: up, 2: down, 3: left, 4: right/forward
        self.action_space = spaces.Discrete(5)

        # Feature vector: [cue_up, cue_down, in_corridor, at_junction, agent_id_0, agent_id_1, ...]
        self.obs_dim = 4 + max(1, self.num_agents)
        self.observation_space = spaces.Dict(
            {
                "obs": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(self.obs_dim,),
                    dtype=np.float32,
                )
            }
        )

        self.current_step = 0
        self.cues = np.zeros(self.num_agents, dtype=int)
        self.positions = np.zeros(self.num_agents, dtype=int)
        self.done_flags = np.zeros(self.num_agents, dtype=bool)

    def get_num_agents(self) -> int:
        return self.num_agents

    def _get_obs(self, agent_idx: int) -> dict:
        obs = np.zeros(self.obs_dim, dtype=np.float32)

        if self.positions[agent_idx] == 0 and self.current_step == 0:
            # At start position: cue is visible
            cue = self.cues[agent_idx]
            obs[cue] = 1.0
        elif self.positions[agent_idx] < self.maze_length:
            # Inside the corridor
            obs[2] = 1.0
        else:
            # At the T-junction
            obs[3] = 1.0

        # One-hot agent id
        if 4 + agent_idx < self.obs_dim:
            obs[4 + agent_idx] = 1.0

        return {"obs": obs}

    def reset(self, seed=None, options=None, **kwargs):
        super().reset(seed=seed)
        self.current_step = 0
        self.cues = self.np_random.integers(0, 2, size=self.num_agents)
        self.positions = np.zeros(self.num_agents, dtype=int)
        self.done_flags = np.zeros(self.num_agents, dtype=bool)

        observations = [self._get_obs(i) for i in range(self.num_agents)]
        infos = [{} for _ in range(self.num_agents)]
        return observations, infos

    def step(self, actions):
        self.current_step += 1
        rewards = [0.0] * self.num_agents
        terminated = [False] * self.num_agents
        truncated = [False] * self.num_agents
        infos = [{} for _ in range(self.num_agents)]

        if isinstance(actions, (int, np.integer)):
            actions = [actions]

        for i, act in enumerate(actions):
            if self.done_flags[i]:
                terminated[i] = True
                continue

            if self.positions[i] < self.maze_length:
                # In corridor: moving forward (right=4) or any action advances
                self.positions[i] += 1
                rewards[i] = -0.01
            else:
                # At junction: 1 = UP (cue 0), 2 = DOWN (cue 1)
                chosen_dir = 0 if act == 1 else (1 if act == 2 else -1)
                if chosen_dir == self.cues[i]:
                    rewards[i] = 1.0
                else:
                    rewards[i] = -0.1
                self.done_flags[i] = True
                terminated[i] = True

        max_steps = self.maze_length + 5
        if self.current_step >= max_steps:
            truncated = [True] * self.num_agents

        observations = [self._get_obs(i) for i in range(self.num_agents)]
        return observations, rewards, terminated, truncated, infos

    def sample_actions(self):
        return [self.action_space.sample() for _ in range(self.num_agents)]

    def render(self):
        pass


def create_tmaze_env(config):
    maze_length = getattr(config, "maze_length", 10)
    intra_num_agents = getattr(config, "intra_num_agents", 2)
    grid_cfg = getattr(config, "grid_config", None)
    num_agents = (
        getattr(grid_cfg, "num_agents", intra_num_agents)
        if grid_cfg
        else intra_num_agents
    )
    return TMazeEnv(
        maze_length=maze_length, num_agents=num_agents, grid_config=grid_cfg
    )
