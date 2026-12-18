import time

import numpy as np
from pogema import AnimationConfig, AnimationMonitor

from pogema import pogema_v0

from srmt.training_config import Environment

import gymnasium
import re
from copy import deepcopy
from pogema import GridConfig
from pogema.grid import Grid

if not hasattr(Grid, "get_colors_for_agent"):
    Grid.get_colors_for_agent = lambda self, agent_idx=None: None
if not hasattr(Grid, "get_colors"):
    Grid.get_colors = lambda self, ignore_borders=False: None

from env.custom_maps import MAPS_REGISTRY, YIELD_SCENARIOS
from srmt.preprocessing import wrap_preprocessors, PreprocessorConfig


TRAINING_BOTTLENECK_PREFIX = "bottlenecks9-v-train-330-"


def parse_map_to_matrix(raw_map):
    # Если это многострочный текст — делим на строки
    if isinstance(raw_map, str):
        lines = [line.strip() for line in raw_map.strip().splitlines() if line.strip()]
    elif isinstance(raw_map, (list, tuple)):
        lines = [str(line).strip() for line in raw_map]
    else:
        return raw_map

    # Превращаем каждую строчку в список 0 и 1
    # '.' и '0' -> свободная клетка (0), остальное (препятствие '#', '@', '1') -> 1
    return [[0 if ch in ". 0" else 1 for ch in line] for line in lines]


class ProvideGlobalObstacles(gymnasium.Wrapper):
    def get_global_obstacles(self):
        return self.grid.get_obstacles().astype(int).tolist()

    def get_global_agents_xy(self):
        return self.grid.get_agents_xy()


def create_env_base(config: Environment, render_dir="renders"):
    env = pogema_v0(grid_config=config.grid_config)
    env = ProvideGlobalObstacles(env)
    if config.use_maps:
        env = MultiMapWrapper(env, episode_steps_slack=config.episode_steps_slack)
    if config.with_animation:
        env = AnimationMonitor(
            env, AnimationConfig(directory=render_dir, egocentric_idx=None)
        )

    env = RuntimeMetricWrapper(env)
    return env


def create_pogematmaze_env(config: Environment, render_dir="renders"):
    env = pogema_v0(grid_config=config.grid_config)
    env = ProvideGlobalObstacles(env)
    if config.use_maps:
        env = MultiMapWrapper(env)
    if config.with_animation:
        env = AnimationMonitor(
            env, AnimationConfig(directory=render_dir, egocentric_idx=None)
        )

    # adding runtime metrics
    env = RuntimeMetricWrapper(env)

    return env


class RuntimeMetricWrapper(gymnasium.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self._start_time = None
        self._env_step_time = None

    def step(self, actions):
        env_step_start = time.monotonic()
        observations, rewards, terminated, truncated, infos = self.env.step(actions)
        env_step_end = time.monotonic()
        self._env_step_time += env_step_end - env_step_start
        if all(terminated) or all(truncated):
            final_time = time.monotonic() - self._start_time - self._env_step_time
            if "metrics" not in infos[0]:
                infos[0]["metrics"] = {}
            infos[0]["metrics"].update(runtime=final_time)
        return observations, rewards, terminated, truncated, infos

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        self._start_time = time.monotonic()
        self._env_step_time = 0.0
        return obs


class MultiMapWrapper(gymnasium.Wrapper):
    def __init__(self, env, episode_steps_slack=None):
        super().__init__(env)
        self._configs = []
        self._rnd = np.random.default_rng(self.grid_config.seed)
        self._episode_steps_slack = episode_steps_slack
        self._warehouse_rooms = {}
        pattern = self.grid_config.map_name
        if pattern:
            for map_name in sorted(MAPS_REGISTRY):
                if re.match(pattern, map_name):
                    cfg = deepcopy(self.grid_config)
                    cfg.map = parse_map_to_matrix(MAPS_REGISTRY[map_name])
                    cfg.map_name = map_name

                    if map_name.startswith("crossroads"):
                        map_params = map_name.split("-")[-3:]
                        map_dim = int(map_params[0])
                        x_range = list(map(int, map_params[1].split("_")))
                        y_range = list(map(int, map_params[2].split("_")))

                        cfg.size = map_dim
                        cfg.agents_xy = [
                            (
                                self._rnd.choice(range(*x_range), 1)[0],
                                self._rnd.choice(range(*y_range), 1)[0],
                            ),
                            (
                                self._rnd.choice(range(*y_range), 1)[0],
                                self._rnd.choice(
                                    range(
                                        *(map_dim - np.array(x_range[::-1])).tolist()
                                    ),
                                    1,
                                )[0],
                            ),
                            (
                                self._rnd.choice(
                                    range(
                                        *(map_dim - np.array(x_range[::-1])).tolist()
                                    ),
                                    1,
                                )[0],
                                self._rnd.choice(range(*y_range), 1)[0],
                            ),
                            (
                                self._rnd.choice(range(*y_range), 1)[0],
                                self._rnd.choice(range(*x_range), 1)[0],
                            ),
                        ]
                        cfg.targets_xy = [
                            (
                                self._rnd.choice(
                                    range(
                                        *(map_dim - np.array(x_range[::-1])).tolist()
                                    ),
                                    1,
                                )[0],
                                self._rnd.choice(range(*y_range), 1)[0],
                            ),
                            (
                                self._rnd.choice(range(*y_range), 1)[0],
                                self._rnd.choice(range(*x_range), 1)[0],
                            ),
                            (
                                self._rnd.choice(range(*x_range), 1)[0],
                                self._rnd.choice(range(*y_range), 1)[0],
                            ),
                            (
                                self._rnd.choice(range(*y_range), 1)[0],
                                self._rnd.choice(
                                    range(
                                        *(map_dim - np.array(x_range[::-1])).tolist()
                                    ),
                                    1,
                                )[0],
                            ),
                        ]
                    if map_name.startswith("bottlenecks50-v"):
                        map_dim = 50
                        corrdor_len = int(map_name.split("-")[-1])
                        roof = (map_dim - corrdor_len) // 2
                        print(f"{map_name}: corrdor_len {corrdor_len}, roof {roof}")
                        cfg.agents_xy = [
                            (
                                self._rnd.choice(range(0, roof), 1)[0],
                                self._rnd.choice(range(0, map_dim), 1)[0],
                            ),
                            (
                                self._rnd.choice(range(roof + corrdor_len, map_dim), 1)[
                                    0
                                ],
                                self._rnd.choice(range(0, map_dim), 1)[0],
                            ),
                        ]
                        cfg.targets_xy = [
                            (
                                self._rnd.choice(range(roof + corrdor_len, map_dim), 1)[
                                    0
                                ],
                                self._rnd.choice(range(0, map_dim), 1)[0],
                            ),
                            (
                                self._rnd.choice(range(0, roof), 1)[0],
                                self._rnd.choice(range(0, map_dim), 1)[0],
                            ),
                        ]
                    if map_name in YIELD_SCENARIOS:
                        scenario = YIELD_SCENARIOS[map_name]
                        cfg.agents_xy = [
                            tuple(position) for position in scenario["agents_xy"]
                        ]
                        cfg.targets_xy = [
                            tuple(position) for position in scenario["targets_xy"]
                        ]
                        cfg.size = max(len(cfg.map), len(cfg.map[0]))
                        self._apply_bottleneck_step_limit(cfg, is_train=False)
                    elif map_name.startswith("bottlenecks9-v"):
                        cfg.size = max(len(cfg.map), len(cfg.map[0]))
                        if not map_name.startswith(TRAINING_BOTTLENECK_PREFIX):
                            self._sample_bottleneck_routes(cfg)
                        self._apply_bottleneck_step_limit(
                            cfg, is_train=("train" in map_name)
                        )
                    elif map_name.startswith("warehouse"):
                        cfg.size = max(len(cfg.map), len(cfg.map[0]))
                        self._warehouse_rooms[map_name] = self._extract_warehouse_rooms(
                            cfg.map, map_name
                        )

                    self._configs.append(cfg)
            if not self._configs:
                raise KeyError(
                    f"No map matching: {pattern}, among maps {sorted(MAPS_REGISTRY.keys())}"
                )
        self.print_configs = self._configs.copy()

    def _sample_bottleneck_routes(self, cfg):
        horizontal = cfg.map_name.removesuffix("-swap").endswith("-horizontal")
        rows, cols = len(cfg.map), len(cfg.map[0])
        length, width = (cols, rows) if horizontal else (rows, cols)

        room_a = [(r, c) for r in range(2) for c in range(width)]
        room_b = [(r, c) for r in range(length - 2, length) for c in range(width)]

        if cfg.map_name.endswith("-swap"):
            n_a = cfg.num_agents // 2
        else:
            n_a = (cfg.num_agents + 1) // 2
        n_b = cfg.num_agents - n_a

        starts_a = [
            room_a[i] for i in self._rnd.choice(len(room_a), n_a, replace=False)
        ]
        starts_b = [
            room_b[i] for i in self._rnd.choice(len(room_b), n_b, replace=False)
        ]
        targets_a = [
            room_b[i] for i in self._rnd.choice(len(room_b), n_a, replace=False)
        ]
        targets_b = [
            room_a[i] for i in self._rnd.choice(len(room_a), n_b, replace=False)
        ]

        agents = starts_a + starts_b
        targets = targets_a + targets_b
        if horizontal:
            agents = [(c, r) for r, c in agents]
            targets = [(c, r) for r, c in targets]

        cfg.agents_xy = agents
        cfg.targets_xy = targets
        if cfg.map_name.endswith("-swap"):
            cfg.agents_xy.reverse()
            cfg.targets_xy.reverse()

    def _apply_bottleneck_step_limit(self, cfg, is_train: bool):
        corridor_len = self._corridor_len(cfg)
        if self._episode_steps_slack is not None:
            cfg.max_episode_steps = (
                cfg.num_agents * corridor_len + self._episode_steps_slack
            )
        elif not is_train:
            cfg.max_episode_steps = cfg.num_agents * corridor_len + 500

    @staticmethod
    def _extract_warehouse_rooms(grid_matrix, map_name: str):
        rows, cols = len(grid_matrix), len(grid_matrix[0])
        if "ring-bridge" in map_name:
            if cols >= rows:
                mid_r = rows // 2
                room_a = [(r, c) for r in range(mid_r - 1, mid_r + 2) for c in range(1, 4) if grid_matrix[r][c] == 0]
                room_b = [(r, c) for r in range(mid_r - 1, mid_r + 2) for c in range(cols - 4, cols - 1) if grid_matrix[r][c] == 0]
            else:
                mid_c = cols // 2
                room_a = [(r, c) for r in range(1, 4) for c in range(mid_c - 1, mid_c + 2) if grid_matrix[r][c] == 0]
                room_b = [(r, c) for r in range(rows - 4, rows - 1) for c in range(mid_c - 1, mid_c + 2) if grid_matrix[r][c] == 0]
        elif "2route" in map_name or "pocket-aisle" in map_name:
            if cols >= rows:
                room_a = [(r, c) for r in range(1, 4) for c in range(1, 4) if grid_matrix[r][c] == 0]
                room_b = [(r, c) for r in range(1, 4) for c in range(cols - 4, cols - 1) if grid_matrix[r][c] == 0]
            else:
                room_a = [(r, c) for r in range(1, 4) for c in range(1, 4) if grid_matrix[r][c] == 0]
                room_b = [(r, c) for r in range(rows - 4, rows - 1) for c in range(1, 4) if grid_matrix[r][c] == 0]
        else:
            room_a = [
                (r, c)
                for r in range(rows // 2)
                for c in range(cols // 2)
                if grid_matrix[r][c] == 0
            ]
            room_b = [
                (r, c)
                for r in range(rows // 2, rows)
                for c in range(cols // 2, cols)
                if grid_matrix[r][c] == 0
            ]
        return room_a, room_b

    def _sample_warehouse_routes(self, cfg):
        room_a, room_b = self._warehouse_rooms[cfg.map_name]
        count_a = (cfg.num_agents + 1) // 2
        count_b = cfg.num_agents - count_a
        if min(len(room_a), len(room_b)) < max(count_a, count_b):
            raise ValueError(
                f"{cfg.map_name} has too few room cells for {cfg.num_agents} agents"
            )

        starts, goals = [], []
        for start_room, goal_room, count in (
            (room_a, room_b, count_a),
            (room_b, room_a, count_b),
        ):
            start_ids = self._rnd.choice(len(start_room), count, replace=False)
            goal_ids = self._rnd.choice(len(goal_room), count, replace=False)
            starts.extend(start_room[i] for i in start_ids)
            goals.extend(goal_room[i] for i in goal_ids)

        order = self._rnd.permutation(cfg.num_agents)
        cfg.agents_xy = [starts[i] for i in order]
        cfg.targets_xy = [goals[i] for i in order]

    @staticmethod
    def _corridor_len(cfg) -> int:
        rows, cols = len(cfg.map), len(cfg.map[0])
        is_horizontal = (
            cfg.map_name.removesuffix("-swap").endswith("-horizontal")
            or "yield-pocket-" in cfg.map_name
        )
        axis_len = cols if is_horizontal else rows
        return max(1, axis_len - 4)

    def reset(self, seed=None, **kwargs):
        self._rnd = np.random.default_rng(seed)
        if self._configs is not None and len(self._configs) >= 1:
            map_idx = self._rnd.integers(0, len(self._configs))
            cfg = deepcopy(self._configs[map_idx])
            if cfg.map_name.startswith(TRAINING_BOTTLENECK_PREFIX):
                self._sample_bottleneck_routes(cfg)
                self._apply_bottleneck_step_limit(cfg, is_train=True)
            elif cfg.map_name in self._warehouse_rooms:
                self._sample_warehouse_routes(cfg)
            self.env.unwrapped.grid_config = cfg
            self.env.unwrapped.grid_config.seed = seed
        return self.env.reset(seed=seed, **kwargs)


def main():
    env = create_env_base(config=Environment())
    env = wrap_preprocessors(env, config=PreprocessorConfig())
    env.reset()
    env.render()


if __name__ == "__main__":
    main()
