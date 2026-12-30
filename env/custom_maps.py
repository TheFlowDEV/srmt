from pathlib import Path

import yaml

map_files = [
    "bottlenecks-9-330",
    "bottlenecks-9-330-variants",
    "test-bottlenecks-9-31000",
    "warehouse",
    "training-maps",
]

maps = {}
for file_name in map_files:
    with open(Path(__file__).parent / f"{file_name}.yaml", "r") as f:
        maps.update(**yaml.safe_load(f))

with Path(__file__).with_name("bottlenecks-yield.yaml").open(encoding="utf-8") as f:
    YIELD_SCENARIOS = yaml.safe_load(f)

for name, scenario in YIELD_SCENARIOS.items():
    maps[name] = scenario["map"] if "map" in scenario else maps[scenario["base_map"]]


def generate_parallel_pipes_map(
    num_tubes: int,
    tube_len: int,
    room_depth: int = 3,
    wall_gap: int = 4,
    edge_pad: int = 1,
    vertical: bool = False,
) -> str:
    """Generate an enclosed warehouse map with parallel blind single-cell corridors.

    With wall_gap=4 and tube_len >= 14, agents meeting near the middle of any tube
    see solid walls in their 9x9 observation window (obs_radius=4) and must rely on
    communication/memory priority rules rather than visible exits.
    """
    inner_h = 2 * edge_pad + num_tubes + (num_tubes - 1) * wall_gap
    inner_w = 2 * room_depth + tube_len
    tube_rows = {edge_pad + i * (wall_gap + 1) for i in range(num_tubes)}

    grid = [["#" for _ in range(inner_w + 2)] for _ in range(inner_h + 2)]
    for r in range(inner_h):
        for c in range(inner_w):
            in_left_room = c < room_depth
            in_right_room = c >= room_depth + tube_len
            in_tube = r in tube_rows
            if in_left_room or in_right_room or in_tube:
                grid[r + 1][c + 1] = "."

    if vertical:
        grid = [list(row) for row in zip(*grid)]

    return "\n".join("".join(row) for row in grid)


def build_parallel_pipes_registry() -> dict:
    generated = {}
    configs = [
        (2, 14),
        (2, 18),
        (2, 24),
        (3, 14),
        (3, 18),
        (3, 24),
    ]
    for num_tubes, tube_len in configs:
        base_name = f"warehouse8-pipes-{num_tubes}x{tube_len}"
        generated[base_name] = generate_parallel_pipes_map(
            num_tubes=num_tubes,
            tube_len=tube_len,
            room_depth=3,
            wall_gap=4,
            edge_pad=1,
            vertical=False,
        )
        generated[f"{base_name}-vertical"] = generate_parallel_pipes_map(
            num_tubes=num_tubes,
            tube_len=tube_len,
            room_depth=3,
            wall_gap=4,
            edge_pad=1,
            vertical=True,
        )
    return generated


maps.update(build_parallel_pipes_registry())

MAPS_REGISTRY = maps
