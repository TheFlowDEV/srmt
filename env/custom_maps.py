from pathlib import Path

import yaml

map_files = [
    "bottlenecks-9-330",
    "bottlenecks-9-330-variants",
    "test-bottlenecks-9-31000",
    "warehouse"
]

maps = {}
for file_name in map_files:
    with open(Path(__file__).parent / f"{file_name}.yaml", "r") as f:
        maps.update(**yaml.safe_load(f))

with Path(__file__).with_name("bottlenecks-yield.yaml").open(encoding="utf-8") as f:
    YIELD_SCENARIOS = yaml.safe_load(f)

for name, scenario in YIELD_SCENARIOS.items():
    maps[name] = scenario["map"] if "map" in scenario else maps[scenario["base_map"]]

MAPS_REGISTRY = maps
