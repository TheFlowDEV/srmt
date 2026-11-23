from sys import argv

from srmt.training_config import ExperimentBtlnck
from srmt.training_utils import run, create_sf_config


def recursive_update(experiment: dict, key, value):
    if key in experiment:
        experiment[key] = value
        return True
    else:
        for k, v in experiment.items():
            if isinstance(v, dict):
                if recursive_update(v, key, value):
                    return True
        return False


def update_dict(target_dict, keys, values):
    for key, value in zip(keys, values):
        if recursive_update(target_dict, key, value):
            print(f"Updated {key} to {value}")
        else:
            raise KeyError(f"Could not find {key} in experiment")


def parse_value(val: str):
    val = val.strip()
    if (val.startswith('"') and val.endswith('"')) or (
        val.startswith("'") and val.endswith("'")
    ):
        val = val[1:-1]
    val_lower = val.lower()
    if val_lower == "true":
        return True
    if val_lower == "false":
        return False
    try:
        if "." in val:
            return float(val)
        return int(val)
    except ValueError:
        return val


def parse_args_to_items(argv_):
    keys = []
    values = []
    i = 1
    while i < len(argv_):
        arg = argv_[i]
        if "=" in arg:
            key, value = arg.split("=", 1)
            key = key.replace("--", "")
            keys.append(key)
            values.append(parse_value(value))
            i += 1
        elif arg.startswith("--"):
            key = arg.replace("--", "")
            if i + 1 < len(argv_) and not argv_[i + 1].startswith("--"):
                values.append(parse_value(argv_[i + 1]))
                i += 2
            else:
                values.append(True)
                i += 1
            keys.append(key)
        else:
            i += 1

    return keys, values


def main():
    experiment = ExperimentBtlnck()
    experiment = create_sf_config(experiment).__dict__
    keys, values = parse_args_to_items(list(argv))
    update_dict(experiment, keys, values)
    run(config=experiment)


if __name__ == "__main__":
    main()
