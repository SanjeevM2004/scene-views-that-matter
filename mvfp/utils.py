import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml


def load_config(path: str, overrides=()):
    """YAML config with dotted CLI overrides, e.g. train.steps=200."""
    cfg = yaml.safe_load(Path(path).read_text())
    for item in overrides:
        key, value = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse(value)
    return cfg


def _parse(value: str):
    """yaml.safe_load, but also accept '1e-3' (YAML 1.1 reads it as a string)."""
    v = yaml.safe_load(value)
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            pass
    return v


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def append_jsonl(path: Path, record: dict):
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")
