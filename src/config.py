import yaml
from pathlib import Path


class Config:
    def __init__(self, config_dict: dict):
        for key, value in config_dict.items():
            if isinstance(value, dict):
                value = Config(value)
            setattr(self, key, value)

    @classmethod
    def from_yaml(cls, path: Path) -> "Config":
        with open(path) as f:
            config_dict = yaml.safe_load(f)
        return cls(config_dict)

    def override(self, flat: dict) -> None:
        """Apply dotted-key overrides, e.g. {"train.lr": 0.001, "data.batch_size": 64}."""
        for key, val in flat.items():
            parts = key.split(".")
            obj = self
            for part in parts[:-1]:
                obj = getattr(obj, part)
            setattr(obj, parts[-1], val)
