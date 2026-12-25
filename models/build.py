"""Construction of the longitudinal model from a YAML preset or checkpoint."""

from pathlib import Path

import yaml

from .five_d import FiveDfCF, add_lora

PRESETS = Path(__file__).resolve().parents[1] / "configs" / "longitudinal"


def load_config(name="tiny"):
    path = (
        PRESETS / f"{name}.yaml"
        if str(name) in {"tiny", "base", "smoke"}
        else Path(name)
    )
    cfg = yaml.safe_load(path.read_text())
    if "MODEL" in cfg:
        raise ValueError(
            "Legacy image preset. Use configs/longitudinal/{tiny,base,smoke}.yaml"
        )
    return cfg


def build_model(config="tiny", *, rank=0):
    cfg = config if isinstance(config, dict) else load_config(config)
    model = FiveDfCF(cfg)
    return add_lora(model, rank) if rank else model
