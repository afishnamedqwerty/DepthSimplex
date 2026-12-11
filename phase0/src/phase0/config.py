"""Hydra config composition. Entry points call ``compose(group=name, ..., overrides=[...])``."""
from __future__ import annotations

from omegaconf import OmegaConf

from phase0 import CONF


def compose(overrides: list[str] | None = None, **groups: str) -> dict:
    """Compose conf/<group>/<name>.yaml for each ``group=name`` plus Hydra-style dotted overrides."""
    from hydra import compose as hcompose
    from hydra import initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    if not (CONF / "config.yaml").exists():
        (CONF / "config.yaml").write_text("defaults:\n  - _self_\n")
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(CONF), version_base=None):
        cfg = hcompose(config_name="config", overrides=[f"+{g}={n}" for g, n in groups.items()] + list(overrides or []))
    return OmegaConf.to_container(cfg, resolve=True)


def load(group: str, name: str) -> dict:
    return OmegaConf.to_container(OmegaConf.load(CONF / group / f"{name}.yaml"), resolve=True)
