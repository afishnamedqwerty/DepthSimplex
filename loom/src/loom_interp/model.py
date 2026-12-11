"""Model loading and runtime architecture introspection for LoomFormer / LoomPythia (arXiv:2611.30634).

Supports `Caiyun-AI/LoomPythia-2.8B` (dual-stream vector + per-token matrix memory with vertical
MShift/MRead/MWrite attention) and matched baseline `Caiyun-AI/mHC-Pythia-2.8B`.
"""

from dataclasses import dataclass, field
import re

import torch
import torch.nn as nn

LOOM_DEFAULT_MODEL = "Caiyun-AI/LoomPythia-2.8B"
MHC_BASELINE_MODEL = "Caiyun-AI/mHC-Pythia-2.8B"

_VERTICAL_PAT = re.compile(r"(loom|vertical|mread|mwrite|mshift|m_read|m_write|m_shift|mem_gate|matrix)", re.I)
_LAYER_LIST_NAMES = ("layers", "h", "blocks", "decoder_layers")


@dataclass
class LoomArchMap:
    """Discovered hook targets on a loaded LoomFormer or baseline Pythia/mHC model."""

    model_class: str
    num_layers: int
    hidden_size: int
    layer_list_path: str
    vertical_modules: list[str] = field(default_factory=list)
    attention_modules: list[str] = field(default_factory=list)
    mlp_modules: list[str] = field(default_factory=list)
    final_norm_path: str | None = None
    lm_head_path: str | None = None
    has_matrix_memory: bool = False

    def to_dict(self) -> dict:
        return dict(
            model_class=self.model_class,
            num_layers=self.num_layers,
            hidden_size=self.hidden_size,
            layer_list_path=self.layer_list_path,
            n_vertical_modules=len(self.vertical_modules),
            vertical_modules=self.vertical_modules,
            n_attention_modules=len(self.attention_modules),
            n_mlp_modules=len(self.mlp_modules),
            final_norm_path=self.final_norm_path,
            lm_head_path=self.lm_head_path,
            has_matrix_memory=self.has_matrix_memory,
        )


def _find_layer_list(model: nn.Module) -> tuple[str, nn.ModuleList]:
    best: tuple[str, nn.ModuleList] | None = None
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) > 0:
            leaf = name.split(".")[-1]
            if leaf in _LAYER_LIST_NAMES:
                return name, mod
            if best is None or len(mod) > len(best[1]):
                best = (name, mod)
    if best is None:
        raise ValueError(f"Could not locate transformer layer ModuleList on {type(model).__name__}")
    return best


def get_submodule_by_path(model: nn.Module, path: str) -> nn.Module:
    cur: nn.Module = model
    for part in path.split("."):
        if part.isdigit():
            cur = cur[int(part)]  # type: ignore[index]
        else:
            cur = getattr(cur, part)
    return cur


def inspect_loom_architecture(model: nn.Module) -> LoomArchMap:
    """Introspect a loaded LoomFormer / LoomPythia / mHC model to locate dual-stream hook sites."""
    layer_path, layers = _find_layer_list(model)
    cfg = getattr(model, "config", None)
    hidden_size = int(
        getattr(cfg, "hidden_size", 0)
        or getattr(cfg, "d_model", 0)
        or getattr(cfg, "n_embd", 0)
    )

    vertical_mods, attn_mods, mlp_mods = [], [], []
    final_norm, lm_head = None, None
    layer_item_re = re.compile(rf"^{re.escape(layer_path)}\.\d+$")
    for name, mod in model.named_modules():
        if not name or name == layer_path or layer_item_re.match(name):
            continue
        leaf = name.split(".")[-1].lower()
        cls_name = type(mod).__name__.lower()
        if name.startswith(layer_path + ".") and (_VERTICAL_PAT.search(leaf) or _VERTICAL_PAT.search(cls_name)):
            vertical_mods.append(name)
        if name.startswith(layer_path + "."):
            depth_after = name[len(layer_path) + 1 :].split(".")
            if len(depth_after) == 2:
                sub = depth_after[1].lower()
                if "attn" in sub or "attention" in sub:
                    attn_mods.append(name)
                elif "mlp" in sub or "ffn" in sub:
                    mlp_mods.append(name)
        if leaf in ("final_layer_norm", "norm", "ln_f") and not name.startswith(layer_path + "."):
            final_norm = name
        if leaf in ("embed_out", "lm_head"):
            lm_head = name

    return LoomArchMap(
        model_class=type(model).__name__,
        num_layers=len(layers),
        hidden_size=hidden_size,
        layer_list_path=layer_path,
        vertical_modules=vertical_mods,
        attention_modules=attn_mods,
        mlp_modules=mlp_mods,
        final_norm_path=final_norm,
        lm_head_path=lm_head,
        has_matrix_memory=len(vertical_mods) > 0,
    )


def load_loom_model(
    model_id: str = LOOM_DEFAULT_MODEL,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device_map: str | dict = "auto",
    revision: str | None = None,
):
    """Load a HuggingFace LoomPythia / LoomFormer / mHC checkpoint with `trust_remote_code=True`."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=revision,
            torch_dtype=dtype,
            device_map=device_map,
            trust_remote_code=True,
        )
        .eval()
        .requires_grad_(False)
    )
    return model, tok
