"""Low-memory reference inference for the original variable-loop safetensors on one CUDA device.

Keep published expert bytes on the GPU and expand the selected expert before its linear operation.
All routing, activations, convolutions, attention, gates and accumulation use the HF eager model.
"""
import json
import mmap
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoConfig, Inkling2LoopForConditionalGeneration
from transformers.conversion_mapping import get_checkpoint_conversion_mapping, register_checkpoint_conversion_mapping
from transformers.core_model_loading import Inkling2LoopDequantizeExperts, Interleave


class PackedProjection(torch.nn.Module):
    def __init__(self, tensors, gate_up, cpu_packed=False):
        super().__init__()
        for name, tensor in tensors.items():
            self.register_buffer(name, tensor, persistent=False)
        self.gate_up = gate_up
        device = torch.device("cuda:0") if cpu_packed else self.weight.device
        self.register_buffer("fp8", torch.arange(256).byte().view(torch.float8_e4m3fn).float().to(device),
                             persistent=False)
        self.register_buffer("values", torch.tensor(Inkling2LoopDequantizeExperts.E2M1_VALUES, device=device)
                             if hasattr(self, "amax") else self.fp8, persistent=False)
        self.register_buffer("factor", (self.amax.float()/self.denominator.float()).to(device) if hasattr(self, "amax")
                             else torch.ones(1, device=device), persistent=False)
        self.register_buffer("device_index", torch.zeros((), dtype=torch.long, device=device) if cpu_packed else None,
                             persistent=False)

    def __getitem__(self, index):
        from .inkling_unpack import unpack
        result = unpack(self, index, self.device_index)
        return result.float() if getattr(self, "_layout_audit_fp32", False) else result

    def reference(self, index):
        # The eager expert implementation indexes each projection by a single routed expert.
        i = int(index)
        inputs = {}
        for name in ("weight", "scale", "amax", "denominator"):
            tensor = getattr(self, name, None)
            if tensor is not None:
                # The outer-scale denominator is a checkpoint scalar.
                inputs[name] = tensor if name == "denominator" else tensor[i:i+1]
        dense = Inkling2LoopDequantizeExperts().convert(
            inputs, ["weight", "scale", "amax", "denominator"], ["dense"])["dense"]
        if self.gate_up:
            dense = Interleave(dim=1).convert({"dense": dense}, ["dense"], ["dense"])["dense"]
        return dense[0]


class PackedInkling(Inkling2LoopForConditionalGeneration):
    def __init__(self, config):
        super().__init__(config)
        # from_pretrained constructs the banks on meta. Drop their placeholders before materialization.
        for layer in self.model.language_model.layers:
            del layer.mlp.experts.gate_up_proj
            del layer.mlp.experts.down_proj


class RecomputedExperts(torch.nn.Module):
    def __init__(self, experts):
        super().__init__()
        self.experts = experts

    def forward(self, hidden, indices, weights):
        if torch.is_grad_enabled() and (hidden.requires_grad or weights.requires_grad):
            from torch.utils.checkpoint import checkpoint
            return checkpoint(self.experts, hidden, indices, weights, use_reentrant=False, preserve_rng_state=False)
        return self.experts(hidden, indices, weights)


def mapped_tensor(file, start, item):
    """Map just one packed tensor so the host need not reserve the whole checkpoint."""
    left, right = item["data_offsets"]
    offset = start + left
    boundary = offset - offset % mmap.ALLOCATIONGRANULARITY
    backing = mmap.mmap(file.fileno(), start + right - boundary, access=mmap.ACCESS_COPY, offset=boundary)
    dtype = {"U8": torch.uint8, "F8_E4M3": torch.float8_e4m3fn, "F32": torch.float32}[item["dtype"]]
    return torch.frombuffer(backing, dtype=dtype, count=torch.Size(item["shape"]).numel(),
                            offset=offset-boundary).reshape(item["shape"])


def load_packed(snapshot, cpu_expert_layers=()):
    snapshot = Path(snapshot)
    cfg = AutoConfig.from_pretrained(snapshot)
    if cfg.model_type != "inkling2_loop":
        raise ValueError("Expected an Inkling 2 Loop snapshot")
    if getattr(cfg, "quantization_config", {}).get("quant_method") == "modelopt":
        del cfg.quantization_config  # The packed banks below handle these checkpoint tensors.
    register_checkpoint_conversion_mapping("PackedInkling", get_checkpoint_conversion_mapping("inkling2_loop"),
                                          overwrite=True)
    path = snapshot / "model-00001-of-00001.safetensors"
    with (safe_open(path, framework="pt", device="cpu", backend="pread") as f, path.open("rb") as mapped):
        header_size = int.from_bytes(mapped.read(8), "little")
        metadata = json.loads(mapped.read(header_size))
        standard = {k: f.get_slice(k) for k in f.keys() if ".mlp.experts." not in k}
        model, info = PackedInkling.from_pretrained(None, config=cfg, state_dict=standard, dtype=torch.bfloat16,
                                                    device_map={"": "cuda:0"}, experts_implementation="eager",
                                                    attn_implementation="eager", output_loading_info=True)
        pos = "model.vision_tower.embeddings.position_embedding.weight"
        if pos in info["missing_keys"] and pos+".weight" in info["unexpected_keys"]:
            # Transformers 5.24.1 applies the positional embedding rename twice on this subclass.
            weight = model.get_parameter(pos)
            source = f.get_tensor("model.visual.backbone.embeddings.position_embedding")
            if weight.shape != source.shape:
                raise ValueError("Unexpected vision position embedding shape")
            with torch.no_grad():
                weight.copy_(source)
            info["missing_keys"].remove(pos)
            info["unexpected_keys"].remove(pos+".weight")
        if any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs", "conversion_errors", "unexpected_keys")):
            raise RuntimeError(f"Incomplete non-expert checkpoint load: {info}")
        del standard
        keys = set(f.keys())
        for i, layer in enumerate(model.model.language_model.layers):
            cpu_packed = i in cpu_expert_layers
            for source, target in (("w13", "gate_up_proj"), ("w2", "down_proj")):
                prefix = f"model.llm.layers.{i}.mlp.experts.{source}_weight"
                names = {"weight": "", "scale": "_scale", "amax": "_amax", "denominator": "_outer_scale_denominator"}
                tensors = {name: (mapped_tensor(mapped, 8 + header_size, metadata[prefix + suffix])
                                  if cpu_packed else f.get_tensor(prefix + suffix).cuda())
                           for name, suffix in names.items()
                           if prefix + suffix in keys}
                if set(tensors) not in ({"weight", "scale"}, set(names)):
                    raise ValueError(f"Incomplete quantized projection {prefix}")
                projection = PackedProjection(tensors, source == "w13", cpu_packed)
                chosen = torch.tensor(i % projection.weight.shape[0], device="cuda:0")
                torch.testing.assert_close(projection[chosen], projection.reference(chosen).to(chosen.device),
                                           atol=0, rtol=0)
                setattr(layer.mlp.experts, target, projection)
            layer.mlp.experts = RecomputedExperts(layer.mlp.experts)
    return model.eval().requires_grad_(False)
