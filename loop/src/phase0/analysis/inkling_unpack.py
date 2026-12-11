"""Decode one selected NVFP4 or MXFP8 expert projection to BF16 on older CUDA devices."""
import torch
import triton
import triton.language as tl


@triton.jit
def _unpack(weight, scales, factor, table, scale_table, expert, out,
            rows: tl.constexpr, cols: tl.constexpr, packed: tl.constexpr,
            gate_up: tl.constexpr, tile: tl.constexpr):
    flat = tl.program_id(0) * tile + tl.arange(0, tile)
    row = flat // cols
    if gate_up:
        row = 2 * (row % (rows // 2)) + row // (rows // 2)
    offset = (tl.load(expert) * rows + row) * cols + flat % cols
    valid = flat < rows * cols
    if packed:
        byte = tl.load(weight + offset // 2, valid, other=0)
        code = (byte >> ((offset % 2) * 4)) & 15
        scale_code = tl.load(scales + offset // 16, valid, other=0)
        scale = tl.load(scale_table + scale_code.to(tl.int32))
        value = tl.load(table + code.to(tl.int32)) * scale * tl.load(factor + tl.load(expert))
    else:
        code = tl.load(weight + offset, valid, other=0)
        exponent = tl.load(scales + offset // 32, valid, other=127).to(tl.int32) - 127
        value = tl.load(table + code.to(tl.int32)) * tl.exp2(exponent.to(tl.float32))
    tl.store(out + flat, value, valid)


def unpack(proj, index, device_index=None):
    packed = hasattr(proj, "amax")
    rows, cols = proj.weight.shape[1:]
    if packed:
        cols *= 2
    weight, scale, factor = proj.weight, proj.scale, proj.factor
    if device_index is not None:
        expert = index.item()
        weight = weight[expert:expert+1].to(index.device)
        scale = scale[expert:expert+1].to(index.device)
        factor = factor[expert:expert+1] if packed else factor
        index = device_index
    output = torch.empty((rows, cols), dtype=torch.bfloat16, device=index.device)
    _unpack[(triton.cdiv(output.numel(), 512),)](
        weight.view(torch.uint8), scale.view(torch.uint8), factor, proj.values, proj.fp8,
        index.reshape(1), output, rows, cols, packed, proj.gate_up, 512,
    )
    return output
