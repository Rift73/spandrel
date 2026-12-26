"""The forward of a bifocal block of FlashRelay's Details and Denoise families in fused
kernels, for eager BF16 inference on NVIDIA GPUs.

As PyTorch operations a block is about 80 kernels, most of which read and write the whole
token map for one step: a cast, a norm's part, a window's cut or its position factors. Here
each kernel does the steps between two matrix products in one pass, so a block is about 13,
and what depends on the weights alone (bounded gains, weight norms, position factors) is
computed once. The steps and their roundings to BF16 are the architecture's own."""

from __future__ import annotations

import ctypes
from typing import TYPE_CHECKING, NamedTuple
from weakref import WeakKeyDictionary

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .. import cuda
from . import (
    KernelError,
    failed,
    launch,
    launch_tile_masses,
    launch_w8_attention,
    usable,
)

if TYPE_CHECKING:
    from ..flashrelay_arch import BifocalBlock


class _Weights(NamedTuple):
    """A block's weights as its kernels and products take them."""

    source: tuple[int, int, torch.dtype]
    norm1: tuple[Tensor, Tensor, float]
    norm2: tuple[Tensor, Tensor, float]
    norm_g: tuple[Tensor, Tensor, float]
    qkvg: tuple[Tensor, Tensor | None]
    proj: tuple[Tensor, Tensor | None]
    fc1: tuple[Tensor, Tensor | None]
    fc2: tuple[Tensor, Tensor | None]
    depthwise: tuple[Tensor, Tensor, float]
    near: tuple[Tensor, Tensor]
    far: tuple[Tensor, Tensor] | None
    # A routed block's position factors, by the tiles down and across
    routed: dict[tuple[int, int], tuple[Tensor, ...]]


_weights: WeakKeyDictionary[nn.Module, _Weights] = WeakKeyDictionary()


def _source(block: BifocalBlock) -> tuple[int, int, torch.dtype]:
    weight = block.qkvg.weight
    version = -1 if weight.is_inference() else weight._version
    return weight.data_ptr(), version, weight.dtype


def _norm(norm: nn.LayerNorm) -> tuple[Tensor, Tensor, float]:
    effective = getattr(norm, "effective_weight", None)
    weight = norm.weight if effective is None else effective()
    return weight.float().contiguous(), norm.bias.float().contiguous(), float(norm.eps)


def _linear(weight: Tensor, bias: Tensor | None) -> tuple[Tensor, Tensor | None]:
    return weight.bfloat16(), None if bias is None else bias.bfloat16()


def weights_of(block: BifocalBlock) -> _Weights:
    """Kept until the block's weights move, are cast or are loaded again, which its first
    product's show."""
    source, kept = _source(block), _weights.get(block)
    if kept is not None and kept.source == source:
        return kept
    ffn = block.ffn
    dw = ffn.dw
    assert dw.bias is not None
    far = None
    if block.n_far > 0:
        assert block.far_pos is not None
        q, k = block.far_pos.factors_rect(32, 32)
        far = q.float().contiguous(), k.float().contiguous()
    near_q, near_k = block.near_pos.factors_rect(8, 8)
    kept = _weights[block] = _Weights(
        source,
        _norm(block.norm1),
        _norm(block.norm2),
        _norm(ffn.norm_g),
        _linear(block.effective_qkvg_weight(), block.qkvg.bias),
        _linear(block.proj.weight, block.proj.bias),
        _linear(ffn.fc1.weight, ffn.fc1.bias),
        _linear(ffn.fc2.weight, ffn.fc2.bias),
        (
            dw.weight.float().contiguous(),
            dw.bias.float().contiguous(),
            float(getattr(dw, "dw_gain", 1.0)),
        ),
        (near_q.float().contiguous(), near_k.float().contiguous()),
        far,
        {},
    )
    return kept


def _pads(size: int, window: int, shift: int) -> tuple[int, int, int]:
    """An axis' padding before and after, and its windows."""
    after = (-size - shift) % window
    return shift, after, (size + shift + after) // window


def _like(x: Tensor, *shape: int) -> Tensor:
    return torch.empty(shape, dtype=x.dtype, device=x.device)


def _statistics(rows: int, x: Tensor) -> tuple[Tensor, Tensor]:
    """Where the norm kernels write the means and deviations training's backward reads."""
    means = torch.empty((2, rows), dtype=torch.float32, device=x.device)
    return means[0], means[1]


def _norm1(w: _Weights, x: Tensor) -> Tensor:
    rows = x.numel() // 128
    y = torch.empty_like(x)
    weight, bias, eps = w.norm1
    launch(
        "ln128_gain_fwd_kernel",
        (rows + 7) // 8,
        128,
        *(x, weight, bias, y, *_statistics(rows, x)),
        *(ctypes.c_int64(rows), ctypes.c_int64(128), 1.0, eps),
    )
    return y


def _rest(w: _Weights, x: Tensor, gated: Tensor) -> Tensor:
    """The block from its gated attention on: the projection, the residual and the FFN."""
    rows = x.numel() // 128
    height, width = x.shape[1:3]
    delta = F.linear(gated, *w.proj)
    z, y = torch.empty_like(x), torch.empty_like(x)
    weight, bias, eps = w.norm2
    launch(
        "res_ln128_gain_fwd_kernel",
        (rows + 7) // 8,
        128,
        *(x, delta, weight, bias, z, y, *_statistics(rows, x)),
        *(ctypes.c_int64(rows), 1.0, eps),
    )
    wide = F.linear(y, *w.fc1)
    a, g = delta, y  # their memory, read already
    weight, bias, eps = w.norm_g
    launch(
        "gelu_split_ln128_fwd_kernel",
        (rows + 7) // 8,
        128,
        *(wide, weight, bias, a, g, *_statistics(rows, x)),
        *(ctypes.c_int64(rows), 1.0, eps),
    )
    del wide
    out = torch.empty_like(x)
    weight, bias, gain = w.depthwise
    down, across = (height + 7) // 8, (width + 7) // 8
    launch(
        "dw3x3_mul_nhwc_fwd_kernel",
        x.shape[0] * down * across,
        256,
        *(g, a, weight, bias, out),
        *(x.shape[0], height, width, down, across, gain),
        rows=2,
    )
    return z.add_(F.linear(out, *w.fc2))


def _takes(block: BifocalBlock, x: Tensor) -> bool:
    height, width = x.shape[1:3]
    return (
        cuda.FUSED_BLOCKS
        and not block.training
        and block.qk_norm
        and block.smooth_q_gate is None
        and x.shape[3] == 128
        and block.ffn.ffn_dim == 128
        and width % 8 == 0
        and min(height, width) > 32
        and block.qkvg.weight.dtype == torch.float32
        and usable(x)
    )


def _bifocal(block: BifocalBlock, x: Tensor) -> Tensor:
    w = weights_of(block)
    batch, height, width = x.shape[:3]
    near, far = block.n_near, block.n_far
    qkvg = F.linear(_norm1(w, x), *w.qkvg)

    top, bottom, down = _pads(height, 8, block.near_shift)
    left, right, across = _pads(width, 8, block.near_shift)
    near_pads = (top, bottom, left, right, down, across)
    shape = (batch * down * across, near, 64, 32)
    q, k, v = (_like(x, *shape) for _ in range(3))
    far_pads = (0,) * 6
    far_q = far_k = far_v = factors_q = factors_k = None
    if far:
        assert w.far is not None
        factors_q, factors_k = w.far
        shift = 16 if block.far_shift else 0
        ftop, fbottom, fdown = _pads(height, 32, shift)
        fleft, fright, facross = _pads(width, 32, shift)
        far_pads = (ftop, fbottom, fleft, fright, fdown, facross)
        shape = (batch * fdown * facross, far, 1024, 32)
        far_q, far_k, far_v = (_like(x, *shape) for _ in range(3))
    gate = torch.empty_like(x)
    padded = any(near_pads[:4]) or any(far_pads[:4])
    strips = batch * height * (width // 8)
    launch(
        "bifocal_pack_std_smem8_fwd_kernel" + "<true>" * padded,
        strips,
        256,
        *(qkvg, *w.near, factors_q, factors_k),
        *(q, k, v, far_q, far_k, far_v, gate),
        *(batch, height, width, near, far, *near_pads, *far_pads),
    )
    del qkvg
    out = launch_w8_attention(q, k, v, block.scale)
    del q, k, v
    far_out = None
    if far_q is not None and far_k is not None and far_v is not None:
        far_out = F.scaled_dot_product_attention(
            far_q, far_k, far_v, scale=block.scale
        ).contiguous()
        del far_q, far_k, far_v
    gated = torch.empty_like(x)
    launch(
        "unpack_gate_std_smem8_fwd_kernel",
        strips,
        128,
        *(out, far_out, gate, gated),
        *(batch, height, width, near, far),
        *(top, left, down, across),
        *(far_pads[0], far_pads[2], far_pads[4], far_pads[5]),
    )
    return _rest(w, x, gated)


def bifocal_block(block: BifocalBlock, x: Tensor) -> Tensor | None:
    """The block's output, or None when its PyTorch path must run."""
    with torch.autocast(x.device.type, enabled=False):
        if not _takes(block, x):
            return None
        try:
            return _bifocal(block, x)
        except (KernelError, OSError) as error:
            failed(error)
            return None


def _routed(
    block: BifocalBlock,
    x: Tensor,
    role: str,
    seed: tuple[Tensor, Tensor] | None,
    reuse: Tensor | None,
) -> tuple[Tensor, tuple[Tensor, Tensor] | None, Tensor]:
    # Imported here: the architecture imports this file.
    from .. import flashrelay_arch as arch

    w = weights_of(block)
    batch, height, width = x.shape[:3]
    near, far = block.n_near, block.n_far
    qkvg = F.linear(_norm1(w, x), *w.qkvg)
    pixels = batch * height * width
    launch("qk_bound_norm_kernel", pixels // 8, 256, qkvg, ctypes.c_int64(pixels))

    top, bottom, down = _pads(height, 8, block.near_shift)
    left, right, across = _pads(width, 8, block.near_shift)
    windows = batch * down * across
    q, k, v = (_like(x, windows, near, 64, 32) for _ in range(3))
    launch(
        "pack_window_qkv_fwd_kernel",
        windows * near,
        256,
        *(qkvg, *w.near, q, k, v, batch, height, width),
        *(8, top, bottom, left, right, down, across, 0, near),
    )
    out = launch_w8_attention(q, k, v, block.scale)
    del q, k, v

    _, below, th = _pads(height, 16, 0)
    _, beside, tw = _pads(width, 16, 0)
    tiles = th * tw
    factors = w.routed.get((th, tw))
    if factors is None:
        assert block.far_pos is not None
        tables = arch.fourier_local_and_axis(block.far_pos, th, tw)
        factors = tuple(table.float().contiguous() for table in tables)
        w.routed[th, tw] = factors
    q_local, k_local, *rotations = factors
    grid = (batch, height, width, below, beside, th, tw)

    def tiled(qkvg: Tensor, first_head: int) -> Tensor:
        """Each tile's 256 tokens of the heads from `first_head` on, q's then k's."""
        q = _like(x, batch * far * tiles, 1, 256, 32)
        launch(
            "iet_pack_q_fwd_kernel",
            batch * far * tiles * 4,
            256,
            *(qkvg, q_local, q, *grid, first_head, far),
        )
        return q

    q = tiled(qkvg, near)
    if role == "reuse":
        assert reuse is not None
        ids = reuse
    else:
        dq, dk = (
            F.normalize(
                t[:, 0, :, :24].float().mean(1).view(batch, far, tiles, 24),
                dim=-1,
                eps=1e-6,
            )
            for t in (q, tiled(qkvg, 4 + near))
        )
        ids = arch.route_tiles(role, dq, dk, seed, th, tw)
    ids = ids.contiguous()
    k, v = (_like(x, batch * far * tiles, 1, 1024, 32) for _ in range(2))
    launch(
        "iet_pack_kv_rot_fwd_kernel",
        batch * far * tiles * 16,
        256,
        *(qkvg, ids, k_local, *rotations, k, v, *grid, near, far),
    )
    gate = torch.empty_like(x)
    launch(
        "copy_gate_from_qkvg_kernel",
        pixels // 16 + (pixels % 16 > 0),
        256,
        *(qkvg, gate, ctypes.c_int64(pixels)),
    )
    del qkvg
    if role == "seed":
        masses = launch_tile_masses(q[:, 0], k[:, 0], block.scale)
        seed = ids, masses.view(batch, far, tiles, 4)
    far_out = F.scaled_dot_product_attention(q, k, v, scale=block.scale).contiguous()
    del q, k, v
    gated = torch.empty_like(x)
    launch(
        "iet_unpack_gate_smem8_fwd_kernel",
        batch * height * (width // 8),
        128,
        *(out, far_out, gate, gated),
        *(batch, height, width, near, far, top, left, down, across, th, tw),
    )
    return _rest(w, x, gated), seed, ids


def routed_block(
    block: BifocalBlock,
    x: Tensor,
    role: str,
    seed: tuple[Tensor, Tensor] | None,
    reuse: Tensor | None,
) -> tuple[Tensor, tuple[Tensor, Tensor] | None, Tensor] | None:
    """What the architecture's _run_iet_block returns, or None when it must run."""
    with torch.autocast(x.device.type, enabled=False):
        if not _takes(block, x):
            return None
        try:
            return _routed(block, x, role, seed, reuse)
        except (KernelError, OSError) as error:
            failed(error)
            return None
