"""FlashRelay's own CUDA kernels in the eager inference of its Details and Denoise
families: the attention masses of the routed tiles and the 8x8 window attention, here,
and the steps between a block's matrix products (blocks.py).

kernels.cu holds them as the repository's training extension had them
(https://github.com/Rift73/FlashRelay, MIT, traiNNer/csrc/flashrelay at commit e5c2fa6:
attn_pack_kernels.cu, norm_ffn_kernels.cu and common.cuh), instantiated for BF16, but for
the bounded Q/K norm, which it marks: the architecture had none then. kernels.ptx is that file
compiled, so that no compiler is needed: the NVIDIA driver assembles it for the GPU that
is present, once, and it is launched on PyTorch's current stream. kernels.ptx.txt says how
it was compiled."""

from __future__ import annotations

import ctypes
import logging
import re
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn

from spandrel.__helpers.rocm.common import plain_inference

logger = logging.getLogger("spandrel.attention")

# A kernel that fails to load or launch turns all off for the rest of the process.
TILE_MASSES = True
W8_ATTENTION = True
FUSED_BLOCKS = True

_PTX = Path(__file__).with_name("kernels.ptx")
_CUDA_ERROR_OUT_OF_MEMORY = 2

_lock = threading.Lock()
# Per GPU, the functions of its module by kernel name
_functions: dict[int, dict[str, ctypes.c_void_p]] = {}

# plain_inference's module: the kernels' operands have no weights of their own.
_WEIGHTLESS = nn.Module().eval()


class KernelError(RuntimeError):
    """The driver refused a kernel's load or launch."""


@lru_cache(maxsize=1)
def _driver() -> ctypes.CDLL:
    """The CUDA driver's library, which PyTorch loaded already."""
    if sys.platform == "win32":
        library = ctypes.WinDLL("nvcuda.dll")
    else:
        library = ctypes.CDLL("libcuda.so.1")
    pointer = ctypes.POINTER(ctypes.c_void_p)
    signatures = {
        "cuModuleLoadData": [pointer, ctypes.c_char_p],
        "cuModuleGetFunction": [pointer, ctypes.c_void_p, ctypes.c_char_p],
        "cuLaunchKernel": [
            ctypes.c_void_p,
            *[ctypes.c_uint] * 7,
            ctypes.c_void_p,
            pointer,
            pointer,
        ],
    }
    for name, arguments in signatures.items():
        function = getattr(library, name, None)
        if function is None:
            raise KernelError(f"the CUDA driver's library has no {name}")
        function.argtypes = arguments
    return library


def _check(error: int, what: str) -> None:
    if error == _CUDA_ERROR_OUT_OF_MEMORY:
        raise torch.OutOfMemoryError(f"CUDA out of memory: {what}")
    if error:
        raise KernelError(f"{what}: CUDA error {error}")


def _load(device: int) -> dict[str, ctypes.c_void_p]:
    """The kernels on GPU `device`, whose context is current, by their names in
    kernels.cu."""
    with _lock:
        functions = _functions.get(device)
        if functions is None:
            driver, ptx = _driver(), _PTX.read_bytes()
            module = ctypes.c_void_p()
            _check(driver.cuModuleLoadData(ctypes.byref(module), ptx), "load")
            functions = {}
            for symbol in re.findall(rb"\.visible \.entry (\w+)\(", ptx):
                function = ctypes.c_void_p()
                _check(
                    driver.cuModuleGetFunction(ctypes.byref(function), module, symbol),
                    "lookup",
                )
                # _ZN8fr_train23iet_qk_to_masses_kernelI...: the name after its length;
                # Lb1E is the template's `true`
                length, rest = re.fullmatch(rb"_ZN8fr_train(\d+)(\w+)", symbol).groups()
                name = rest[: int(length)].decode()
                functions[name + "<true>" * (b"Lb1E" in rest)] = function
            _functions[device] = functions
    return functions


Argument = torch.Tensor | int | float | ctypes.c_int64 | None


def _value(
    argument: Argument,
) -> ctypes.c_void_p | ctypes.c_int | ctypes.c_float | ctypes.c_int64:
    if isinstance(argument, ctypes.c_int64):
        return argument
    if isinstance(argument, int):
        return ctypes.c_int(argument)
    if isinstance(argument, float):
        return ctypes.c_float(argument)
    return ctypes.c_void_p(None if argument is None else argument.data_ptr())


def launch(
    kernel: str,
    blocks: int,
    threads: int,
    *arguments: Argument,
    rows: int = 1,
) -> None:
    """`blocks` x `rows` blocks of `threads` threads of a kernel. Its parameters are the
    arguments: a tensor (None: a null pointer), a C int, a C float or an int64_t."""
    device = next(a.device for a in arguments if isinstance(a, torch.Tensor))
    values = [_value(argument) for argument in arguments]
    parameters = (ctypes.c_void_p * len(values))(
        *(ctypes.addressof(value) for value in values)
    )
    with torch.cuda.device(device):
        function = _load(torch.cuda.current_device())[kernel]
        stream = torch.cuda.current_stream().cuda_stream
        _check(
            _driver().cuLaunchKernel(
                function, blocks, rows, 1, threads, 1, 1, 0, stream, parameters, None
            ),
            "launch",
        )


def has_bf16(device: torch.device) -> bool:
    """Whether `device` is an NVIDIA GPU with BF16 products (Ampere and later). PyTorch's
    own is_bf16_supported asks the current GPU, not the one a model is on, and always
    says yes on AMD."""
    return (
        device.type == "cuda"
        and torch.version.hip is None
        and torch.cuda.get_device_capability(device)[0] >= 8
    )


# Whether the forward this thread runs may take the kernels
_forward = threading.local()


@contextmanager
def kernels_for(image: torch.Tensor) -> Iterator[None]:
    """Lets the kernels run in the body's forward of `image` if it has a size they were
    checked at on a GPU: a width that, rounded up to a multiple of 4 as the model pads
    it, is one of 16 (the kernels cut whole strips of 8 of its tokens, 2 px each), and
    both sides over 64 px. Other sizes, and forwards outside of this, run in PyTorch."""
    height, width = image.shape[-2:]
    before = getattr(_forward, "checked", False)
    _forward.checked = -(-width // 4) % 4 == 0 and min(height, width) > 64
    try:
        yield
    finally:
        _forward.checked = before


def usable(*tensors: torch.Tensor) -> bool:
    """Whether the kernels may run on these operands: a forward of a size they were
    checked at (kernels_for), plain eager inference
    (plain_inference; autocast changes nothing in a kernel, so its callers turn it off)
    on a GPU that has_bf16, contiguous BF16."""
    return (
        getattr(_forward, "checked", False)
        and all(
            t.is_cuda and t.dtype == torch.bfloat16 and t.is_contiguous()
            for t in tensors
        )
        and has_bf16(tensors[0].device)
        and all(plain_inference(t, _WEIGHTLESS) for t in tensors)
    )


def failed(error: Exception) -> None:
    global TILE_MASSES, W8_ATTENTION, FUSED_BLOCKS
    TILE_MASSES = W8_ATTENTION = FUSED_BLOCKS = False
    logger.warning(
        "FlashRelay's CUDA kernels failed (%s: %s); using PyTorch's operations",
        type(error).__name__,
        error,
    )


def launch_tile_masses(q: torch.Tensor, k: torch.Tensor, scale: float) -> torch.Tensor:
    tiles = q.shape[0]
    out = torch.empty((tiles, 4), device=q.device, dtype=torch.float32)
    launch("iet_qk_to_masses_kernel", tiles, 256, q, k, out, tiles, scale)
    return out


def tile_masses(q: torch.Tensor, k: torch.Tensor, scale: float) -> torch.Tensor | None:
    """For 256 queries (M, 256, 32) against the 1024 keys (M, 1024, 32) of 4 tiles, the
    softmax over the tiles of each query's log-sum-exp, averaged over the queries (M, 4):
    subtracting the keys' mean, as the PyTorch path does, would not change it. None when
    the PyTorch path must run."""
    with torch.autocast(q.device.type, enabled=False):
        if not (
            TILE_MASSES
            and q.shape[1:] == (256, 32)
            and k.shape == (q.shape[0], 1024, 32)
            and usable(q, k)
        ):
            return None
    try:
        return launch_tile_masses(q, k, scale)
    except (KernelError, OSError) as error:
        failed(error)
        return None


def launch_w8_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
) -> torch.Tensor:
    windows = q.shape[0] * q.shape[1]
    out = torch.empty_like(q)
    # The kernel writes the log-sum-exps too, which training's backward reads.
    sums = torch.empty((windows, 64), device=q.device, dtype=torch.float32)
    kernel = "w8_flash_fwd_kernel"
    launch(kernel, windows, 128, q, k, v, out, sums, windows, scale)
    return out


def w8_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
) -> torch.Tensor | None:
    """softmax(q @ k^T * scale) @ v for windows of 64 tokens and heads of 32 channels,
    all (W, heads, 64, 32), or None when the PyTorch path must run."""
    with torch.autocast(q.device.type, enabled=False):
        if not (
            W8_ATTENTION
            and q.shape[2:] == (64, 32)
            and k.shape == v.shape == q.shape
            and usable(q, k, v)
        ):
            return None
    try:
        return launch_w8_attention(q, k, v, scale)
    except (KernelError, OSError) as error:
        failed(error)
        return None
