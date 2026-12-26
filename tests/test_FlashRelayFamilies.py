from __future__ import annotations

import copy
import ctypes
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from spandrel import MAIN_REGISTRY, ImageModelDescriptor
from spandrel.architectures import FlashRelayFamilies
from spandrel.architectures.FlashRelay.__arch.flashrelay_arch import flashrelay
from spandrel.architectures.FlashRelayFamilies import (
    FlashRelayDenoise,
    FlashRelayDenoiseArch,
    FlashRelayDetails,
    FlashRelayDetailsArch,
)
from spandrel.architectures.FlashRelayFamilies.__arch import cuda, flashrelay_arch
from spandrel.architectures.FlashRelayFamilies.__arch.cuda import blocks

from .util import skip_if_unchanged

skip_if_unchanged(__file__)

Family = type[FlashRelayDetails] | type[FlashRelayDenoise]

IDS = {
    FlashRelayDetails: "FlashRelayDetails",
    FlashRelayDenoise: "FlashRelayDenoise",
}
MARKERS = {FlashRelayDetails: 312, FlashRelayDenoise: 12}
SCHEMA_KEY = "_flashrelay_schema"


def add_noise(model: torch.nn.Module, seed: int) -> None:
    # A new model's group and tail convolutions are zero: seeded noise on every weight
    # makes every path count.
    torch.manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.02)


def noisy_model(family: Family, seed: int = 0) -> FlashRelayDetails | FlashRelayDenoise:
    model = family().eval()
    add_noise(model, seed)
    return model


@pytest.fixture(scope="module", params=list(IDS), ids=lambda f: IDS[f])
def family(request: pytest.FixtureRequest) -> Family:
    return request.param


@pytest.fixture(scope="module")
def source(family: Family) -> FlashRelayDetails | FlashRelayDenoise:
    return noisy_model(family)


@pytest.fixture(scope="module")
def state(
    source: FlashRelayDetails | FlashRelayDenoise,
) -> dict[str, torch.Tensor]:
    return {key: value.clone() for key, value in source.state_dict().items()}


@pytest.fixture(scope="module")
def image() -> torch.Tensor:
    generator = torch.Generator().manual_seed(1)
    return torch.rand(1, 3, 48, 64, generator=generator)


def run(model: torch.nn.Module, image: torch.Tensor) -> torch.Tensor:
    with torch.inference_mode():
        return model(image)


def test_load(
    family: Family,
    source: FlashRelayDetails | FlashRelayDenoise,
    state: dict[str, torch.Tensor],
    image: torch.Tensor,
):
    assert state[SCHEMA_KEY].tolist() == [MARKERS[family], 0, 0]
    descriptor = MAIN_REGISTRY.load(state)
    assert isinstance(descriptor, ImageModelDescriptor)
    assert descriptor.architecture.id == IDS[family]
    assert isinstance(descriptor.model, family)
    assert descriptor.scale == 2
    assert descriptor.input_channels == 3
    assert descriptor.output_channels == 3
    assert descriptor.purpose == "SR"
    assert not any(m.training for m in descriptor.model.modules())
    assert not any(p.requires_grad for p in descriptor.model.parameters())

    output = run(descriptor.model, image)
    assert output.shape == (1, 3, 96, 128)
    assert torch.equal(output, run(source, image))
    bicubic = torch.nn.functional.interpolate(image, scale_factor=2, mode="bicubic")
    assert not torch.allclose(output, bicubic, atol=1e-2)


def test_each_family_is_its_own(state: dict[str, torch.Tensor], family: Family):
    detected = {
        arch.id
        for arch in (FlashRelayDetailsArch(), FlashRelayDenoiseArch())
        if arch.detect(state)
    }
    assert detected == {IDS[family]}


@pytest.mark.parametrize("arch_version", [1, 2, 3])
def test_versions_1_to_3_stay_flashrelay(arch_version: int):
    old = flashrelay(arch_version=arch_version).eval()
    add_noise(old, 0)
    folded = copy.deepcopy(old).prepare_for_export()
    for state in (old.state_dict(), folded.state_dict()):
        assert not FlashRelayDetailsArch().detect(state)
        assert not FlashRelayDenoiseArch().detect(state)
        assert MAIN_REGISTRY.load(state).architecture.id == "FlashRelay"


def test_orig_mod_prefix(
    family: Family,
    source: FlashRelayDetails | FlashRelayDenoise,
    state: dict[str, torch.Tensor],
    image: torch.Tensor,
):
    descriptor = MAIN_REGISTRY.load({"_orig_mod." + k: v for k, v in state.items()})
    assert descriptor.architecture.id == IDS[family]
    assert torch.equal(run(descriptor.model, image), run(source, image))


def test_descriptor_round_trip(
    source: FlashRelayDetails | FlashRelayDenoise,
    state: dict[str, torch.Tensor],
    image: torch.Tensor,
):
    # The model keeps the file's own state, which its converter takes.
    kept = MAIN_REGISTRY.load(state).model.state_dict()
    assert kept.keys() == state.keys()
    assert all(torch.equal(kept[key], value) for key, value in state.items())
    assert torch.equal(run(MAIN_REGISTRY.load(kept).model, image), run(source, image))


def test_half_precision_file_and_averaged_marker(
    state: dict[str, torch.Tensor], image: torch.Tensor
):
    # The architecture's own loader takes FP32 weights and an int32 marker only.
    half = {k: v.half() if v.is_floating_point() else v for k, v in state.items()}
    half[SCHEMA_KEY] = state[SCHEMA_KEY] * 0.3 + state[SCHEMA_KEY] * 0.7 - 1e-6
    assert half[SCHEMA_KEY].is_floating_point()
    model = MAIN_REGISTRY.load(half).model
    assert all(p.dtype == torch.float32 for p in model.parameters())
    assert torch.equal(model.state_dict()[SCHEMA_KEY], state[SCHEMA_KEY])
    exact = run(MAIN_REGISTRY.load(state).model, image)
    assert torch.allclose(run(model, image), exact, atol=1e-2)


@pytest.mark.parametrize("marker", [None, [3, 0, 0], [311, 0, 0], [15, 0, 0]])
def test_other_markers_are_refused(
    marker: list[int] | None, state: dict[str, torch.Tensor]
):
    other = {k: v for k, v in state.items() if k != SCHEMA_KEY}
    if marker is not None:
        other[SCHEMA_KEY] = torch.tensor(marker, dtype=torch.int32)
    with pytest.raises(ValueError, match="marker|schema"):
        MAIN_REGISTRY.load(other)


def test_a_folded_file_is_refused(source: FlashRelayDetails | FlashRelayDenoise):
    folded = source.prepare_for_export().state_dict()
    with pytest.raises(ValueError, match="raw unfused"):
        MAIN_REGISTRY.load(folded)


def test_sizes(
    source: FlashRelayDetails | FlashRelayDenoise, state: dict[str, torch.Tensor]
):
    # The model pads a size that is no multiple of 4 itself: the descriptor does not.
    descriptor = MAIN_REGISTRY.load(state)
    assert isinstance(descriptor, ImageModelDescriptor)
    req = descriptor.size_requirements
    assert (req.minimum, req.multiple_of, req.square) == (32, 1, False)
    image = torch.rand(1, 3, 33, 50, generator=torch.Generator().manual_seed(2))
    with torch.inference_mode():
        output = descriptor(image)
    assert output.shape == (1, 3, 66, 100)
    # The descriptor clamps an image model's output.
    assert torch.equal(output, run(source, image).clamp(0, 1))


def test_precisions(state: dict[str, torch.Tensor], image: torch.Tensor):
    descriptor = MAIN_REGISTRY.load(state)
    assert not descriptor.supports_half
    assert not descriptor.supports_bfloat16
    # BF16 by autocast, with the weights in FP32, stays close.
    with torch.autocast("cpu", torch.bfloat16):
        output = run(descriptor.model, image)
    assert torch.allclose(output, run(descriptor.model, image), atol=2e-2)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(False),
    reason="needs an NVIDIA GPU with BF16",
)
def test_cuda_runs_in_mixed_precision(
    state: dict[str, torch.Tensor], image: torch.Tensor
):
    descriptor = MAIN_REGISTRY.load(state)
    assert isinstance(descriptor, ImageModelDescriptor)
    descriptor.to("cuda")
    seen: set[torch.dtype] = set()
    conv = descriptor.model.get_submodule("conv_after")
    conv.register_forward_hook(lambda _m, _i, output: seen.add(output.dtype))
    image = image.cuda()
    with torch.inference_mode():
        output = descriptor(image)
        exact = descriptor.model(image).clamp(0, 1)
    assert seen == {torch.bfloat16, torch.float32}
    assert output.dtype == torch.float32
    assert torch.allclose(output, exact, atol=2e-2)


needs_kernels = pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(False),
    reason="the kernels run on NVIDIA GPUs with BF16",
)
compute_tile_masses = vars(flashrelay_arch)["_compute_tile_masses_raw"]


def operands(*shape: int, device: str = "cpu") -> torch.Tensor:
    generator = torch.Generator().manual_seed(sum(shape))
    values = torch.randn(*shape, 32, generator=generator) * 0.5 + 0.1
    return values.to(device, torch.bfloat16)


def test_the_kernels_leave_the_cpu_to_pytorch():
    q, k = operands(10, 256), operands(10, 1024)
    assert cuda.tile_masses(q, k, 0.2) is None
    window = operands(3, 2, 64)
    assert cuda.w8_attention(window, window, window, 0.2) is None
    masses = compute_tile_masses(q, k, 0.2, center=True)
    assert torch.allclose(masses.sum(1), torch.ones(10))
    # The keys' mean, which the kernel does not subtract, changes nothing.
    assert torch.allclose(
        masses, compute_tile_masses(q, k, 0.2, center=False), atol=1e-6
    )


def declared_parameters() -> dict[str, list[str]]:
    """The parameters' types of each kernel in kernels.ptx, by its name there."""
    ptx = Path(cuda.__file__).with_name("kernels.ptx").read_text()
    kernels = re.findall(r"\.visible \.entry (\w+)\((.*?)\)\s*\{", ptx, re.DOTALL)
    return {name: re.findall(r"\.param \.(\w+)", text) for name, text in kernels}


@pytest.fixture
def launched(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The kernels a forward on the CPU launches in a stand-in, which holds each launch
    against the kernel's declaration and leaves its outputs as zeros."""
    declared = declared_parameters()
    names: list[str] = []

    def launch(kernel: str, blocks: int, _threads: int, *arguments: object, rows=1):
        base, template, _ = kernel.partition("<true>")
        (types,) = (
            types
            for name, types in declared.items()
            if f"{len(base)}{base}I" in name and ("Lb1E" in name) == bool(template)
        )
        # A pointer or an int64_t takes 64 bits
        kinds = {"int": "u32", "float": "f32"}
        assert [kinds.get(type(a).__name__, "u64") for a in arguments] == types, kernel
        assert blocks * rows > 0
        names.append(base)

    empty = torch.empty

    def zeros(*shape: Any, **options: Any) -> torch.Tensor:
        return empty(*shape, **options).zero_()

    monkeypatch.setattr(cuda, "launch", launch)
    monkeypatch.setattr(blocks, "launch", launch)
    monkeypatch.setattr(cuda, "usable", lambda *_: True)
    monkeypatch.setattr(blocks, "usable", lambda *_: True)
    monkeypatch.setattr(torch, "empty", zeros)
    monkeypatch.setattr(torch, "empty_like", torch.zeros_like)
    return names


def test_the_fused_forward_launches_what_the_kernels_declare(
    source: FlashRelayDetails | FlashRelayDenoise, launched: list[str]
):
    # 72 x 80 tokens: windows that need padding on both axes, tiles on one
    image = torch.rand(1, 3, 144, 160)
    with torch.inference_mode(), torch.autocast("cpu", torch.bfloat16):
        output = source(image)
    assert output.shape == (1, 3, 288, 320)
    count = Counter(launched)
    # Every block but the one with the smoothed queries
    fused = count["bifocal_pack_std_smem8_fwd_kernel"]
    routed = count["iet_pack_kv_rot_fwd_kernel"]
    assert (fused, routed) == (38, 9)
    for kernel in (
        "ln128_gain_fwd_kernel",
        "res_ln128_gain_fwd_kernel",
        "gelu_split_ln128_fwd_kernel",
        "dw3x3_mul_nhwc_fwd_kernel",
    ):
        assert count[kernel] == fused + routed, kernel
    assert count["w8_flash_fwd_kernel"] == 48
    assert count["iet_qk_to_masses_kernel"] == 3


@pytest.mark.parametrize("size", [(144, 150), (60, 160)])
def test_sizes_the_kernels_do_not_take_run_in_pytorch(
    size: tuple[int, int], launched: list[str]
):
    # 75 tokens across are not whole strips of 8; 30 down are fewer than a window's pads.
    model = noisy_model(FlashRelayDenoise)
    with torch.inference_mode(), torch.autocast("cpu", torch.bfloat16):
        model(torch.rand(1, 3, *size))
    assert not {"ln128_gain_fwd_kernel", "iet_pack_kv_rot_fwd_kernel"} & set(launched)


def test_kept_weights_follow_the_model(launched: list[str]):
    model = noisy_model(FlashRelayDenoise)
    block = model.get_submodule("g5_blocks.12")
    assert isinstance(block, flashrelay_arch.BifocalBlock)
    kept = blocks.weights_of(block)
    assert blocks.weights_of(block) is kept
    with torch.no_grad():
        block.qkvg.weight.mul_(2)
    assert blocks.weights_of(block) is not kept


def test_a_launch_passes_what_the_kernel_declares(monkeypatch: pytest.MonkeyPatch):
    symbols: list[bytes] = []
    launches: list[tuple[object, ...]] = []

    def lookup(function: object, _module: object, symbol: bytes) -> int:
        symbols.append(symbol)
        return 0

    def launch(_function: object, *arguments: object) -> int:
        *sizes, _stream, parameters, _extra = arguments
        assert isinstance(parameters, ctypes.Array)
        pointers = [ctypes.c_uint64.from_address(p).value for p in parameters[:-2]]
        programs = ctypes.c_int.from_address(parameters[-2]).value
        scale = ctypes.c_float.from_address(parameters[-1]).value
        launches.append((sizes, pointers, programs, round(scale, 3)))
        return 0

    driver = SimpleNamespace(
        cuModuleLoadData=lambda _module, ptx: int(b".target sm_80" not in ptx),
        cuModuleGetFunction=lookup,
        cuLaunchKernel=launch,
    )
    monkeypatch.setattr(cuda, "_driver", lambda: driver)
    monkeypatch.setattr(cuda, "_functions", {})
    monkeypatch.setattr(cuda, "usable", lambda *_: True)
    stream = SimpleNamespace(cuda_stream=7)
    monkeypatch.setattr(torch.cuda, "device", lambda _device: torch.no_grad())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)

    q, k = operands(10, 256), operands(10, 1024)
    masses = cuda.tile_masses(q, k, 0.2)
    assert masses is not None
    assert masses.shape == (10, 4)
    window = operands(3, 2, 64)
    out = cuda.w8_attention(window, window, window, 0.2)
    assert out is not None
    assert out.shape == window.shape
    # Loaded once, every kernel found by its name
    assert len(symbols) == len(set(symbols)) == len(declared_parameters())
    pointers = [q.data_ptr(), k.data_ptr(), masses.data_ptr()]
    assert launches[0] == ([10, 1, 1, 256, 1, 1, 0], pointers, 10, 0.2)
    sizes, addresses, programs, scale = launches[1]
    assert (sizes, programs, scale) == ([6, 1, 1, 128, 1, 1, 0], 6, 0.2)
    assert isinstance(addresses, list)
    assert addresses[:4] == [window.data_ptr()] * 3 + [out.data_ptr()]

    # A refused launch switches them all off, and PyTorch's path runs.
    monkeypatch.setattr(driver, "cuLaunchKernel", lambda *_: 1)
    switches = ("TILE_MASSES", "W8_ATTENTION", "FUSED_BLOCKS")
    for switch in switches:
        monkeypatch.setattr(cuda, switch, True)
    assert cuda.tile_masses(q, k, 0.2) is None
    assert cuda.w8_attention(window, window, window, 0.2) is None
    assert not any(getattr(cuda, switch) for switch in switches)


def gpus(monkeypatch: pytest.MonkeyPatch, *majors: int, hip: str | None = None) -> None:
    """Stand-in GPUs of these compute capabilities; the first is the current one."""

    def capability(device: torch.device | None = None) -> tuple[int, int]:
        return majors[0 if device is None else device.index or 0], 0

    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)


def test_bf16_is_asked_of_the_pictures_own_gpu(monkeypatch: pytest.MonkeyPatch):
    gpus(monkeypatch, 12, 7)
    assert cuda.has_bf16(torch.device("cuda:0"))
    assert not cuda.has_bf16(torch.device("cuda:1"))
    gpus(monkeypatch, 7, 12)
    assert not cuda.has_bf16(torch.device("cuda:0"))
    assert cuda.has_bf16(torch.device("cuda:1"))
    assert not cuda.has_bf16(torch.device("cpu"))


def test_amd_gpus_stay_in_fp32_without_the_kernels(monkeypatch: pytest.MonkeyPatch):
    # PyTorch's own check says yes to BF16 on every AMD GPU.
    gpus(monkeypatch, 11, hip="7.0")
    assert not cuda.has_bf16(torch.device("cuda:0"))


@pytest.mark.parametrize("bf16", [False, True])
def test_a_forward_is_in_mixed_precision_where_the_gpu_has_it(
    bf16: bool, monkeypatch: pytest.MonkeyPatch
):
    asked: list[tuple[object, ...]] = []

    def autocast(*arguments: object, enabled: bool) -> Any:
        asked.append((*arguments, enabled))
        return torch.no_grad()

    monkeypatch.setattr(FlashRelayFamilies, "has_bf16", lambda _device: bf16)
    monkeypatch.setattr(torch, "autocast", autocast)
    vars(FlashRelayFamilies)["_forward"](lambda x: x, torch.zeros(1, 3, 8, 8))
    assert asked == [("cuda", torch.bfloat16, bf16)]


@pytest.mark.parametrize(
    "size,checked",
    [
        # height, width: as the pictures and tiles that ran on a GPU
        ((576, 576), True),
        ((1080, 1920), True),
        ((376, 496), True),
        ((392, 512), True),
        # Rounded up to a multiple of 4, a multiple of 16
        ((481, 1021), True),
        ((750, 1000), False),
        ((768, 1366), False),
        ((480, 853), False),
        ((720, 1276), False),
        ((65, 80), True),
        ((64, 80), False),
        ((80, 64), False),
    ],
)
def test_only_sizes_checked_on_a_gpu_take_the_kernels(
    size: tuple[int, int], checked: bool, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(cuda, "has_bf16", lambda _device: True)
    # An operand on a GPU, but for its memory
    operand: Any = SimpleNamespace(
        is_cuda=True, dtype=torch.bfloat16, is_contiguous=lambda: True, device=None
    )
    monkeypatch.setattr(cuda, "plain_inference", lambda *_: True)
    image = torch.empty(1, 3, *size, device="meta")
    seen: list[bool] = []

    def model(_image: torch.Tensor) -> None:
        seen.append(cuda.usable(operand))

    vars(FlashRelayFamilies)["_forward"](model, image)
    assert seen == [checked]
    # Not outside of a descriptor's forward
    assert not cuda.usable(operand)


@pytest.mark.parametrize("missing", ["cuModuleLoadData", "cuLaunchKernel", None])
def test_a_driver_without_a_function_or_library_falls_back(
    missing: str | None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    names = {"cuModuleLoadData", "cuModuleGetFunction", "cuLaunchKernel"} - {missing}

    def library(name: str) -> SimpleNamespace:
        if missing is None:
            raise OSError(f"{name}: cannot open shared object file")
        return SimpleNamespace(**{function: SimpleNamespace() for function in names})

    for loader in ("WinDLL", "CDLL"):
        monkeypatch.setattr(ctypes, loader, library, raising=False)
    driver = vars(cuda)["_driver"]
    driver.cache_clear()
    monkeypatch.setattr(cuda, "usable", lambda *_: True)
    monkeypatch.setattr(blocks, "usable", lambda *_: True)
    monkeypatch.setattr(torch.cuda, "device", lambda _device: torch.no_grad())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(cuda, "_functions", {})
    for switch in ("TILE_MASSES", "W8_ATTENTION", "FUSED_BLOCKS"):
        monkeypatch.setattr(cuda, switch, True)

    model = noisy_model(FlashRelayDenoise)
    image = torch.rand(1, 3, 80, 96, generator=torch.Generator().manual_seed(5))
    with torch.inference_mode(), torch.autocast("cpu", torch.bfloat16):
        output = model(image)
        # Every later forward is PyTorch's from its start.
        assert torch.equal(model(image), output)
    driver.cache_clear()
    (record,) = caplog.records
    assert (missing or "cannot open shared object file") in record.getMessage()
    assert not cuda.FUSED_BLOCKS


def test_a_failure_inside_a_fused_block_is_logged_once_with_its_reason(
    launched: list[str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    checked = blocks.launch

    def launch(kernel: str, *arguments: Any, **options: Any) -> None:
        if kernel == "w8_flash_fwd_kernel":
            raise cuda.KernelError("launch: CUDA error 700")
        checked(kernel, *arguments, **options)

    monkeypatch.setattr(cuda, "launch", launch)
    for switch in ("TILE_MASSES", "W8_ATTENTION", "FUSED_BLOCKS"):
        monkeypatch.setattr(cuda, switch, True)
    model = noisy_model(FlashRelayDenoise)
    with torch.inference_mode(), torch.autocast("cpu", torch.bfloat16):
        model(torch.rand(1, 3, 80, 96))
    (record,) = caplog.records
    assert "CUDA error 700" in record.getMessage()
    assert launched == ["ln128_gain_fwd_kernel", "bifocal_pack_std_smem8_fwd_kernel"]


def test_the_ptx_is_what_its_record_says():
    folder = Path(cuda.__file__).parent
    record = folder.joinpath("kernels.ptx.txt").read_text()
    ptx = folder.joinpath("kernels.ptx").read_text()
    tools = re.search(r"release (\S+), (V[\d.]+)", ptx)
    assert tools is not None
    assert tools[0] in record
    assert re.findall(r"(?m)^\.(?:version|target) (.*)$", ptx) == ["8.0", "sm_80"]


@needs_kernels
def test_the_kernels_match_pytorch(monkeypatch: pytest.MonkeyPatch):
    q, k = operands(200, 256, device="cuda"), operands(200, 1024, device="cuda")
    window = operands(300, 2, 64, device="cuda")
    with torch.inference_mode(), cuda.kernels_for(torch.empty(1, 3, 576, 576)):
        masses = cuda.tile_masses(q, k, 0.2)
        out = cuda.w8_attention(window, window.flip(0), window, 0.2)
        assert masses is not None
        assert out is not None
        monkeypatch.setattr(cuda, "TILE_MASSES", False)
        exact = compute_tile_masses(q, k, 0.2, center=True)
        attention = torch.nn.functional.scaled_dot_product_attention(
            window.float(), window.flip(0).float(), window.float(), scale=0.2
        )
    assert torch.allclose(masses, exact, atol=2e-3)
    assert torch.allclose(out.float(), attention, atol=2e-2)


@needs_kernels
def test_the_fused_blocks_match_pytorch(
    source: FlashRelayDetails | FlashRelayDenoise, monkeypatch: pytest.MonkeyPatch
):
    model = copy.deepcopy(source).cuda()
    image = torch.rand(1, 3, 200, 336, generator=torch.Generator().manual_seed(4))
    outputs: list[torch.Tensor] = []
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", True)
    with (
        torch.inference_mode(),
        torch.autocast("cuda", torch.bfloat16),
        cuda.kernels_for(image),
    ):
        for fused in (True, False):
            monkeypatch.setattr(cuda, "FUSED_BLOCKS", fused)
            outputs.append(model(image.cuda()))
            assert fused == cuda.FUSED_BLOCKS
    assert torch.allclose(outputs[0], outputs[1], atol=3e-2)
