from __future__ import annotations

import copy

import pytest
import torch

from spandrel import MAIN_REGISTRY, ImageModelDescriptor
from spandrel.architectures.FlashRelay import FlashRelay, FlashRelayArch
from spandrel.architectures.FlashRelay.__arch.flashrelay_arch import flashrelay

from .util import skip_if_unchanged

skip_if_unchanged(__file__)

# The state dicts come from one seeded model per architecture version, in the
# two states the model's own workflow writes: as trained (unfolded) and fully
# folded for export.

VERSIONS = [1, 2]


def noisy_model(arch_version: int, seed: int = 0) -> FlashRelay:
    torch.manual_seed(seed)
    model = flashrelay(arch_version=arch_version).eval()
    # A new model zero-initialises its group and tail convolutions, so its output
    # is the bicubic skip alone. Small seeded noise on every weight makes every
    # path count, and keeps the LayerNorm weights near their unfolded 1/4.
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.02)
    return model


@pytest.fixture(scope="module", params=VERSIONS, ids=lambda v: f"v{v}")
def source(request: pytest.FixtureRequest) -> FlashRelay:
    return noisy_model(request.param)


@pytest.fixture(scope="module")
def states(source: FlashRelay) -> dict[str, dict[str, torch.Tensor]]:
    folded = copy.deepcopy(source).prepare_for_export()
    return {"unfolded": source.state_dict(), "folded": folded.state_dict()}


# Whether each state is folded.
FOLDS = {"unfolded": False, "folded": True}


@pytest.fixture(scope="module")
def image() -> torch.Tensor:
    generator = torch.Generator().manual_seed(1)
    return torch.rand(1, 3, 48, 64, generator=generator)


def converter_model(
    state: dict[str, torch.Tensor], name: str, arch_version: int
) -> FlashRelay:
    """The FlashRelay converter's loading sequence, with the file's state known."""
    model = flashrelay(scale=2, arch_version=arch_version).eval().requires_grad_(False)
    if FOLDS[name]:
        model.fold_for_export()
        model.fold_weight_norms()
    model.load_state_dict(state, strict=True)
    return model.prepare_for_export()


def run(model: torch.nn.Module, image: torch.Tensor) -> torch.Tensor:
    with torch.inference_mode():
        return model(image)


@pytest.fixture(scope="module")
def expected(source: FlashRelay, image: torch.Tensor) -> torch.Tensor:
    return run(copy.deepcopy(source).prepare_for_export(), image)


def test_state_shapes(states: dict[str, dict[str, torch.Tensor]]):
    wn = {name: sum(k.endswith(".wn_gain") for k in s) for name, s in states.items()}
    assert wn == {"unfolded": 48, "folded": 0}


@pytest.mark.parametrize("name", list(FOLDS))
def test_load_matches_converter(
    name: str,
    source: FlashRelay,
    states: dict[str, dict[str, torch.Tensor]],
    image: torch.Tensor,
    expected: torch.Tensor,
):
    descriptor = MAIN_REGISTRY.load(states[name])
    assert isinstance(descriptor, ImageModelDescriptor)
    assert isinstance(descriptor.architecture, FlashRelayArch)
    assert descriptor.architecture.id == "FlashRelay"
    assert descriptor.scale == 2
    assert descriptor.input_channels == 3
    assert descriptor.output_channels == 3
    assert descriptor.purpose == "SR"

    output = run(descriptor.model, image)
    assert output.shape == (1, 3, 96, 128)
    converted = converter_model(states[name], name, source.arch_version)
    assert torch.equal(output, run(converted, image))
    assert torch.equal(output, expected)


def test_plain_load_of_folded_file_is_wrong(
    source: FlashRelay,
    states: dict[str, dict[str, torch.Tensor]],
    image: torch.Tensor,
    expected: torch.Tensor,
):
    # The reason for the loading order: a folded file has no `wn_gain` keys, and
    # loaded into an unfolded model it gets the x4 slow gains a second time.
    with pytest.raises(RuntimeError, match="wn_gain"):
        flashrelay(arch_version=source.arch_version).load_state_dict(
            states["folded"], strict=True
        )

    model = flashrelay(arch_version=source.arch_version).eval()
    model.fold_weight_norms()
    model.load_state_dict(states["folded"], strict=True)
    assert not torch.allclose(
        run(model.prepare_for_export(), image), expected, atol=1e-3
    )


def test_orig_mod_prefix(
    states: dict[str, dict[str, torch.Tensor]],
    image: torch.Tensor,
    expected: torch.Tensor,
):
    prefixed = {"_orig_mod." + k: v for k, v in states["folded"].items()}
    descriptor = MAIN_REGISTRY.load(prefixed)
    assert descriptor.architecture.id == "FlashRelay"
    assert torch.equal(run(descriptor.model, image), expected)


@pytest.mark.parametrize(
    "key",
    ["atd_g2.gate", "groups.3.blocks.6.proj.weight", "g5_blocks.13.proj.weight"],
)
def test_rejects_unreleased_layout(
    key: str, states: dict[str, dict[str, torch.Tensor]]
):
    state = {**states["unfolded"], key: torch.zeros(1)}
    assert FlashRelayArch().detect(state)
    with pytest.raises(ValueError, match="not the released FlashRelay"):
        MAIN_REGISTRY.load(state)


def test_size_requirements_and_eval(states: dict[str, dict[str, torch.Tensor]]):
    descriptor = MAIN_REGISTRY.load(states["unfolded"])
    req = descriptor.size_requirements
    assert (req.minimum, req.multiple_of, req.square) == (32, 4, False)
    assert req.check(32, 32)
    assert not req.check(28, 32)
    assert not req.check(34, 32)

    assert not descriptor.model.training
    assert not any(m.training for m in descriptor.model.modules())
    assert not any(p.requires_grad for p in descriptor.model.parameters())

    output = run(descriptor.model, torch.rand(1, 3, 32, 36))
    assert output.shape == (1, 3, 64, 72)


def test_folded_file_with_small_norm_weights(image: torch.Tensor):
    # A trained file's LayerNorm weights can sit well below their initial value:
    # folded, their median may stay under any magnitude threshold (0.51 in one
    # trained checkpoint). The keys alone tell a folded v1 file apart.
    model = noisy_model(1, seed=2)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith((".norm1.weight", ".norm2.weight")):
                p.mul_(0.5)
    folded = copy.deepcopy(model).prepare_for_export()
    state = folded.state_dict()
    medians = [
        v.abs().median().item()
        for k, v in state.items()
        if k.endswith((".norm1.weight", ".norm2.weight"))
    ]
    assert 0.45 < torch.tensor(medians).median().item() < 0.55

    descriptor = MAIN_REGISTRY.load(state)
    assert descriptor.architecture.id == "FlashRelay"
    assert torch.equal(run(descriptor.model, image), run(folded, image))


def marker(state: dict[str, torch.Tensor]) -> list[int]:
    return state["_flashrelay_schema"].tolist()


def test_marker_only_in_v2(
    source: FlashRelay, states: dict[str, dict[str, torch.Tensor]]
):
    if source.arch_version == 1:
        assert not any("_flashrelay_schema" in s for s in states.values())
    else:
        assert marker(states["unfolded"]) == [2, 0, 0]
        assert marker(states["folded"]) == [2, 1, 1]


def test_descriptor_round_trip(
    source: FlashRelay,
    states: dict[str, dict[str, torch.Tensor]],
    image: torch.Tensor,
    expected: torch.Tensor,
):
    # The descriptor's own state dict (a prepared model's) loads again to the
    # same output.
    state = MAIN_REGISTRY.load(states["unfolded"]).model.state_dict()
    if source.arch_version == 2:
        assert marker(state) == [2, 1, 1]
    again = MAIN_REGISTRY.load(state)
    assert torch.equal(run(again.model, image), expected)


@pytest.fixture(scope="module")
def v2_source() -> FlashRelay:
    return noisy_model(2)


def test_v2_partly_folded(v2_source: FlashRelay, image: torch.Tensor):
    # Slow gains folded, weight norms not: the marker says so.
    partial = copy.deepcopy(v2_source).fold_for_export()
    state = partial.state_dict()
    assert marker(state) == [2, 1, 0]
    assert any(k.endswith(".wn_gain") for k in state)

    descriptor = MAIN_REGISTRY.load(state)
    expected = run(copy.deepcopy(v2_source).prepare_for_export(), image)
    assert torch.equal(run(descriptor.model, image), expected)


@pytest.mark.parametrize("amount", [0.0, 0.3, 0.5])
def test_v2_interpolated_marker(
    v2_source: FlashRelay, image: torch.Tensor, amount: float
):
    # Model interpolation averages every tensor, the marker too: two equal
    # files give a float marker with rounding error.
    state = copy.deepcopy(v2_source).prepare_for_export().state_dict()
    mixed = {
        k: (1 - amount) * v + amount * v if v.is_floating_point() else v
        for k, v in state.items()
    }
    mixed["_flashrelay_schema"] = (1 - amount) * state[
        "_flashrelay_schema"
    ] + amount * state["_flashrelay_schema"]
    assert mixed["_flashrelay_schema"].dtype == torch.float32
    mixed["_flashrelay_schema"][0] -= 1e-6

    descriptor = MAIN_REGISTRY.load(mixed)
    expected = run(copy.deepcopy(v2_source).prepare_for_export(), image)
    assert marker(descriptor.model.state_dict()) == [2, 1, 1]
    assert torch.allclose(run(descriptor.model, image), expected, atol=1e-5)


@pytest.mark.parametrize(
    "schema, match",
    [
        ([2, 1, 1], "Inconsistent"),
        ([3, 0, 0], "Unsupported"),
    ],
)
def test_v2_inconsistent_marker(v2_source: FlashRelay, schema: list[int], match: str):
    # The unfolded v2 state holds `.wn_gain` keys: a marker with the weight
    # norms folded, or an unknown version, contradicts it.
    state = {
        **v2_source.state_dict(),
        "_flashrelay_schema": torch.tensor(schema, dtype=torch.int32),
    }
    with pytest.raises(ValueError, match=match):
        MAIN_REGISTRY.load(state)
