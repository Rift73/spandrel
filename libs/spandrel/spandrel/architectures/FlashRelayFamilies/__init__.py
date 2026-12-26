from __future__ import annotations

from typing import TypeVar

import torch
from typing_extensions import override

from spandrel.util import KeyCondition

from ...__helpers.model_descriptor import (
    Architecture,
    ImageModelDescriptor,
    SizeRequirements,
    StateDict,
)
from .__arch.cuda import has_bf16, kernels_for
from .__arch.flashrelay_arch import (
    FlashRelayDenoise,
    FlashRelayDetails,
    normalize_state_dict,
)

# The two FlashRelay model families that followed its versions 1 to 3, which are the
# architecture FlashRelay: a file's `_flashrelay_schema` marker is [312, 0, 0] for
# Details and [12, 0, 0] for Denoise.

_SCHEMA_KEY = "_flashrelay_schema"

# Keys every FlashRelay has, of versions 1 to 3 as well.
_SHARED = (
    "stem_full.weight",
    "stem_pack.weight",
    "atd_g4.gate",
    "g5_blocks.12.proj.weight",
)

M = TypeVar("M", FlashRelayDetails, FlashRelayDenoise)

# Whether the models run in mixed precision on the GPUs that have it.
MIXED_PRECISION = True


def _has_keys(*own: str) -> KeyCondition:
    keys = (*_SHARED, *own)
    return KeyCondition.has_any(
        KeyCondition.has_all(*keys),
        KeyCondition.has_all(*("_orig_mod." + key for key in keys)),
    )


def _forward(
    model: FlashRelayDetails | FlashRelayDenoise, image: torch.Tensor
) -> torch.Tensor:
    # Mixed precision, as the families train: convolutions, projections and attention in
    # BF16; the norms, the routing's masses, the weights' bounds, Details' color
    # transport and the sum with the upsampled image in FP32, by the model's own code.
    # NVIDIA GPUs without BF16 arithmetic, AMD GPUs, where it never ran, and the CPU stay
    # in FP32.
    bf16 = MIXED_PRECISION and has_bf16(image.device)
    with torch.autocast("cuda", torch.bfloat16, enabled=bf16), kernels_for(image):
        return model(image)


def _load(
    arch: Architecture[M], family: type[M], state_dict: StateDict
) -> ImageModelDescriptor[M]:
    # The architecture takes FP32 weights and an int32 marker only: a file may hold
    # FP16 or BF16 weights, and averaging two files' tensors makes the marker a float.
    state_dict = {
        key: value.float() if value.is_floating_point() else value
        for key, value in normalize_state_dict(state_dict).items()
    }
    if _SCHEMA_KEY in state_dict:
        state_dict[_SCHEMA_KEY] = state_dict[_SCHEMA_KEY].round().to(torch.int32)

    # Refuses a missing or another marker, and a folded file (prepared for export), by
    # saying so.
    # The model stays as trained: a folded one computes the same but can neither load
    # its own state dict again nor be converted by FlashRelay's converter.
    model = family.from_state_dict(state_dict)
    model.eval()
    model.requires_grad_(False)

    return ImageModelDescriptor(
        model,
        model.state_dict(),
        architecture=arch,
        purpose="SR",
        tags=[],
        # Versions 1 to 3 give non-finite output in FP16 with trained weights; not
        # tested for these families.
        supports_half=False,
        # Details' color transport computes in FP32 and does not run with its weights
        # cast to BF16. Under autocast both run, on a CPU with BF16 instructions a
        # quarter slower than in FP32.
        supports_bfloat16=False,
        scale=2,
        input_channels=3,
        output_channels=3,
        # The smallest input of FlashRelay's converter. The model pads to a multiple of
        # 4 itself, and not the image it upsamples and takes its colors from.
        size_requirements=SizeRequirements(minimum=32),
        call_fn=_forward,
    )


class FlashRelayDetailsArch(Architecture[FlashRelayDetails]):
    def __init__(self) -> None:
        super().__init__(
            id="FlashRelayDetails",
            name="FlashRelay Details",
            detect=KeyCondition.has_any(
                _has_keys("ink.balance.coeff"),
                # Folded: recognized to be refused with the reason
                _has_keys("ink.weight", "luma_w"),
            ),
        )

    @override
    def load(self, state_dict: StateDict) -> ImageModelDescriptor[FlashRelayDetails]:
        return _load(self, FlashRelayDetails, state_dict)


class FlashRelayDenoiseArch(Architecture[FlashRelayDenoise]):
    def __init__(self) -> None:
        super().__init__(
            id="FlashRelayDenoise",
            name="FlashRelay Denoise",
            detect=_has_keys("refine.1.proj.weight", "finish.commands.weight"),
        )

    @override
    def load(self, state_dict: StateDict) -> ImageModelDescriptor[FlashRelayDenoise]:
        return _load(self, FlashRelayDenoise, state_dict)


__all__ = [
    "FlashRelayDenoise",
    "FlashRelayDenoiseArch",
    "FlashRelayDetails",
    "FlashRelayDetailsArch",
]
