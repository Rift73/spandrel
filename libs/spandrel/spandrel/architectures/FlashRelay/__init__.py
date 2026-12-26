from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn
from typing_extensions import override

from spandrel.util import KeyCondition

from ...__helpers.model_descriptor import (
    Architecture,
    ImageModelDescriptor,
    SizeRequirements,
    StateDict,
)
from .__arch.flashrelay_arch import (
    FlashRelay,
    detect_checkpoint_schema,
    normalize_state_dict,
)

# Keys of the released layout (x2, 5 trunk groups of 7/6/7/6/7 blocks, 13 G5 blocks).
_REQUIRED = (
    "stem_full.weight",
    "stem_pack.weight",
    "atd_g4.gate",
    "g5_blocks.12.proj.weight",
)

# Keys of earlier research layouts that share the required keys but not the
# released block counts.
_REJECTED = (
    "atd_g2.gate",
    "groups.3.blocks.6.proj.weight",
    "g5_blocks.13.proj.weight",
)


_SCHEMA_KEY = "_flashrelay_schema"

# Keys only version 3 has (its split luma/chroma detail head and per-origin tail
# bias). Every version 3 file carries the marker.
_V3_KEYS = ("tail_origin_bias", "phase_head.out_y.weight")


class _LoadedFlashRelay(FlashRelay):
    """A FlashRelay model that loads a state dict as it is.

    FlashRelay's own `load_state_dict` sets the model up again from its reading
    of the file, and judges the folds of a v1 file (no marker) by its LayerNorm
    magnitudes: a trained v1 file, folded, can read as unfolded and get the x4
    slow gains a second time. The loader sets the model up from the file's keys
    before loading, and the descriptor loads the prepared (folded) model's own
    state dict into it again.
    """

    @override
    def load_state_dict(
        self, state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False
    ) -> Any:
        return nn.Module.load_state_dict(self, state_dict, strict=strict, assign=assign)


class FlashRelayArch(Architecture[FlashRelay]):
    def __init__(self) -> None:
        super().__init__(
            id="FlashRelay",
            name="FlashRelay",
            detect=KeyCondition.has_any(
                KeyCondition.has_all(*_REQUIRED),
                KeyCondition.has_all(*("_orig_mod." + key for key in _REQUIRED)),
            ),
        )

    @override
    def load(self, state_dict: StateDict) -> ImageModelDescriptor[FlashRelay]:
        """Load a v2 or v3 file (its `_flashrelay_schema` marker holds the version
        and which of the two folds, slow gains and weight norms, are applied) or a v1
        file (no marker: a training checkpoint holds `.wn_gain` keys and nothing is
        folded; a prepared one has no `.wn_gain` key and both folds are applied).
        A v1 file with only one fold applied is not supported: no exact sign in its
        keys or values tells it apart.
        """
        state_dict = normalize_state_dict(state_dict)
        rejected = [key for key in _REJECTED if key in state_dict]
        if rejected:
            raise ValueError(
                "The weights are not the released FlashRelay architecture"
                f" (they hold {', '.join(rejected)})."
            )

        if _SCHEMA_KEY in state_dict:
            # Model interpolation averages every tensor, the marker included
            # (1.9999999 for two v2 files): round it back to its integers.
            marker = state_dict[_SCHEMA_KEY]
            if torch.is_tensor(marker) and marker.is_floating_point():
                state_dict = {**state_dict, _SCHEMA_KEY: marker.round().to(torch.int32)}
            version, slow_gains_folded, weight_norms_folded = detect_checkpoint_schema(
                state_dict
            )
        else:
            v3_keys = [key for key in _V3_KEYS if key in state_dict]
            if v3_keys:
                raise ValueError(
                    "The weights hold FlashRelay version 3 keys"
                    f" ({', '.join(v3_keys)}) but no {_SCHEMA_KEY} marker."
                )
            version = 1
            slow_gains_folded = weight_norms_folded = not any(
                key.endswith(".wn_gain") for key in state_dict
            )

        model = _LoadedFlashRelay(scale=2, use_check=False, arch_version=version)
        # Eval before any device move: a model in training mode moved to CUDA
        # may load the optional training kernels.
        model.eval()
        # A folded file loaded into an unfolded model would get the x4 slow
        # gains a second time: set the fresh model up the way the file is folded.
        model._reconfigure_for_schema(
            version,
            slow_gains_folded=slow_gains_folded,
            wn_folded=weight_norms_folded,
        )
        model.load_state_dict(state_dict, strict=True)
        model.prepare_for_export()
        model.requires_grad_(False)

        # The descriptor loads the state dict it gets into the model: give it the
        # prepared model's own.
        return ImageModelDescriptor(
            model,
            model.state_dict(),
            architecture=self,
            purpose="SR",
            tags=[],
            # With trained v1 weights, FP16 gives non-finite output on an RTX 5090;
            # BF16 stays within 0.5 % relative L2 of FP32 there (256 and 576 px)
            # and on the CPU (256 px). No trained v2 or v3 file was available to
            # test, so FP16 stays off for every version.
            supports_half=False,
            supports_bfloat16=True,
            scale=2,
            input_channels=3,
            output_channels=3,
            # Each side at least 32 and a multiple of 4: the model's 16x16 token
            # grid minimum, and the input the TensorRT engine takes unpadded.
            size_requirements=SizeRequirements(minimum=32, multiple_of=4),
        )


__all__ = ["FlashRelayArch", "FlashRelay"]
