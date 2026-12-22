from __future__ import annotations

import numpy as np
import torch

from mri_prostate_seg.experiments.slice_vulnerability.runner import (
    SliceMirrored,
    unflip_slices,
)
from mri_prostate_seg.experiments.slice_vulnerability.runtime import (
    pad_to_divisible,
    unpad,
)


def test_unflip_slices_mirrors_only_the_slice_axis_and_undoes_itself():
    labels = np.arange(2 * 3 * 4).reshape(2, 3, 4)
    flipped = unflip_slices(labels)
    assert np.array_equal(flipped, labels[::-1])
    assert flipped.flags.c_contiguous
    assert np.array_equal(unflip_slices(flipped), labels)


def test_flipping_before_padding_moves_the_zero_slices_to_the_apex_end():
    # Slices 1..5 with the base at the high index; a stride of 4 adds 3 zero slices.
    volume = torch.arange(1, 6, dtype=torch.float32).reshape(1, 1, 5, 1, 1)
    published, _ = pad_to_divisible(volume, [4, 1, 1])
    assert published[0, 0, 4, 0, 0] == 5 and published[0, 0, 5:].eq(0).all()

    flipped, shape = pad_to_divisible(torch.flip(volume, dims=(-3,)), [4, 1, 1])
    # The zeros now follow the apex slice (original index 0, value 1).
    assert flipped[0, 0, 4, 0, 0] == 1 and flipped[0, 0, 5:].eq(0).all()
    restored = unflip_slices(unpad(flipped, shape).numpy())
    assert np.array_equal(restored, volume.numpy())


def _pad_apex_prediction(
    network: torch.nn.Module, volume: torch.Tensor
) -> torch.Tensor:
    # The runner's pad-apex sequence: mirror, pad the high end, mirrored model, crop, unmirror.
    padded, shape = pad_to_divisible(torch.flip(volume, dims=(-3,)), [4, 1, 1])
    out = unpad(SliceMirrored(network)(padded), shape)
    return torch.flip(out, dims=(-3,))


def test_pad_apex_equals_zero_padding_below_the_apex_in_the_original_orientation():
    torch.manual_seed(0)
    network = torch.nn.Conv3d(1, 2, kernel_size=3, padding=1)
    volume = torch.randn(1, 1, 5, 4, 4)
    below_apex = torch.nn.functional.pad(volume, (0, 0, 0, 0, 3, 0))
    expected = network(below_apex)[:, :, 3:]
    assert torch.allclose(_pad_apex_prediction(network, volume), expected, atol=1e-6)


def test_pad_apex_leaves_an_unpadded_volume_unchanged():
    torch.manual_seed(0)
    network = torch.nn.Conv3d(1, 2, kernel_size=3, padding=1)
    volume = torch.randn(1, 1, 8, 4, 4)
    assert torch.equal(_pad_apex_prediction(network, volume), network(volume))
