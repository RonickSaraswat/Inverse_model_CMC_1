"""Tests for the channel/reference certificate.

Written before the implementation. The certificate exists to make one class of
bug impossible: selecting empirical channels by integer index while the model
lives on a different sensor geometry, which is what produced the entire
surrogate whitening family. Every test here is a property that failure mode
would have violated.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from cmc_inverse.eeg.channel_certificate import (
    CertificateMismatch,
    ChannelSpace,
    build_channel_space,
    farthest_point_indices,
    reference_operator,
    verify_channel_space,
    write_certificate,
)


def _positions(n: int = 8, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(n, 3))
    return p / np.linalg.norm(p, axis=1, keepdims=True)


def _space(n_pool: int = 8, n_sel: int = 4) -> ChannelSpace:
    pos = _positions(n_pool)
    names = tuple(f"E{i + 1}" for i in range(n_pool))
    idx = farthest_point_indices(pos, n_sel)
    return ChannelSpace(
        montage_name="TEST-montage",
        pool_names=names,
        pool_positions=pos,
        selected_indices=tuple(idx),
        coord_frame="head",
        reference_mode="pool_average_then_subset",
        excluded=(("Cz", "reference channel, dropped by the HBN pipeline"),),
        source_files=("a.bdf", "b.bdf"),
        sfreq=100.0,
    )


# --------------------------------------------------------------------------- #
# deterministic selection
# --------------------------------------------------------------------------- #


def test_farthest_point_selection_is_deterministic() -> None:
    pos = _positions(40)
    a = farthest_point_indices(pos, 12)
    b = farthest_point_indices(pos, 12)
    assert a == b


def test_farthest_point_selection_is_independent_of_input_order() -> None:
    """Permuting the pool must select the same *electrodes*, not the same slots."""

    pos = _positions(40)
    order = np.random.default_rng(3).permutation(40)
    a = set(map(tuple, np.round(pos[farthest_point_indices(pos, 10)], 12)))
    permuted = pos[order]
    b = set(map(tuple, np.round(permuted[farthest_point_indices(permuted, 10)], 12)))
    assert a == b


def test_farthest_point_selection_spreads_out() -> None:
    """The selection must beat a contiguous slice on minimum pairwise separation."""

    pos = _positions(60)
    chosen = pos[farthest_point_indices(pos, 8)]
    naive = pos[:8]

    def min_sep(p: np.ndarray) -> float:
        d = np.linalg.norm(p[:, None] - p[None], axis=-1)
        iu = np.triu_indices(len(p), 1)
        return float(d[iu].min())

    assert min_sep(chosen) > min_sep(naive)


def test_farthest_point_rejects_impossible_request() -> None:
    with pytest.raises(ValueError, match="cannot select"):
        farthest_point_indices(_positions(4), 9)


# --------------------------------------------------------------------------- #
# the reference operator
# --------------------------------------------------------------------------- #


def test_reference_operator_annihilates_a_constant_field() -> None:
    """The defining property of a common average reference."""

    op = reference_operator(n_pool=12, selected_indices=(0, 3, 7, 11))
    assert np.allclose(op @ np.ones(12), 0.0, atol=1e-12)


def test_reference_operator_equals_reference_then_subset() -> None:
    """Option B, stated as an identity: R x == (x - mean(x))[selected]."""

    rng = np.random.default_rng(1)
    sel = (2, 5, 9, 0)
    op = reference_operator(n_pool=16, selected_indices=sel)
    x = rng.normal(size=(16, 40))
    assert np.allclose(op @ x, (x - x.mean(axis=0, keepdims=True))[list(sel)])


def test_reference_operator_is_not_subset_then_reference() -> None:
    """Option A and option B are genuinely different operators.

    If this ever passes, the two conventions have been conflated and the
    reference-matching guarantee is vacuous.
    """

    rng = np.random.default_rng(2)
    sel = (2, 5, 9, 0)
    op = reference_operator(n_pool=16, selected_indices=sel)
    x = rng.normal(size=(16, 40))
    subset_first = x[list(sel)]
    subset_first = subset_first - subset_first.mean(axis=0, keepdims=True)
    assert not np.allclose(op @ x, subset_first)


def test_reference_operator_preserves_selection_order() -> None:
    op = reference_operator(n_pool=10, selected_indices=(7, 1, 4))
    x = np.arange(10, dtype=float)[:, None]
    got = op @ x
    expected = (x - x.mean(axis=0, keepdims=True))[[7, 1, 4]]
    assert np.allclose(got, expected)


def test_reference_operator_rejects_duplicate_selection() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        reference_operator(n_pool=10, selected_indices=(1, 1, 4))


def test_reference_operator_rejects_out_of_range_selection() -> None:
    with pytest.raises(ValueError, match="out of range"):
        reference_operator(n_pool=10, selected_indices=(1, 10))


# --------------------------------------------------------------------------- #
# the certificate as a gate
# --------------------------------------------------------------------------- #


def test_certificate_roundtrips(tmp_path) -> None:
    space = _space()
    path = write_certificate(space, tmp_path / "channel_certificate.json")
    verify_channel_space(space, path)  # must not raise


def test_certificate_is_machine_readable_and_complete(tmp_path) -> None:
    space = _space()
    payload = json.loads(write_certificate(space, tmp_path / "c.json").read_text())
    for key in (
        "montage_name",
        "coord_frame",
        "pool_names",
        "selected_names",
        "selected_pool_indices",
        "selected_positions",
        "excluded",
        "reference_mode",
        "reference_operator_sha256",
        "ordering_sha256",
        "source_files",
        "sfreq",
        "n_pool",
        "n_selected",
    ):
        assert key in payload, f"certificate is missing {key!r}"
    assert payload["n_selected"] == len(payload["selected_names"])
    assert len(payload["selected_positions"]) == payload["n_selected"]


def test_certificate_rejects_reordered_selection(tmp_path) -> None:
    """Same electrodes, different order, must fail closed."""

    space = _space()
    path = write_certificate(space, tmp_path / "c.json")
    reordered = ChannelSpace(
        **{**space.as_kwargs(), "selected_indices": tuple(reversed(space.selected_indices))}
    )
    # Both hashes are order-sensitive, so either may be the one that fires first;
    # the property under test is that the mismatch is detected, and that the
    # ordering hash specifically is not blind to a permutation.
    with pytest.raises(CertificateMismatch):
        verify_channel_space(reordered, path)
    assert reordered.ordering_sha256() != space.ordering_sha256()
    assert reordered.reference_operator_sha256() != space.reference_operator_sha256()


def test_certificate_rejects_different_montage(tmp_path) -> None:
    space = _space()
    path = write_certificate(space, tmp_path / "c.json")
    other = ChannelSpace(**{**space.as_kwargs(), "montage_name": "standard_1005"})
    with pytest.raises(CertificateMismatch, match="montage"):
        verify_channel_space(other, path)


def test_certificate_rejects_moved_electrode(tmp_path) -> None:
    """A changed coordinate must invalidate the certificate even if names match."""

    space = _space()
    path = write_certificate(space, tmp_path / "c.json")
    moved = space.pool_positions.copy()
    moved[space.selected_indices[0]] += 0.01
    other = ChannelSpace(**{**space.as_kwargs(), "pool_positions": moved})
    with pytest.raises(CertificateMismatch):
        verify_channel_space(other, path)


def test_certificate_rejects_changed_reference_mode(tmp_path) -> None:
    space = _space()
    path = write_certificate(space, tmp_path / "c.json")
    other = ChannelSpace(**{**space.as_kwargs(), "reference_mode": "subset_then_average"})
    with pytest.raises(CertificateMismatch, match="reference"):
        verify_channel_space(other, path)


def test_ordering_hash_changes_when_pool_changes(tmp_path) -> None:
    space = _space()
    dropped = ChannelSpace(
        **{
            **space.as_kwargs(),
            "pool_names": space.pool_names[:-1],
            "pool_positions": space.pool_positions[:-1],
            "selected_indices": tuple(i for i in space.selected_indices if i < 7)[:3],
        }
    )
    assert space.ordering_sha256() != dropped.ordering_sha256()


# --------------------------------------------------------------------------- #
# construction from recordings — fails closed
# --------------------------------------------------------------------------- #


def test_build_rejects_duplicate_channel_names() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        build_channel_space(
            per_file_names={"a.bdf": ["E1", "E2", "E2", "Cz"]},
            montage_name="GSN-HydroCel-129",
            n_select=2,
            drop=("Cz",),
            sfreq=100.0,
        )


def test_build_rejects_inconsistent_channel_lists() -> None:
    with pytest.raises(ValueError, match="identical"):
        build_channel_space(
            per_file_names={
                "a.bdf": ["E1", "E2", "E3", "Cz"],
                "b.bdf": ["E1", "E3", "E2", "Cz"],
            },
            montage_name="GSN-HydroCel-129",
            n_select=2,
            drop=("Cz",),
            sfreq=100.0,
        )


def test_build_rejects_channels_absent_from_montage() -> None:
    with pytest.raises(ValueError, match="not in montage"):
        build_channel_space(
            per_file_names={"a.bdf": ["E1", "E2", "NOT_AN_ELECTRODE", "Cz"]},
            montage_name="GSN-HydroCel-129",
            n_select=2,
            drop=("Cz",),
            sfreq=100.0,
        )


def test_build_records_exclusions_with_reasons() -> None:
    space = build_channel_space(
        per_file_names={"a.bdf": ["E1", "E2", "E3", "E4", "Cz"]},
        montage_name="GSN-HydroCel-129",
        n_select=2,
        drop=("Cz",),
        sfreq=100.0,
    )
    assert "Cz" not in space.pool_names
    assert any(name == "Cz" and reason for name, reason in space.excluded)


def test_build_is_reproducible() -> None:
    names = {"a.bdf": [f"E{i}" for i in range(1, 40)] + ["Cz"]}
    a = build_channel_space(
        per_file_names=names,
        montage_name="GSN-HydroCel-129",
        n_select=8,
        drop=("Cz",),
        sfreq=100.0,
    )
    b = build_channel_space(
        per_file_names=names,
        montage_name="GSN-HydroCel-129",
        n_select=8,
        drop=("Cz",),
        sfreq=100.0,
    )
    assert a.selected_names == b.selected_names
    assert a.ordering_sha256() == b.ordering_sha256()
    assert a.reference_operator_sha256() == b.reference_operator_sha256()


def test_build_selection_is_a_subset_of_the_pool_in_pool_order_semantics() -> None:
    space = build_channel_space(
        per_file_names={"a.bdf": [f"E{i}" for i in range(1, 40)] + ["Cz"]},
        montage_name="GSN-HydroCel-129",
        n_select=8,
        drop=("Cz",),
        sfreq=100.0,
    )
    assert len(set(space.selected_names)) == 8
    assert set(space.selected_names) <= set(space.pool_names)
    for name, index in zip(space.selected_names, space.selected_indices, strict=True):
        assert space.pool_names[index] == name
