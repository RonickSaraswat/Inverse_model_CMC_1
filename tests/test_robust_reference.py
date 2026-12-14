"""The PREP sensor operator R_B = S (I - 11'/n) T_B (eeg.robust_reference)."""

from __future__ import annotations

import mne
import numpy as np
import pytest

from cmc_inverse.eeg import robust_reference as rr


@pytest.fixture(scope="module")
def info() -> mne.Info:
    names = [f"E{i}" for i in range(1, 129)]
    inf = mne.create_info(names, 100.0, "eeg")
    inf.set_montage(mne.channels.make_standard_montage(rr.MONTAGE))
    return inf


SEL = [6, 118, 68, 31, 96, 8, 51, 93, 115, 23, 71, 55, 78, 0, 39, 82]


def test_no_bads_is_pool_average_then_subset(info: mne.Info) -> None:
    from cmc_inverse.eeg.channel_certificate import reference_operator

    r = rr.prep_operator(info, [], SEL)
    assert np.abs(r - reference_operator(n_pool=128, selected_indices=SEL)).max() == 0.0


def test_constant_field_invisible_and_good_channels_untouched(info: mne.Info) -> None:
    bads = ["E1", "E32", "E10", "E56"]
    r = rr.prep_operator(info, bads, SEL)
    assert np.abs(r @ np.ones(128)).max() < 1e-10  # average reference survives
    t = rr.interpolation_matrix(info, bads)
    good = [i for i, c in enumerate(info["ch_names"]) if c not in bads]
    assert np.array_equal(t[good], np.eye(128)[good])
    bad_idx = [info["ch_names"].index(b) for b in bads]
    assert np.all(t[bad_idx][:, bad_idx] == 0.0)  # bad channels carry no weight


def test_bad_channel_content_does_not_reach_output(info: mne.Info) -> None:
    """A huge signal on a bad electrode must not appear in any output channel."""
    bads = ["E32"]
    r = rr.prep_operator(info, bads, SEL)
    x = np.zeros((128, 50))
    x[31] = 1e4 * np.random.default_rng(0).standard_normal(50)
    assert np.abs(r @ x).max() == 0.0


def test_exclusion_rule() -> None:
    rec = {"bads": [f"E{i}" for i in range(26)], "n_pool": 128, "selected_bads": []}
    assert rr.excluded(rec) is not None
    rec = {"bads": ["E1"] * 5, "n_pool": 128, "selected_bads": ["a", "b", "c", "d", "e"]}
    assert rr.excluded(rec) is not None
    rec = {"bads": ["E1"], "n_pool": 128, "selected_bads": ["E1"]}
    assert rr.excluded(rec) is None
