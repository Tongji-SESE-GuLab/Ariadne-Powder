"""Equivalent absences, weights, chemical priors, and withheld peaks."""

import numpy as np
import pytest
from powdercore.indexing import screen_space_groups, rank_space_groups


def test_extinction_and_holdout(backend):
    # Use cubic Fm-3m and F432 here for a compact exact metric search.
    h2 = np.array([3, 4, 8, 11, 12, 16, 19, 20, 24, 27, 32, 35, 36, 40, 43, 44])
    peaks = 2 * np.rad2deg(np.arcsin(0.71 * np.sqrt(h2) / (2 * 5.64)))
    options = dict(
        backend=backend,
        space_groups=["F m -3 m", "F 4 3 2", "P m -3 m"],
        max_peaks=11,
        seed_count=5,
        lengths=(4.0, 7.0),
        volumes=(60.0, 400.0),
    )
    a = screen_space_groups(peaks, 0.71, **options)
    b = screen_space_groups(peaks[:11], 0.71, **options)
    assert a["extinction_classes"] == 2 and a["space_groups"] == 3
    first = a["solutions"][0]
    assert set(first["group_numbers"]) == {209, 225}
    assert first["cell"][0] == pytest.approx(5.64)
    assert first["additional_peaks"]["matched"] == 5
    assert [{k: v for k, v in row.items() if k != "additional_peaks"} for row in a["solutions"]] == b[
        "solutions"
    ]


def test_density_preserves_raw_evidence():
    data = dict(
        observed_deg=list(range(5, 17)),
        solutions=[
            dict(
                predicted=12,
                merit=0.91,
                compatible_groups=["P 21 21 21"],
                volume_A3=100.0,
                rms_deg=0.03,
                space_group="P 21 21 21",
            ),
            dict(
                predicted=14,
                merit=0.75,
                compatible_groups=["P 21 21 21"],
                volume_A3=720.0,
                rms_deg=0.04,
                space_group="P 21 21 21",
            ),
        ],
    )
    m = dict(formula={"C": 9, "N": 2, "H": 8}, zprime=1, density_g_cm3=[1.0, 1.9])
    a = rank_space_groups(data, molecular_crystal=m)
    good, bad = a["solutions"]
    assert bad["rank_f1"] == 1 and bad["rank_selected"] is None
    assert good["rank_selected"] == 1 and good["density_g_cm3"]["P 21 21 21"] == pytest.approx(1.33, abs=0.01)
    assert "rank_selected" not in data["solutions"][0]
    with pytest.raises(ValueError, match="formula"):
        rank_space_groups(data, molecular_crystal=dict(m, zprime=0))
