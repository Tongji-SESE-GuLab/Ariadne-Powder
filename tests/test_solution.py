"""Replay an actual false positive from the initial RTX charge-flipping run."""

import json
from pathlib import Path

import numpy as np
import pytest
from powdercore.chemistry import coordination
from powdercore.jobs import load_config, observed
from powdercore.pattern import Instrument
from powdercore.solution import _density
from powdercore.phasing import ChargeFlip


def test_phase_retry(tmp_path, ex, backend, monkeypatch):
    # Use real maxima and the actual powder counts. The replay fixes the Fourier
    # choices because charge flipping is sensitive to roundoff across devices.
    cfg, base = load_config(ex / "structure/jadarite.json")
    data = observed(cfg, base)
    phases = [
        json.loads((Path(__file__).parent / "data" / f"jadarite-{kind}.json").read_text())
        for kind in ("rejected", "accepted")
    ]
    fit = {"cell": phases[0]["cell"], "space_group": cfg["space_group"]}
    values = iter(phases)

    class Replay:
        def solve(self, **kwargs):
            return next(values), np.zeros((1, 1, 1))

    monkeypatch.setattr(ChargeFlip, "from_pawley", lambda *args, **kwargs: Replay())
    inst = Instrument(**json.loads((Path(__file__).parent / "data/jadarite-instrument.json").read_text()))
    result, hist = _density(data, inst, fit, cfg["solution"], backend, tmp_path, cfg["terms"])
    attempts = json.loads((tmp_path / "phasing_attempts.json").read_text())
    assert [t["accepted"] for t in attempts] == [False, True]
    assert "missing-site" in attempts[0]["rejected"]
    assert (tmp_path / attempts[0]["artifacts"] / "first_fit.cif").exists()
    assert hist["coordination_pass"]
    assert result.rwp == pytest.approx(10.16254, abs=1e-4)
    assert hist["missing_site"]["sigma"] > 8.0
    assert coordination(result.crystal, {"Li-O": 2.28})[0]["coordination_number"] == 4
