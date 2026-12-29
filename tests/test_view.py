"""Read the data the local report will display and check it against output files."""

import json
import re
from urllib.parse import unquote

import numpy as np
import pytest

from powdercore.cli import main
from powdercore.jobs import run_job
from powdercore.view import report


def test_personal_view(ex, tmp_path):
    data = tmp_path / "job #1"
    run_job(ex / "total/si-ni.json", data)
    output = tmp_path / "screen" / "output.html"
    assert main(["report", str(data), "-o", str(output)]) == 0
    html = output.read_text(encoding="utf8")
    assert 'id="verification"' not in html and "公开实测数据" not in html
    serialized = re.search(r'<script type="application/json" id="dataset">(.*?)</script>', html)
    groups = json.loads(serialized.group(1))["groups"]
    assert [len(g["items"]) for g in groups] == [1, 3]
    for item in [x for g in groups for x in g["items"]]:
        for _, path in item["files"]:
            assert (output.parent / unquote(path)).is_file()
    row = groups[0]["items"][0]
    assert row["labels"][-2:] == ["Si", "Ni"]
    assert row["value"] == pytest.approx(9.915057, abs=0.00001)
    t = np.asarray(row["data"])
    np.testing.assert_allclose(t[4] + t[5], t[2])
    np.testing.assert_allclose(t[1] - t[2], t[3])
    with pytest.raises(FileExistsError):
        report(data, output)
    (data / "structure/phases.csv").write_text("r_A,Si,Ni\n1,2,3\n2,1,3\n")
    with pytest.raises(ValueError):
        report(data, tmp_path / "invalid.html")


def test_table_validation(tmp_path):
    src = tmp_path / "job"
    src.mkdir()
    table = src / "profile.csv"
    table.write_text("two_theta_deg,observed,calculated,weight,difference\n2,4,1,1,4\n3,5,4,1,1\n")
    with pytest.raises(ValueError, match="difference"):
        report(src, tmp_path / "wrong.html")
    table.write_text("two_theta_deg,observed,calculated,weight,difference\n2,4,1,1,3\n3,5,4,1,1\n")
    (src / "fit.json").write_text(json.dumps({"space_group": "</script><bad>", "converged": False}))
    dst = tmp_path / "ok.html"
    report(src, dst)
    html = dst.read_text(encoding="utf-8")
    assert "<bad>" not in html and "优化未收敛" in html
