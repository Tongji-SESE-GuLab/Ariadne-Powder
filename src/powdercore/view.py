"""Render PowderCore outputs as an offline HTML page with no external scripts."""

from __future__ import annotations
import json
import os
from pathlib import Path
from urllib.parse import quote
import numpy as np
from .fit import weighted_rwp

UI = Path(__file__).parent / "ui"
SINGLE = {
    "gr.csv": "G(r)",
    "fq.csv": "F(Q)",
    "sq.csv": "S(Q)",
    "intensity.csv": "I(Q)",
    "calculated.csv": "计算强度",
    "distribution.csv": "I₀ 分布",
}
AXIS = {
    "r_A": "r / Å",
    "Q_A_inverse": "Q / Å⁻¹",
    "two_theta_deg": "2θ / °",
    "tof": "TOF",
    "radius_A": "半径 / Å",
}


def render(model, path, *, replace=False):
    """Inject the data last. Do not parse filenames or metadata as HTML."""
    template = (UI / "report.html").read_text(encoding="utf-8")
    if model.get("personal"):
        for block in ("verification", "header-links"):
            pre, tail = template.split("<!-- " + block + " -->", 1)
            template = pre + tail.split("<!-- /" + block + " -->", 1)[1]
        template = template.replace("公开实测数据", "本地计算结果").replace(
            "实验数据与处理记录 · 2026-12-29", "本地分析"
        )
        template = template.replace("从原始峰位到晶体结构，从散射强度到原子对分布函数。", "本地分析结果")
        template = template.replace(
            "主图取自 Mac CPU。点击图例可显示或隐藏曲线，原始精度数据见 CSV。补氢采用几何模型，分子视图按成键距离连线，配位视图包含周期像。",
            "点击图例切换曲线。差值为观测值减去计算值。CSV 和参数文件链接使用本地相对路径。",
        )
    data = json.dumps(model, separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace(
        "<", "\\u003c"
    )
    page = (
        template.replace("{{STYLE}}", (UI / "report.css").read_text(encoding="utf-8"))
        .replace("{{SCRIPT}}", (UI / "report.js").read_text(encoding="utf-8"))
        .replace("{{MODEL}}", data)
    )
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w" if replace else "x", encoding="utf-8") as file:
        file.write(page)


def _table(p):
    with p.open(encoding="utf-8-sig") as fp:
        labels = fp.readline().strip().split(",")
        t = np.loadtxt(fp, delimiter=",", ndmin=2)
    if (
        len(t) < 2
        or t.shape[1] != len(labels)
        or not np.all(np.isfinite(t))
        or not np.all(np.diff(t[:, 0]) > 0)
    ):
        raise ValueError(f"expected a finite table with ascending axis in {p}")
    return labels, t


def _record(path):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}


def _entry(path, source, output):
    folder = path.parent
    fields, t = _table(path)
    axis = AXIS.get(fields[0], fields[0])
    prefix = folder.relative_to(source).as_posix()
    name = source.name if prefix == "." else prefix
    meta = _record(folder / "fit.json")
    if not meta and folder != source:
        outer = _record(folder.parent / "fit.json")
        meta = outer.get("datasets", {}).get(folder.name, {})
    extra = []
    files = []

    def link(label, p):
        try:
            href = quote(Path(os.path.relpath(p, output.parent)).as_posix(), safe="/.")
        except ValueError:  # Separate Windows volumes.
            href = p.as_uri()
        files.append((label, href))

    link("原始表格", path)
    extra_bounds = []
    note = ""
    window = None
    log = False
    details = []
    metric = None
    value = None
    if path.name in SINGLE and len(fields) == 2:
        v = SINGLE[path.name]
        name += " · " + v
        signal = {
            "F_A_inverse": "F(Q) / Å⁻¹",
            "G_A_minus2": "G(r) / Å⁻²",
            "I_coherent": "I(Q)",
            "calculated": "计算强度",
            "I0_bin": "I₀",
            "S": "S(Q)",
        }.get(fields[1], fields[1])
        labels = [v]
        data = t.T
        facts = [("采样点", f"{len(t):,}"), ("起点", f"{t[0, 0]:.6g}"), ("终点", f"{t[-1, 0]:.6g}")]
        note = "横坐标与强度取自 " + path.name + "。"
        meta = {}
    else:
        if fields[1:3] not in (
            ["observed", "calculated"],
            ["y_observed", "y_calculated"],
            ["observed", "predicted"],
            ["G_measured_band", "G_intramolecular"],
        ):
            raise ValueError(f"unknown profile schema in {path}")
        x, y, f = t.T[:3]
        delta = y - f
        if not np.allclose(delta, t[:, -1], atol=1.0e-9, rtol=1.0e-9):
            budget = 6.0e-12 * np.maximum(1.0, abs(y) + abs(f) + abs(delta))
            if np.any(abs(t[:, -1] - delta) > budget):
                raise ValueError(f"inconsistent difference column in {path}")
        w = t[:, fields.index("weight")] if "weight" in fields else np.ones_like(y)
        if np.any(w < 0) or (w > 0).sum() < 2 or w @ (y * y) <= 0:
            raise ValueError(f"invalid weights or signal in {path}")
        labels = ["实测", "计算", "差值"]
        metric = "Rwp" if "rwp_percent" in meta or fields[0] in ("two_theta_deg", "tof") else "Rw"
        meta_key = "rwp_percent" if metric == "Rwp" else "Rw_percent"
        value = weighted_rwp(y, f, w)
        info = _record(folder / "analysis.json")
        if path.name == "profile.csv":
            if meta_key in meta and abs(meta[meta_key] - value) > 1.0e-6:
                raise ValueError(f"fit summary and saved profile disagree in {path}")
            if fields[-1] == "difference" and "weight" not in fields and "compare_range_A" in info:
                window = info["compare_range_A"]
                keep = (x >= window[0]) & (x <= window[1])
                value = weighted_rwp(y[keep], f[keep], w[keep])
                metric = "相对 L₂"
                labels[0] = "参考"
                labels[1] = "变换结果"
            elif np.any(w == 0):
                window = x[w > 0][[0, -1]].tolist()
            if len(fields) == 6:
                extra.append(("背景", t[:, 3]))
            for p in sorted(folder.glob("*.cif")):
                link(p.name, p)
            phases = folder / "phases.csv"
            if phases.is_file():
                ph, b = _table(phases)
                if (
                    len(b) != len(x)
                    or not np.allclose(b[:, 0], x, rtol=1e-11)
                    or not np.allclose(b[:, 1:].sum(1), f, rtol=1.0e-8, atol=1.0e-8)
                ):
                    raise ValueError("phase curves do not add up to the saved profile")
                if len(ph) > 2:
                    extra.extend(zip(ph[1:], b.T[1:]))
                link("分相曲线", phases)
            check = folder / "gsas_check.csv"
            if check.is_file():
                _, b = _table(check)
                if b.shape != t.shape or not np.allclose(b[:, :3], t[:, :3], rtol=1.0e-11, atol=1.0e-8):
                    raise ValueError("GSAS-II check uses different observations or parameters")
                extra.append(("GSAS-II 回算", b[:, 3]))
                link("GSAS-II 回算", check)
            extra_bounds = meta.get("at_bound", [])
            for k, z in meta.get("parameters", {}).items():
                if isinstance(z, (float, int)):
                    details.append((k, f"{z:.8g}"))
            if "converged" in meta:
                note = "优化已收敛。" if meta["converged"] else "优化未收敛，请检查本次拟合记录。"
            if "space_group" in meta:
                note += " 空间群 " + str(meta["space_group"]) + "。"
        else:
            labels = ["实测", "预测" if path.name == "holdout.csv" else "分子内贡献", "差值"]
            name += " · " + ("留出" if path.name == "holdout.csv" else "分子内贡献")
            meta = {}
        signal = {"r_A": "G(r) / Å⁻²", "Q_A_inverse": "F(Q) / Å⁻¹"}.get(fields[0], "强度 / 原始单位")
        if fields[0] == "Q_A_inverse" and "rwp_percent" in meta:
            log = bool(t[:, :3].min() > 0)
            axis += " · 对数" if log else ""
            signal = "I(Q)" + (" · 对数" if log else "")
        labels.extend(label for label, _ in extra)
        data = [x, y, f, delta, *[v for _, v in extra]]
        facts = (
            [("采样点", f"{len(t):,}"), ("正权重点", f"{np.count_nonzero(w):,}")]
            if "weight" in fields
            else [("采样点", f"{len(t):,}")]
        )
        if window:
            facts.append(("评价区间", f"{window[0]:.6g} – {window[1]:.6g}"))
        if meta.get("backend"):
            facts.append(("计算", meta["backend"].upper()))
    for fn, label in [("fit.json", "拟合记录"), ("analysis.json", "分析记录"), ("run.json", "运行记录")]:
        p = folder / fn
        if p.is_file():
            link(label, p)
    return dict(
        key=path.relative_to(source).as_posix(),
        title=name,
        headline=name,
        tag=path.name,
        data=[column.tolist() for column in data],
        labels=labels,
        axis=axis,
        signal=signal,
        window=window,
        metric=metric,
        value=value,
        log=log,
        files=files,
        facts=facts,
        note=note,
        bounds=extra_bounds,
        detail=details,
    )


def report(directory, output):
    """Write a portable figure with embedded numeric data and relative source links."""
    source = Path(directory).resolve(strict=True)
    target = Path(output).resolve()
    if not source.is_dir() or target.suffix.lower() != ".html":
        raise ValueError("supply a result directory and an HTML destination")
    if target.exists():
        raise FileExistsError(target)
    contents = sorted(p for p in source.rglob("*.csv") if p.name in {"profile.csv", "holdout.csv", *SINGLE})
    groups = []
    for mode, flag in (("精修与对照", True), ("散射与计算谱", False)):
        rows = [_entry(p, source, target) for p in contents if (p.name not in SINGLE) == flag]
        if rows:
            groups.append(dict(title=mode, caption="数据目录 · " + source.name, items=rows))
    if not groups:
        raise ValueError("no PowderCore profile or scattering tables")
    render(dict(personal=True, groups=groups), target)
    return dict(output=str(output), tables=len(contents))
