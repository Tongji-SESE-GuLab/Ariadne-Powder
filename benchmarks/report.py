"""Build the offline Chinese measurement explorer from audited local artifacts."""

from __future__ import annotations
from pathlib import Path
import argparse
import csv
import os
from urllib.parse import quote

import gemmi
import numpy as np
from scipy.sparse.csgraph import connected_components
from powdercore import Crystal, Pattern
from powdercore.chemistry import coordination
from powdercore.view import _entry, render
from artifacts import read_json as read
from audit import VARIANTS, directory, numeric, require

HERE = Path(__file__).resolve().parent
EX = HERE.parent / "examples"

SAMPLES = {
    "jadarite": (
        "贾达尔石",
        "LiNaSiB₃O₇(OH)",
        "电荷翻转与差值图",
        "差值图在 8.41σ 处给出 Li 候选，四个配位氧通过几何检查。加入 Li 后 Rwp 从 13.59% 降至 10.16%，再按几何添加羟基氢。CUDA 第一次尝试未找到满足配位的残差峰，第二个种子通过。",
    ),
    "cimetidine": (
        "西咪替丁",
        "C₁₀H₁₆N₆S",
        "柔性片段与密度引导",
        "给定分子连接和初始构象，搜索平移、取向和八个扭转自由度。解后逐元素匹配 Durham 坐标，允许空间群操作和原点变换。",
    ),
    "lactose": (
        "α-乳糖一水合物",
        "C₁₂H₂₂O₁₁ · H₂O",
        "柔性片段与晶格水",
        "先定位乳糖重原子和水氧，再检查手性、补氢和精修。水氢按几何和氢键环境定位，加入前 Rwp 为 9.46%。",
    ),
    "sucrose": (
        "蔗糖 · 长曝光",
        "C₁₂H₂₂O₁₁",
        "电荷翻转与立体化学",
        "8716 号谱每步曝光 0.20 s。从粉末峰积分与元素序列寻找 23 个非氢位点。跨晶胞重建分子，用给定的蔗糖手性筛选构型，再补氢并施加几何约束。",
    ),
    "rod": (
        "芳香族棒状分子",
        "C₁₈H₁₇NO₂",
        "柔性片段与三个扭转角",
        "利用分子片段在长轴约 33 Å 的晶胞中定位，极性轴原点可平移。最终通过 Durham 重原子坐标核对。",
    ),
    "aminoquinoline": (
        "3-氨基喹啉",
        "C₉H₈N₂",
        "刚性分子定位",
        "给定 XYZ 分子几何，利用低角峰提取的强度搜索取向和平移。全谱精修后检查相邻分子的重原子接触。",
    ),
    "pbso4": (
        "硫酸铅",
        "PbSO₄",
        "特殊位置与四面体约束",
        "先定位铅，再用镜面上的硫和 SO₄ 四面体约束定位氧。当前显示 X 射线单独解，联合精修见多谱与 TOF。",
    ),
    "y2o3": (
        "氧化钇",
        "Y₂O₃",
        "Wyckoff 位点与配位",
        "给定 Y 的 8 位点和 24 位点分支，O 取一般位置。筛选后的两种 Y 均为六配位，27 个提取峰中有 25 个得到指标。",
    ),
    "rutile": (
        "金红石",
        "TiO₂",
        "特殊位置与内部自由度",
        "采用 Ti 特殊位置和氧的坐标等式。对称展开后 Ti 配位数为 6，O 为 3。解后用 Durham 参考 CIF 核对。",
    ),
}
REFERENCE = {
    "ni": "Ni",
    "batio3": "BaTiO₃",
    "ceo2": "CeO₂",
    "si-ni": "Si / Ni",
    "sapphire": "蓝宝石",
    "pt": "Pt",
    "au-dna": "Au–DNA",
    "menthol": "L-薄荷醇",
}


def package_structure(c, config, key):
    """Real fractional coordinates and periodic contact images. No ideal templates."""
    matrix = np.array(c.unit.orth.mat)
    molecule = config["solution"].get("method") == "fragment" or key == "sucrose"
    if molecule:
        symbols = [a.element for a in c.sites]
        labels = [a.label for a in c.sites]
        pts = c.atoms[:, :3] @ matrix.T
        r = np.array([gemmi.Element(sym).covalent_r for sym in symbols])
        adj = np.linalg.norm(pts[:, None] - pts[None], axis=2) < 1.18 * (r[:, None] + r[None])
        np.fill_diagonal(adj, False)
        count, clusters = connected_components(adj)
        require(count == (2 if key == "lactose" else 1), key)
        if key == "lactose":
            require(sorted(np.bincount(clusters)) == [3, 45], key)
        require(all(n == 1 for n, s in zip(adj.sum(1), symbols) if s == "H"), key)
        edges = np.transpose(np.nonzero(np.triu(adj, 1)))
        label = "分子与晶格水" if key == "lactose" else "完整分子"
    else:
        site = {"jadarite": "Li14", "pbso4": "S1", "y2o3": "Y2", "rutile": "Ti1"}[key]
        limits = config["solution"]["coordination"]
        neighborhood = next(d for d in coordination(c, limits) if d["site"] == site)
        origin = c.sites[c.labels[site]]
        labels = [site] + [r["label"] for r in neighborhood["contacts"]]
        symbols = [origin.element] + [r["element"] for r in neighborhood["contacts"]]
        pts = np.array([origin.xyz] + [r["xyz"] for r in neighborhood["contacts"]]) @ matrix.T
        edges = np.array([(0, i) for i in range(1, len(pts))])
        distances = np.linalg.norm(pts[1:] - pts[0], axis=1)
        label = f"{origin.element}–O · {min(distances):.3f}–{max(distances):.3f} Å"
    pts = pts - pts.mean(0)
    _, _, axes = np.linalg.svd(pts, full_matrices=False)
    if np.linalg.det(axes) < 0:
        axes[-1] *= -1
    return dict(
        xyz=(pts @ axes.T).round(6).tolist(),
        symbols=symbols,
        labels=labels,
        edges=edges.tolist(),
        title=label,
    )


def rounded(array, digits=9):
    return [float(f"{v:.{digits}g}") for v in array]


class Explorer:
    def __init__(self, root):
        self.root = root
        self.mac = root / "macos"
        self.audit = read(root / "audit.json")
        self.groups = []
        self.files = set()
        self.active = None

    def group(self, title, caption):
        self.active = dict(title=title, caption=caption, items=[])
        self.groups.append(self.active)

    def link(self, path):
        if not path.is_file():
            raise FileNotFoundError(path)
        rel = quote(Path(os.path.relpath(path, self.root)).as_posix(), safe="/.")
        self.files.add(rel)
        return rel

    def entry(
        self,
        key,
        title,
        path,
        *,
        axis="r / Å",
        signal="G(r) / Å⁻²",
        note="",
        tag="结构精修",
        headline=None,
        value=None,
        metric=None,
        meta=None,
        labels=("实测", "计算"),
        other=None,
        window=None,
        log=False,
        arrays=None,
        geometry=None,
        files=None,
        detail=None,
        extra_bounds=None,
    ):
        extras = []
        if arrays is None:
            t = numeric(path)
            x, y, f = t.T[:3]
            if t.shape[1] == 6:
                extras.append(("背景", t[:, 3]))
        else:
            x, y, f = arrays
        stats = path.with_name("fit.json")
        info = read(stats) if stats.exists() else {}
        if value is None:
            metric = metric or ("Rwp" if "rwp_percent" in info else "Rw")
            value = info.get("rwp_percent", info.get("Rw_percent"))
        if metric is None:
            metric = "Rw"
        if value is None:
            raise ValueError(key)
        if other is not None:
            extras += other
        if path.with_name("phases.csv").exists() and path.name == "profile.csv":
            file = path.with_name("phases.csv")
            table = numeric(file)
            if table.shape[1] > 2:
                names = file.open(encoding="utf8").readline().strip().split(",")[1:]
                extras.extend(zip(names, table.T[1:]))
        more = []
        if files:
            more.extend(files)
        more.append(("谱线 CSV", path))
        if stats.exists():
            more.append(("参数 JSON", stats))
        if path.name == "profile.csv":
            for p in sorted(path.parent.glob("*.cif")):
                more.append(("结构 CIF" if p.stem == "refined" else p.stem + " CIF", p))
        extra = list(info.get("at_bound", [])) + list(extra_bounds or [])
        data = [rounded(x, 11), rounded(y), rounded(f), rounded(y - f)]
        for k, v in extras:
            require(len(v) == len(x), key)
            data.append(rounded(v))
        item = dict(
            key=key,
            title=title,
            headline=headline or title,
            axis=axis,
            signal=signal,
            note=note,
            tag=tag,
            value=value,
            metric=metric,
            points=info.get("points", len(x)) if path.name == "profile.csv" else len(x),
            data=data,
            labels=[*labels, "差值", *[x[0] for x in extras]],
            facts=meta or [],
            geometry=geometry,
            window=window,
            log=log,
            bounds=extra,
            files=[(k, self.link(path)) for k, path in more],
            detail=detail,
        )
        self.active["items"].append(item)
        return item

    def coordinate_info(self, ref):
        files = [
            ("坐标对照表", self.root / "coordinates.csv"),
            ("逐位点偏差", self.root / "coordinate_detail.json"),
        ]
        detail = []
        for n, entry in enumerate([ref, *ref["secondary"]]):
            src = entry["source"]
            label = src["identifier"]
            if "temperature_K" in src:
                label += f" · {src['temperature_K']:g} K"
            prefix = "第二参考" if n else "主参考"
            detail.extend(
                [
                    (prefix, label),
                    (
                        f"{entry['sites']} 个非氢原子 RMSD / 最大偏差",
                        f"{entry['rms_A']:.4f} / {entry['max_A']:.4f} Å",
                    ),
                ]
            )
            files.append((prefix + "坐标", HERE.parent / src["path"]))
        return detail, files

    def powder(self):
        self.group(
            "粉末解结构",
            "9 种材料的 10 条实测谱 · 先给定空间群及化学先验，再从原始峰位搜索晶胞。晶系筛查另列消光候选。",
        )
        d = self.mac / "structures"
        cases = read(d / "summary.json")["cases"]
        for key, (title, formula, method, note) in SAMPLES.items():
            row = cases[key]
            fit = d / key / "final"
            cfg = read(d / key / "input.json")
            c = Crystal.read(fit / "refined.cif")
            cert = self.audit["variants"]["macos-cpu"]["powder"][key]
            rank = cert["rank"]
            rms = cert["reference"]["rms_A"]
            metrics = [
                ("空间群", row["space_group"]),
                ("Pawley Rwp", f"{row['pawley_percent']:.3f}%"),
                ("已指标化", f"{row['indexed']} / {row['observed']}"),
            ]
            metrics.append(("主参考 RMSD", f"{rms:.4f} Å"))
            p = numeric(d / key / "pawley.csv")
            base = numeric(fit / "profile.csv")
            np.testing.assert_allclose(p[:, 0], base[:, 0], atol=1.0e-8)
            files = [("求解记录", d / key / "solution.json")]
            detail = [
                ("晶胞边长 / Å", " · ".join(f"{v:.5f}" for v in row["cell"][:3])),
                ("晶胞角 / °", " · ".join(f"{v:.3f}" for v in row["cell"][3:])),
                ("晶系筛查首位", " / ".join(rank["leading_groups"])),
                (
                    "相容解排名 · F₁ → F₃ → 化学筛选",
                    f"{rank['group_rank_f1']} → {rank['group_rank_recall']} → {rank['group_rank_selected']}",
                ),
            ]
            ref_info, refs = self.coordinate_info(cert["reference"])
            detail.extend(ref_info)
            files.extend(refs)
            if key == "lactose":
                note += "两套外部坐标的 RMSD 分别为 0.0919 和 0.8812 Å。混合粉末参考的水氧与最近氧仅相距 2.127 Å，可到「坐标对照」单独替换水氧并比较残差。"
            if key == "jadarite":
                files.append(
                    (
                        "CUDA 重试",
                        directory(self.root, "workstation-cuda", "structures")
                        / key
                        / "phasing_attempts.json",
                    )
                )
            for v, title2 in zip(VARIANTS, ["Mac CPU", "工作站 CPU", "工作站 CUDA"]):
                r = read(directory(self.root, v, "structures") / "summary.json")["cases"][key]
                detail.append((title2, f"{r['rwp_percent']:.6f}%  ·  {r['total_seconds']:.2f} s"))
            self.entry(
                key,
                title,
                fit / "profile.csv",
                headline=title + "  ·  " + formula,
                axis="2θ / °",
                signal="强度 / 原始单位",
                tag=method,
                note=note,
                meta=metrics,
                geometry=package_structure(c, cfg, key),
                files=files,
                detail=detail,
                extra_bounds=["Pawley " + n for n in row["pawley_active_bounds"]],
                other=[("Pawley", p[:, 2])],
            )

        f = self.mac / "repeat/8714"
        reference = self.audit["variants"]["macos-cpu"]["repeated_sucrose"]
        rms = reference["assignment"]["rms_A"]
        pair = reference["cross_prediction"]
        info, refs = self.coordinate_info(reference["external_reference"])
        overlay = numeric(f.parent / "transfer-8714.csv")
        np.testing.assert_allclose(overlay[:, :3], numeric(f / "final/profile.csv")[:, :3])
        self.entry(
            "sucrose-8714",
            "蔗糖 · 短曝光",
            f / "final/profile.csv",
            headline="蔗糖  ·  100 K 短曝光复测",
            axis="2θ / °",
            signal="强度 / 原始单位",
            tag="独立扫描 8714 · 0.05 s / 步",
            note="沿用 8716 的求解配置和种子，换入 8714 的谱线与仪器文件后从头求解。23 个非氢原子的 24 条连接和手性均一致。点击图例的“长曝光坐标”查看固定 8716 分数坐标与位移参数后，采用 8714 的晶胞、峰形并仅拟合比例和背景得到的对照。",
            labels=("短曝光实测", "短曝光解"),
            other=[("长曝光坐标", overlay[:, 3]), ("Pawley", numeric(f / "pawley.csv")[:, 2])],
            meta=[
                ("Pawley Rwp", f"{reference['Pawley_Rwp_percent']:.3f}%"),
                ("长曝光坐标 Rwp", f"{pair[0]['transferred_Rwp_percent']:.3f}%"),
                ("两次测量 RMSD", f"{rms:.4f} Å"),
                ("最大偏差", f"{reference['assignment']['max_A']:.4f} Å"),
            ],
            files=[
                ("两次测量对照", self.root / "sucrose.csv"),
                ("长曝光坐标回算", f.parent / "transfer-8714.csv"),
                ("短曝光坐标回算", f.parent / "transfer-8716.csv"),
                ("求解记录", f / "solution.json"),
                *refs,
            ],
            geometry=package_structure(
                Crystal.read(f / "final/refined.cif"), read(f / "input.json"), "sucrose"
            ),
            detail=[
                ("反向代入长曝光谱 Rwp", f"{pair[1]['transferred_Rwp_percent']:.3f}%"),
                ("长曝光独立精修 Rwp", f"{pair[1]['direct_Rwp_percent']:.3f}%"),
                ("匹配方式", "P2₁ 对称及允许的原点平移 · 同元素配对"),
                *info,
            ],
        )

    def coordinate_controls(self):
        base = self.root / "coordinate_controls"
        summary = read(base / "summary.json")
        self.group(
            "坐标对照",
            "相同的晶胞、仪器、位移参数和权重 · 选择一套坐标切换计算谱、差值和 Rwp。可点击图例叠加其余曲线。",
        )
        for key, title in (("lactose", "乳糖"), ("sucrose", "蔗糖 8716"), ("sucrose-8714", "蔗糖 8714")):
            path = base / (key + ".csv")
            result = summary[key]
            x, y, w, *arrays = numeric(path).T
            curves = dict(zip(result["curves"], arrays, strict=True))
            first, second = (result[i]["source"] for i in ("primary", "secondary"))
            files = [
                ("对照参数与几何", base / "summary.json"),
                ("原子匹配表", self.root / "coordinates.csv"),
                (first["identifier"], HERE.parent / first["path"]),
                (second["identifier"], HERE.parent / second["path"]),
            ]
            labels = ["本次解", first["identifier"], second["identifier"]]
            u = result["common_Uiso_A2"]
            info = [
                ("目标谱", f"{len(x):,} 点 · {x[0]:g}–{x[-1]:g}°"),
                ("固定 Uiso / Å²", " · ".join(f"{e} {u[e]:.5f}" for e in "CO")),
                ("分子检查", "每套 23 个非氢位点、24 条键、手性与输入一致"),
            ]
            for mode, suffix in (("non_H", "去氢"), ("with_H", "含氢")):
                names = [mode + "_" + r for r in ("own", "primary", "secondary")]
                values = [result[r][mode]["Rwp_percent"] for r in ("own", "primary", "secondary")]
                note = "将三套分数坐标分别放入实测晶胞，只拟合比例和六项背景。"
                if mode == "non_H":
                    note += "全部去除氢，比较非氢位点对强度的影响。"
                else:
                    note += (
                        "各用所属 CIF 的氢坐标，统一令 Uiso(H) = 1.5 Uiso(O)。本次解的氢位置来自几何模型。"
                    )
                if key == "lactose":
                    note += "主参考是 150 K 单晶，第二参考为 298 K 混合物粉末。两者晶格水氧最近的 O···O 距离分别为 2.723 和 2.127 Å。"
                else:
                    note += "两条 100 K 蔗糖谱分别对照 298 K 单晶与 293.1 K 伪单晶。"
                record = self.entry(
                    "check-" + key + ("-heavy" if mode == "non_H" else "-all"),
                    title + " · " + suffix,
                    path,
                    headline=title + " · " + suffix + "坐标回算",
                    axis="2θ / °",
                    signal="强度 / 原始单位",
                    tag="固定分数坐标",
                    metric="Rwp",
                    value=values[0],
                    labels=("实测", labels[0]),
                    arrays=(x, y, curves[names[0]]),
                    other=[(lab, curves[name]) for lab, name in zip(labels[1:], names[1:])],
                    files=files,
                    meta=[(lab, f"{v:.3f}%") for lab, v in zip(labels, values)],
                    detail=info + ([("固定 Uiso(H)", f"{u['H']:.5f} Å²")] if mode == "with_H" else []),
                    note=note,
                )
                record["controls"] = values
            if key == "lactose":
                values = [
                    result["own"]["non_H"]["Rwp_percent"],
                    result["primary"]["swap_water"]["Rwp_percent"],
                    result["secondary"]["swap_water"]["Rwp_percent"],
                    result["own"]["sugar_only"]["Rwp_percent"],
                ]
                tags = ["本次解水氧", "单晶水氧", "混合粉末水氧", "移除水氧"]
                distances = [result[r]["water_displacement_A"] for r in ("primary", "secondary")]
                record = self.entry(
                    "check-water",
                    "乳糖 · 只换水氧",
                    path,
                    headline="乳糖一水合物 · 只换水氧",
                    axis="2θ / °",
                    signal="强度 / 原始单位",
                    tag="固定 23 个糖分子非氢位点",
                    metric="Rwp",
                    value=values[0],
                    labels=("实测", tags[0]),
                    arrays=(x, y, curves["non_H_own"]),
                    other=list(
                        zip(
                            tags[1:],
                            (
                                curves["swap_water_primary"],
                                curves["swap_water_secondary"],
                                curves["sugar_only"],
                            ),
                        )
                    ),
                    meta=[(lab, f"{v:.3f}%") for lab, v in zip(tags, values)],
                    files=files,
                    detail=info
                    + [
                        ("单晶水氧位移", f"{distances[0]:.4f} Å"),
                        ("混合粉末水氧位移", f"{distances[1]:.4f} Å"),
                    ],
                    note="先依分子连接匹配乳糖，利用 23 个非氢位点确定原点，再分别代入两份参考的水氧。糖分子保持本次解，各模型统一去氢，仅重估比例与六项背景。混合粉末参考的水氧位移较大，代入后残差高于移除水氧。",
                )
                record["controls"] = values

    def total(self):
        self.group(
            "总散射与 PDF",
            "I → S(Q) → F(Q) → G(r) · 实测原始强度约化、结构拟合、长距离留出预测和窗函数敏感性。",
        )
        d = self.mac / "reduction"
        rows = read(d / "summary.json")["samples"]
        for key in ["si-ni", "batio3", "ni", "ceo2", "sapphire", "pt"]:
            row = rows[key]
            loc = d / key
            meta = [
                ("约化 G 相对 L₂", f"{row['gr']['relative_l2']:.2e}"),
                ("Q 点数", str(row["job"]["q_points"])),
            ]
            note = (
                "原始强度经约化后得到 G(r)，据此精修晶体结构。约化误差以随样例提供的 PDFgetX 参考 G(r) 为准。"
            )
            if key == "si-ni":
                note = "Si 与 Ni 共用 Qdamp、Qbroad，两个相的非负振幅分别求解。它们表征散射贡献。两相模型的留出区间 Rw 从 51.14% 降至 15.92%。"
            if key == "batio3":
                note = "四方模型放开轴比与内部位移。O2 的 Uiso 和 δ₂ 达到设定界值。用短程精修参数外推，长程 Rw 从 25.10% 降至 17.48%。"
            if "controls" in row:
                first, last = row["controls"].values()
                meta += [
                    ("简化模型 Rw", f"{first['full_Rw_percent']:.2f}%"),
                    ("留出 Rw", f"{last['test_Rw_percent']:.2f}%"),
                ]
            files = [
                (label, loc / f"{s}.csv") for label, s in [("S(Q)", "sq"), ("F(Q)", "fq"), ("G(r)", "gr")]
            ]
            self.entry(
                "fit-" + key,
                REFERENCE[key] + " · 结构",
                loc / "structure/profile.csv",
                note=note,
                tag="多相 PDF" if key == "si-ni" else "总散射 PDF",
                meta=meta,
                files=files,
            )
            if "controls" not in row:
                continue
            first, last = row["controls"].values()
            a, b = row["controls"]
            names = ["仅 Si", "Si + Ni"] if key == "si-ni" else ["立方", "四方"]
            f = loc / (a + "-fit15") / "holdout.csv"
            g = loc / (b + "-fit15") / "holdout.csv"
            self.entry(
                "held-" + key,
                REFERENCE[key] + " · 留出",
                g,
                metric="预测 Rw",
                value=last["test_Rw_percent"],
                tag="不重新缩放",
                labels=("实测", names[1]),
                other=[(names[0], numeric(f)[:, 2])],
                meta=[
                    ("训练区间", "1.55–15 Å"),
                    ("留出区间", "15.5–25 Å"),
                    (names[0] + " Rw", f"{first['test_Rw_percent']:.2f}%"),
                    (names[1] + " Rw", f"{last['test_Rw_percent']:.2f}%"),
                ],
                note="只用短程区间拟合参数和振幅，在长程区间直接预测。实测与主模型的差值显示在下方。",
                files=[(names[0] + " 预测", f)],
            )
        for key, row in rows.items():
            path = d / key / "gr.csv"
            x, y = numeric(path).T
            ref = Pattern.read(EX / "total/reference" / (key + ".gr"))
            cfg = read(EX / "total" / (key + ".json"))
            spec = cfg["reduction"]
            self.entry(
                "gr-" + key,
                REFERENCE[key] + " · 约化",
                path,
                arrays=(x, ref.y, y),
                metric="相对 L₂",
                value=100 * row["gr"]["relative_l2"],
                tag="约化复核",
                labels=("PDFgetX 参考", "本引擎"),
                meta=[("Qmax", f"{spec['qmax']:g} Å⁻¹"), ("rpoly", f"{spec['rpoly']:g} Å")],
                signal="G(r) / 相对单位" if key == "au-dna" else "G(r) / Å⁻²",
                files=[("F(Q)", path.with_name("fq.csv")), ("S(Q)", path.with_name("sq.csv"))],
                note="直接对照参考文件给出的 G(r)，全程保留原振幅。纵轴下方的残差独立缩放。",
            )

        wdir = self.mac / "windows"
        sensitivity = read(wdir / "summary.json")["results"]
        for key in ("ni", "si-ni", "ceo2", "sapphire", "pt", "batio3"):
            matched = wdir / key / "structure/profile.csv"
            wrong = wdir / key / "rectangular-control/profile.csv"
            data = [row for row in sensitivity if row["sample"] == key]
            row = data[0]
            note = "同一条实测 G(r) 已加 Lorch 窗。主模型将同一响应作用于计算谱和导数，对照只把模型改为矩形截断。下面按相同顺序列出两种模型的 Uiso。"
            if key == "pt":
                note += " Pt 的矩形对照 Rw 略低，但位移参数也同时改变。"
            self.entry(
                "lorch-" + key,
                REFERENCE[key] + " · 窗函数",
                matched,
                tag="PDF 窗函数敏感性",
                labels=("实测", "匹配 Lorch 窗"),
                other=[("矩形对照", numeric(wrong)[:, 2])],
                files=[
                    ("位移参数表", wdir / "sensitivity.csv"),
                    ("对照参数", wrong.with_name("fit.json")),
                    ("对照谱线", wrong),
                    ("未加窗 F(Q)", wdir / key / "fq.csv"),
                ],
                meta=[
                    ("采样 Qmax", f"{row['Qmax_A_inverse']:.4f} Å⁻¹"),
                    ("矩形对照 Rw", f"{row['mismatch_Rw_percent']:.3f}%"),
                    ("直接积分相对 L₂", f"{row['direct_transform_L2']:.2e}"),
                ],
                detail=[
                    (
                        d["site"].split(".")[-2] + " · Uiso / Å²",
                        f"{d['matched_Uiso_A2']:.6f}  /  {d['mismatch_Uiso_A2']:.6f}",
                    )
                    for d in data
                ],
                extra_bounds=["对照 " + v for v in row["mismatch_bounds"].split("|") if v],
                note=note,
            )

    def pairs(self):
        self.group("局部结构", "X 射线与中子散射 · 切换体相、纳米颗粒、联合拟合和分子内结构。")
        d = self.mac / "series"
        summary = read(d / "summary.json")
        for w in sorted(summary["cdse_windows"], key=lambda v: abs(v["rmax_A"] - 40)):
            r = w["rmax_A"]
            f = d / ("cdse-3nm" if r == 40 else f"cdse-3nm-r{r:g}")
            self.entry(
                f"nano-{r:g}",
                f"CdSe · {r:g} Å 窗",
                f / "profile.csv",
                tag="纳米颗粒 PDF",
                note="先在 CdSe 体相上标定 Qdamp，再用相同条件估计纳米颗粒的球形包络直径。30–44.98 Å 三个长窗的结果相差约 0.0022 nm。短窗对上限更敏感。",
                meta=[
                    ("包络直径", f"{w['diameter_nm']:.4f} nm"),
                    ("Qmax", "14 Å⁻¹"),
                    ("Qdamp", f"{summary['calibrated_Qdamp_A_inverse']:.5f} Å⁻¹"),
                ],
                files=[("窗口对照", d / "cdse.csv")],
            )
        for k, label in [
            ("cdse-bulk", "CdSe · 体相"),
            ("ni-neutron", "Ni · 中子"),
            ("ni-xray", "Ni · X 射线"),
        ]:
            self.entry(
                k,
                label,
                d / k / "profile.csv",
                note="周期原子对求和并计入有限 Q 区间和仪器分辨率。每条曲线按本身的实验条件拟合。",
                tag="单组 PDF",
            )
        j = read(d / "ni-joint/fit.json")
        for k, text in [("neutron", "中子"), ("xray", "X 射线")]:
            self.entry(
                "joint-ni-" + k,
                "Ni 联合 · " + text,
                d / "ni-joint" / k / "profile.csv",
                value=j["datasets"][k]["Rw_percent"],
                meta=[
                    ("联合 Rw", f"{j['Rw_percent']:.4f}%"),
                    ("共享 δ₂", f"{j['parameters']['@Ni.delta2']:.4f} Å²"),
                ],
                note="两组数据各自的 Rw 平方等权求平均后开方。两次测量共享 δ₂，晶胞、热位移、幅度和仪器参数独立精修。",
                tag="联合 PDF",
                files=[("联合参数", d / "ni-joint/fit.json")],
            )
        for key, label in [("srtio3", "SrTiO₃"), ("gapo4", "GaPO₄"), ("sf6", "SF₆")]:
            f = d / key
            check = read(f / "analysis.json")
            if key != "sf6":
                self.entry(
                    "n-" + key,
                    label + " · 拟合",
                    f / "structure/profile.csv",
                    tag="中子 PDF",
                    note="从中子干涉信号出发，用数密度和平均相干散射长度平方约化后拟合。"
                    + (
                        "Ti 为六配位。"
                        if key == "srtio3"
                        else "Ga 与 P 都为四配位。Qdamp 和 δ₂ 的精修值到达设定界值。"
                    ),
                )
            lo, hi = check["compare_range_A"]
            self.entry(
                "t-" + key,
                label + " · 变换",
                f / "profile.csv",
                tag="RMCProfile 复核",
                metric="相对 L₂",
                value=100 * check["relative_l2"],
                labels=("参考 G", "本引擎"),
                window=[lo, hi],
                meta=[
                    ("评价区间", "1.5–25 Å"),
                    ("仅测量区间", f"{100 * check['measured_interval_only_l2']:.3f}%"),
                    ("低 Q 延拓", f"{100 * check['relative_l2']:.3f}%"),
                ],
                note="低 Q 常量延拓到零，比较输入参考 G(r) 与重建信号。参考曲线含零对概率区间。"
                + ("SF₆ 的主要差异集中在短程，3.2–25 Å 的相对误差为 0.079%。" if key == "sf6" else ""),
                files=[("变换记录", f / "analysis.json")],
            )
        m = self.mac / "molecular"
        for name, title in [("free", "三距离"), ("octahedral", "八面体")]:
            for low in (7, 5, 9, 11, 13):
                f = m / f"{name}-{low}"
                meta = read(f / "fit.json")
                self.entry(
                    f"{name}-{low}",
                    f"SF₆ · {title} · Q≥{low}",
                    f / "profile.csv",
                    axis="Q / Å⁻¹",
                    signal="F(Q) / Å⁻¹",
                    note="高 Q 区间拟合分子内 Debye 振荡。全谱保留低 Q 数据，拟合区间外权重为零。切换两个模型可检查八面体几何关系。",
                    tag="分子内散射",
                    window=meta["Q_range_A_inverse"],
                    meta=[(r["name"], f"{r['distance_A']:.4f} Å") for r in meta["pairs"]],
                    files=[("窗口对照", m / "windows.csv")],
                )

    def coupled(self):
        self.group(
            "Bragg 与 PDF",
            "300 K 镍 · X 射线衍射和中子 PDF 来自两次实验。选择共享参数后可查看拟合与留出区的谱线和残差。",
        )
        names = ("shared", "cell", "displacement", "separate")
        labels = ("共享 a 和 Uiso", "仅共享 a", "仅共享 Uiso", "分别拟合")
        views = [("unit", 12, mode) for mode in ("holdout", "bragg", "gr")]
        views += [
            (mode, k, "holdout")
            for mode in ("unit", "sigma")
            for k in (8, 10, 12, 15, 17)
            if not (mode == "unit" and k == 12)
        ]
        for weighting, upper, part in views:
            tag = f"{weighting}-{upper}"
            base = self.mac / "coupled" / tag
            data = [read(base / name / "fit.json") for name in names]
            hist = part == "bragg"
            test = part == "holdout"
            rel = "gr/holdout.csv" if test else part + "/profile.csv"
            files = [("三端参数与误差", self.root / "coupled.csv")]
            paths = [base / name / rel for name in names]
            tables = [numeric(path) for path in paths]
            masks = [(a[:, -2] > 0) for a in tables]
            arrays = [a[mask] for a, mask in zip(tables, masks)]
            x, y, f = arrays[0].T[:3]
            for a in arrays[1:]:
                np.testing.assert_allclose(a[:, :2], arrays[0][:, :2])
            values = [
                d["bragg"]["rwp_percent"] if hist else (d["gr"]["holdout"] if test else d["gr"])["Rw_percent"]
                for d in data
            ]
            text = "等权" if weighting == "unit" else "方差加权"
            title = f"留出 · {upper:g} Å · " + text if test else "X 射线粉末谱" if hist else "中子 PDF · 拟合"
            headline = (
                "Ni · 中子 PDF 留出预测"
                if test
                else "Ni · X 射线粉末拟合"
                if hist
                else "Ni · 中子 PDF 短程拟合"
            )
            detail = [
                ("训练范围", f"2θ 2.01–30.99° · r 1.5–{upper} Å"),
                ("留出范围", f"{upper + 0.5:g}–19.5 Å"),
                ("中子 PDF", f"Q 0.95–27 Å⁻¹ · {text}"),
                ("各模型晶格常数 / Å", "X 射线 · 中子 PDF"),
            ]
            for name, label, d, path in zip(names, labels, data, paths):
                detail.append(
                    (label, " · ".join(f"{d[s]['parameters']['cell.a']:.6f}" for s in ("bragg", "gr")))
                )
                files.extend([(label + " CSV", path), (label + " 参数", base / name / "fit.json")])
            note = "保持全部观测、起始结构和仪器模型相同。两条谱的归一化残差平方各占一半，比例独立求解。"
            if test:
                note += "只以短程段拟合中子 PDF，间隔 0.5 Å 后直接预测。两项都共享时，五个窗口的留出误差均降低，粉末 Rwp 同时升高。"
            elif hist:
                note += "晶格常数和各向同性位移均共享时，粉末 Rwp 从 2.691% 升至 2.992%，中子 PDF 的留出 Rw 从 9.904% 降至 9.274%。"
            else:
                note += "图中仅显示正权重区间。所有模型在相同的 1.5–19.5 Å 网格上计算 G(r)，12 Å 以外的点在拟合时权重为零。"
            record = self.entry(
                "ni-" + part + "-" + tag,
                title,
                paths[0],
                headline=headline,
                axis="2θ / °" if hist else "r / Å",
                signal="强度 / 原始单位" if hist else "G(r) / Å⁻²",
                tag=f"拟合至 {upper} Å · PDF {text} · {len(x):,} 点",
                metric="Rwp" if hist else "Rw",
                value=values[0],
                arrays=(x, y, f),
                labels=("实测", labels[0]),
                other=[(lab, a[:, 2]) for lab, a in zip(labels[1:], arrays[1:])],
                detail=detail,
                meta=[(l, f"{v:.3f}%") for l, v in zip(labels, values)],
                note=note,
            )
            record["controls"] = values
            record["points"] = len(x)
            record["files"] = [(l, self.link(p)) for l, p in files]
            record["bounds"] = [
                label + " · " + key for label, d in zip(labels, data) for key in d["at_bound"]
            ]

    def temperatures(self):
        self.group("变温 PDF", "LaMnO₃ · 选定温度后比较正交 Pbnm 和立方 Pm3̅m 两个模型。")
        d = self.mac / "series"
        report = read(d / "summary.json")
        rows = {(r["T_K"], r["model"]): r for r in report["temperature"]}
        for (temp, m), row in rows.items():
            if m != "Pbnm":
                continue
            full = d / f"lmo-Pbnm-{temp}K"
            control = d / f"lmo-Pm3m-{temp}K"
            other = rows[(temp, "Pm3m")]
            note = "标称温度取自文件名与运行标题。550 K 对应降温采集。所有 11 份文件的 temp 字段均为 308。图示为 1.5–19.5 Å 拟合所得的平均位点几何。"
            self.entry(
                f"lmo-{temp}",
                f"{temp} K" + (" · 降温" if temp == 550 else ""),
                full / "profile.csv",
                headline=f"LaMnO₃  ·  {temp} K",
                labels=("中子 PDF", "Pbnm"),
                tag="温度序列",
                files=[
                    ("温度表", d / "temperature.csv"),
                    ("反向起点", d / "reverse.csv"),
                    ("立方拟合", control / "profile.csv"),
                ],
                meta=[
                    ("立方模型 Rw", f"{other['Rw_percent']:.3f}%"),
                    ("Mn–O 极差", f"{row['Mn_O_spread_A']:.4f} Å"),
                    ("正交应变", f"{100 * row['orthorhombic_strain']:.3f}%"),
                ],
                other=[("Pm3̅m", numeric(control / "profile.csv")[:, 2])],
                note=note,
                detail=[
                    ("Mn–O / Å", " · ".join(f"{row[f'Mn_O_{i}_A']:.4f}" for i in range(1, 7))),
                    ("拟合参数", "Pbnm 17 项 · 立方 7 项"),
                    ("测量标签", "降温" if temp == 550 else "室温初始" if temp == 300 else "升温序列"),
                ],
                extra_bounds=(["立方模型 " + other["at_bound"]] if other["at_bound"] else []),
            )
        self.active["trend"] = [
            [t, r["Mn_O_spread_A"], r["Rw_percent"], rows[t, "Pm3m"]["Rw_percent"]]
            for (t, s), r in rows.items()
            if s == "Pbnm"
        ]

    def complementary(self):
        self.group("多谱与 TOF", "PbSO₄ 跨辐射验证、CeO₂ 飞行时间中子衍射。")
        d = self.mac / "cpd"
        joint = read(d / "joint/fit.json")
        for key, label in [("neutron", "中子"), ("xray", "X 射线")]:
            self.entry(
                "cpd-" + key,
                f"PbSO₄ 联合 · {label}",
                d / "joint" / key / "profile.csv",
                axis="2θ / °",
                signal="强度 / 原始单位",
                tag="联合 Rietveld 精修",
                note="两个直方图共用 14 个原子位置和 Uiso 变量。保留各自标定的晶胞和峰形，独立精修零点、比例与背景。",
                files=[("联合参数", d / "joint/fit.json")],
                meta=[("联合 Rwp", f"{joint['rwp_percent']:.3f}%"), ("联合点数", "6,319")],
            )
        for k, label in [("fixed", "固定结构"), ("uiso", "放开 Uiso"), ("free", "放开坐标")]:
            self.entry(
                "cpd-control-" + k,
                "PbSO₄ · " + label,
                d / ("neutron-" + k) / "profile.csv",
                axis="2θ / °",
                signal="强度 / 原始单位",
                tag="中子独立检查",
                note="用 X 射线单独解得到的结构为初值，比较不同的中子结构自由度。",
            )
        d = self.mac / "tof"
        stages = read(d / "analysis.json")["stages"]
        for k, label in [
            ("size_strain", "尺寸与应变"),
            ("size", "仅尺寸"),
            ("instrument_only", "仅仪器"),
            ("calibration", "标样标定"),
        ]:
            z = stages[k]
            meta = [("拟合点数", f"{z['points']:,}"), ("积分点", str(z["order"]))]
            if "apparent_domain" in z:
                meta.append(("相干畴", f"{z['apparent_domain']['median_nm']:.2f} nm"))
            self.entry(
                "tof-" + k,
                "CeO₂ · " + label,
                d / k / "profile.csv",
                axis="TOF / HRPD 原始时钟单位",
                signal="强度 / 原始单位",
                tag="飞行时间 · Pawley",
                meta=meta,
                note="用窄峰标样标定 TOF 关系和仪器展宽，再拟合宽峰样品。由拟合尺寸项计算 Scherrer 表观相干畴，形状因子 K = 0.90。",
            )

    def saxs(self):
        d = self.mac / "saxs"
        summary = read(d / "summary.json")
        fit = summary["interaction"]
        shared = fit["parameters"]
        self.group(
            "小角散射",
            f"Ludox 六个标称浓度 · {fit['points']:,} 点共用粒径分布。引入硬球相互作用后，联合 Rwp 从 {summary['power']['rwp_percent']:.2f}% 降至 {fit['rwp_percent']:.2f}%。",
        )
        for test in (False, True):
            for row in summary["samples"]:
                k = row["sample"]
                extension = "-train" if test else ""
                part = Path(k, "prediction" if test else "", "profile.csv")
                model = d / ("interaction" + extension) / part
                control = d / ("power" + extension) / part
                x, y, other = numeric(control).T[:3]
                np.testing.assert_allclose(numeric(model)[:, :2], np.column_stack((x, y)))
                require(np.all(numeric(model)[:, :3] > 0) and min(other) > 0, k)
                note = (
                    "每 25 点中留出连续 5 点，利用其余点共同精修各组参数。在留出点直接预测，两模型使用相同的幂律和常数背景形式。图中残差为实测值与硬球预测之差。"
                    if test
                    else "两模型均包含低 Q 幂律项和常数背景。硬球模型用 Percus–Yevick 结构因子描述相互作用。标称浓度来自样品标签，有效体积分数由结构因子拟合。残差轴给出原始强度差。"
                )
                args = [
                    (
                        "无相互作用 Rwp",
                        f"{row[('predicted' if test else 'joint') + '_power_Rwp_percent']:.2f}%",
                    ),
                    ("六组留出 Rwp", f"{summary['interaction-train']['held_out_Rwp_percent']:.2f}%"),
                ]
                if test:
                    params = summary["interaction-train"]["datasets"][k]["parameters"]
                    args.extend([("训练点", str(row["points"] - len(x))), ("预测点", str(len(x)))])
                else:
                    params = fit["datasets"][k]["parameters"]
                    args.extend(
                        [
                            ("共用中位半径", f"{shared['median_radius_A'] / 10:.3f} nm"),
                            ("单组中位半径", f"{row['interaction_radius_nm']:.3f} nm"),
                        ]
                    )
                self.entry(
                    ("saxs-test-" if test else "saxs-") + k,
                    f"Ludox · {row['nominal_percent']}%" + (" · 留出" if test else ""),
                    model,
                    axis="Q / Å⁻¹ · 对数",
                    signal="I(Q) · 对数",
                    log=True,
                    tag="留出 Q 区间预测" if test else "六组联合拟合",
                    labels=("实测", "硬球预测" if test else "硬球模型"),
                    other=[("无相互作用", other)],
                    metric="预测 Rwp" if test else "Rwp",
                    meta=args,
                    detail=[
                        ("有效硬球半径", f"{params['effective_hard_sphere_radius_A'] / 10:.3f} nm"),
                        ("有效体积分数", f"{params['effective_volume_fraction']:.4f}"),
                        ("ln R 标准差", f"{params['log_sigma']:.5f}"),
                    ],
                    files=[
                        ("浓度序列", d / "concentration.csv"),
                        ("对照曲线", control),
                        ("联合参数", d / ("interaction" + extension) / "fit.json"),
                    ],
                    note=note,
                )

        d = self.mac / "series"
        for k, label in [("hard-sphere", "相互作用"), ("dilute", "稀释球")]:
            f = d / ("ludox-" + k)
            stats = read(f / "fit.json")
            self.entry(
                "sas-" + k,
                "1% 单组 · " + label,
                f / "profile.csv",
                axis="Q / Å⁻¹ · 对数",
                signal="I(Q) · 对数",
                log=True,
                tag="小角散射",
                note="对比对数正态稀释球模型与含硬球相互作用、低 Q 幂律项的模型。残差轴使用原始强度差。",
                meta=[("中位半径", f"{stats['parameters']['median_radius_A'] / 10:.3f} nm")],
            )

    def reciprocal(self):
        self.group(
            "倒空间",
            "八组总散射数据的 S(Q) 和 F(Q)、三组中子干涉信号的 F(Q)，以及一个单分子 Debye 正演算例。",
        )

        def add(path, key, title, tag, note):
            v = _entry(path, self.root, self.root / "report.html")
            v.update(key=key, title=title, headline=title, tag=tag, note=note)
            for _, url in v["files"]:
                self.link(self.root / url)
            self.active["items"].append(v)

        for key, name in REFERENCE.items():
            d = self.mac / "reduction" / key
            for fn, label in (("sq", "S(Q)"), ("fq", "F(Q)")):
                add(
                    d / (fn + ".csv"),
                    fn + "-" + key,
                    name + " · " + label,
                    "总散射约化",
                    "由样品强度经背景与散射因子校正得到。F(Q) = Q [S(Q) − 1]，选定 Q 区间后进行正弦变换得到 G(r)。",
                )
        for key, label in (("srtio3", "SrTiO₃"), ("gapo4", "GaPO₄"), ("sf6", "SF₆")):
            add(
                self.mac / "series" / key / "fq.csv",
                "rmc-fq-" + key,
                label + " · F(Q)",
                "中子干涉信号",
                "由 RMCProfile 实验输入归一化。变换约定、低 Q 延拓与实空间对照见 PDF 视图。",
            )
        add(
            self.mac / "series/debye/intensity.csv",
            "debye",
            "3-氨基喹啉 · I(Q)",
            "单分子 Debye 正演",
            "从 XYZ 中的 19 个原子计算单分子相干 X 射线散射。原子对按元素组合分组，用径向矩和快速傅里叶变换求和。",
        )

    def matches(self):
        self.group("外部程序对测", "GSAS-II 5837 与 PDFfit2 1.6.0 · 下图使用 Mac CPU 已保存的原程序回算。")
        for mode, label in [("fixed", "固定峰形"), ("moving", "移动峰形")]:
            d = self.mac / "gsas" / mode
            v = read(d.parent / "summary.json")[mode]
            our = v["variants"]["cpu"]
            ref = numeric(d / "gsas_at_cpu.csv")[:, 2]
            self.entry(
                "gx-" + mode,
                "LaB₆ · " + label,
                d / "cpu/profile.csv",
                axis="2θ / °",
                signal="强度 / 原始单位",
                tag="GSAS-II",
                labels=("实测", "PowderCore"),
                other=[("GSAS-II 回算", ref)],
                files=[("GSAS-II 回算", d / "gsas_at_cpu.csv")],
                meta=[
                    ("原程序回算", f"{our['gsas_rwp_at_candidate_percent']:.6f}%"),
                    ("曲线相对 L₂", f"{our['gsas_vs_native_at_candidate']['relative_l2']:.2e}"),
                ],
                note=(
                    "固定峰位与峰形，导入 GSAS-II 的峰形算子并优化十个参数。"
                    if mode == "fixed"
                    else "17 个变量下 GSAS-II 单独精修未收敛。叠加曲线取原程序在新解上的回算。"
                ),
            )
        d = self.mac / "pdffit"
        for key, label in [("ni-pdffit", "Ni"), ("cdse-bulk", "CdSe"), ("lmo-Pbnm", "LaMnO₃")]:
            f = d / key / "reverse-cpu.csv"
            x, y, z, r = numeric(f).T
            v = read(d / "summary.json")["fits"][key]["variants"]["cpu"]
            self.entry(
                "ref-" + key,
                label + " · PDFfit2",
                f,
                arrays=(x, y, z),
                labels=("实测", "PowderCore"),
                tag="PDFfit2",
                value=v["fit"]["Rw_percent"],
                other=[("PDFfit2 回算", r)],
                files=[("独立精修", d / key / "pdffit2.csv")],
                meta=[("回算相对 L₂", f"{v['pdffit2_at_fitted_parameters']['relative_l2']:.2e}")],
                note="在相同参数下用 PDFfit2 重建 G(r)，另存两个程序分别优化后的曲线。这里使用 PDFfit2 的 Q 截断约定。",
            )

    def save(self, output):
        self.powder()
        self.total()
        self.pairs()
        self.coupled()
        self.coordinate_controls()
        self.temperatures()
        self.complementary()
        self.saxs()
        self.reciprocal()
        self.matches()
        items = [i for g in self.groups for i in g["items"]]
        require(len(items) == len({r["key"] for r in items}), "duplicate key")
        with (self.root / "references.csv").open() as src:
            refs = list(csv.DictReader(src))
        model = dict(
            groups=self.groups, tests=self.audit["tests"], totals=self.audit["totals"], references=refs
        )
        render(model, output, replace=True)
        print(
            len(items),
            "views,",
            len({url for it in items for label, url in it["files"]}),
            "source links,",
            output.stat().st_size,
            "bytes",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=EX.parent / "results")
    root = p.parse_args().root
    Explorer(root).save(root / "report.html")
