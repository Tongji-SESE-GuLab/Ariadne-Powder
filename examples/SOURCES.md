# 数据出处、输入与独立对照

项目保留公开的一维谱、仪器文件、初始模型、任务 JSON 和独立参考。单位、裁剪区间、化学先验以各 JSON 为准。结果目录里的 `input.json` 是本次运行配置的副本，重跑时使用本目录中有配套数据的配置。以下链接指向原始发布者。

## 粉末结构求解

| 样品 | 实测输入和区间，2θ / ° | 求解提供的信息 | 数据来源 |
|---|---|---|---|
| 3-氨基喹啉 | `structure/Quinoli.gda`，7.5–36.94 | P2₁2₁2₁，19 原子刚性 XYZ，BNL-I 仪器 | [GSAS-II 分子定位教程](https://advancedphotonsource.github.io/GSAS-II-tutorials/MCsimanneal/data/) |
| α-乳糖一水合物 | `structure/x3lactos.xye`，3–26.875 | P2₁，乳糖非氢 XYZ、4 个扭转角、晶格水及手性，BNL-II 仪器 | [同组数据](https://advancedphotonsource.github.io/GSAS-II-tutorials/MCsimanneal/data/) |
| 贾达尔石 | `structure/11bmb_6231.fxye`，2–24 | P2₁/c，13 个 Si、Na、O、B 位点的元素顺序，Li 的四配位及组成 | [APS 11-BM](https://advancedphotonsource.github.io/GSAS-II-tutorials/FitPeaks/data/) |
| 蔗糖 | `structure/11bmb_8716.fxye`，1.5–23.55 | P2₁，11 O 与 12 C 的元素顺序、糖分子图与手性 | [APS 11-BM](https://advancedphotonsource.github.io/GSAS-II-tutorials/FitPeaks/data/) |
| 蔗糖复测 | `repeat/11bmb_8714.fxye`，1.5–23.55 | 与 8716 相同的配置和种子，换用该次扫描与对应 PRM | [APS 11-BM](https://advancedphotonsource.github.io/GSAS-II-tutorials/FitPeaks/data/) |
| PbSO₄ | `structure/Pbso4.raw`，15–100 | Pnam，镜面 Pb、SO₄ 四面体与配位 | Durham，`data/pbso4-indexing` |
| Y₂O₃ | `structure/d5_00450.RAW`，10–145 | Ia3̅，Y 固定特殊位点与一个自由内部坐标，O 一般位置 | Durham，`data/pawley` |
| 金红石 | `d5_05005.RAW`，10–90 | P4₂/mnm，Ti 固定特殊位点及 O 坐标等式 | Durham，`data/rutile` |
| 芳香族棒状分子 | [d8_00796.raw](https://topas.webspace.durham.ac.uk/wp-content/uploads/sites/261/2021/08/d8_00796.raw)，7–40 | Pna2₁，C₁₈H₁₇NO₂，孤立构象，3 个扭转角 | Durham 有机结构教程 |
| 西咪替丁 | [cime.xdd](https://topas.webspace.durham.ac.uk/wp-content/uploads/sites/261/2021/08/cime.xdd)，8.01–84.99 | P2₁/a，C₁₀H₁₆N₆S，孤立构象，8 个扭转角 | Durham 有机结构教程 |

[Durham TOPAS Academic 教程包](https://topas.webspace.durham.ac.uk/wp-content/uploads/sites/261/2021/08/ta_tutorials.zip)中的数据位于 `ta_tutorials/data/`，另有[数据压缩包](https://topas.webspace.durham.ac.uk/wp-content/uploads/sites/261/2021/08/data.zip)。本项目使用其中实测数据和结构参考。两条 APS 蔗糖谱均标为 100 K，样品标签分别为 sucrose #1 和 sucrose 10X，单步曝光分别为 0.20 和 0.05 s，波长均为 0.413259 Å。两条谱来自同一实验站和校准，样品标签也随曝光改变。

[片段生成脚本](../benchmarks/molecules.py)以 SMILES、ETKDGv3、随机种子 743、64 个构象和 MMFF94 构建棒状分子与西咪替丁的孤立构象，存为 XYZ。化学身份可对照 PubChem 的 [3-氨基喹啉](https://pubchem.ncbi.nlm.nih.gov/compound/11375)、[α-乳糖](https://pubchem.ncbi.nlm.nih.gov/compound/84571)、[蔗糖](https://pubchem.ncbi.nlm.nih.gov/compound/5988)和[西咪替丁](https://pubchem.ncbi.nlm.nih.gov/compound/2756)。西咪替丁使用 JSON 中的氰基胍互变异构体。

独立对照在求解写出 CIF 后读入。[rod_solve_02.inp](https://topas.webspace.durham.ac.uk/wp-content/uploads/sites/261/2021/08/rod_solve_02.inp)、[cime-decompose.inp](https://topas.webspace.durham.ac.uk/wp-content/uploads/sites/261/2021/08/cime-decompose.inp)中的非氢原子坐标分别整理在 `validation/rod.csv` 与 `validation/cimetidine.csv`。金红石对照为 Durham 的 `rutile.cif`，硫酸铅对照为 `cpd/PbSO4-Wyckoff.cif`。蔗糖两次解之间的匹配单列为复测结果。

### 解后核查使用的 COD 结构

下列原始 CIF 来自 [Crystallography Open Database](https://www.crystallography.net/cod/) 的 IUCr 期刊记录，保留作者、文章、采集条件和结构字段。每行的本地文件对应同号 COD 条目。两种糖有多份记录，按单晶优先指定主对照，并保留另一份记录。参考只在写出待测终解之后用于比较。

| 样品与方法 | 本地 CIF | COD 条目 | 原始论文 |
|---|---|---|---|
| 3-氨基喹啉，200 K 单晶 | [2236168](validation/cod/2236168.cif) | [COD](https://www.crystallography.net/cod/2236168.html) | Islor 等，Acta Cryst. E 68, o3155 (2012)，[DOI](https://doi.org/10.1107/S1600536812042626) |
| α-乳糖一水合物，150 K 单晶 | [2206486](validation/cod/2206486.cif) | [COD](https://www.crystallography.net/cod/2206486.html) | Smith 等，Acta Cryst. E 61, o2499–o2501 (2005)，[DOI](https://doi.org/10.1107/S1600536805021367) |
| 乳糖一水合物，298 K 混合粉末 | [2300456](validation/cod/2300456.cif) | [COD](https://www.crystallography.net/cod/2300456.html) | Schreyer 等，J. Appl. Cryst. 47, 659–667 (2014)，[DOI](https://doi.org/10.1107/S1600576714003379) |
| 贾达尔石，298 K 实验室粉末 | [2102838](validation/cod/2102838.cif) | [COD](https://www.crystallography.net/cod/2102838.html) | Whitfield 等，Acta Cryst. B 63, 396–401 (2007)，[DOI](https://doi.org/10.1107/S0108768107010130) |
| 蔗糖，298 K 单晶 | [2300557](validation/cod/2300557.cif) | [COD](https://www.crystallography.net/cod/2300557.html) | Dmitrienko 与 Bushmarinov，J. Appl. Cryst. 48 (2015)，[DOI](https://doi.org/10.1107/S1600576715018233) |
| 蔗糖，293.1 K 伪单晶 | [2300264](validation/cod/2300264.cif) | [COD](https://www.crystallography.net/cod/2300264.html) | Kimura 等，J. Appl. Cryst. 43, 151–153 (2010)，[DOI](https://doi.org/10.1107/S0021889809048006) |
| Y₂O₃，295 K LNLS 同步辐射粉末 | [1513300](validation/cod/1513300.cif) | [COD](https://www.crystallography.net/cod/1513300.html) | Ferreira 等，J. Synchrotron Rad. 13, 46–53，[DOI](https://doi.org/10.1107/S0909049505039208) |

晶胞和坐标比较使用元素身份、分数坐标、占位和各条目指定的空间群设置。Y₂O₃ 的离子类型按元素 Y 和 O 配对。乳糖第二参考的晶胞角为 74.0609°，映射到实测晶胞时同时变换晶轴和分数坐标。各套糖类坐标对同一条实测谱的影响见[结构与水氧对照](../docs/validation.md)。

## 仪器标样、跨辐射与飞行时间

- [APS 11-BM LaB₆ SRM 660a](https://advancedphotonsource.github.io/GSAS-II-tutorials/FitPeaks/data/) 原始文件为 `raw/11bmb_3844.fxye` 与 `.prm`。[转换脚本](../benchmarks/prepare_lab6.py)将百分之一度转为度，保留 4–27.5° 的 47,001 个点与原始 σ，并核对 `lab6.xye`、`aps.instprm`。
- [GSAS-II 测试数据](https://github.com/AdvancedPhotonSource/GSAS-II/tree/c6e6ff4/tests/testinp)中的 CPD Rietveld round robin PbSO₄ 常波长中子、X 射线、仪器与 Wyckoff 结构保存在 `cpd/`。`from-xray.cif` 是本项目先由 X 射线求得的起点。匹配 XRA 和 Bruker 扫描的结果在 [summary.json](../results/macos/cpd/summary.json)。
- [Durham 教程包](https://topas.webspace.durham.ac.uk/wp-content/uploads/sites/261/2021/08/ta_tutorials.zip)的 ISIS HRPD CeO₂ 数据为 `data/tof/sh1.xye` 与 `br1.xye`。保留原始时钟单位和打包行。窄峰标样晶胞 a = 5.4103 Å，标定后固定仪器系数处理宽峰样品。
- `zsm5.cif` 来自 [IZA-SC Database of Zeolite Structures](https://www.iza-structure.org/databases/)。文件头引用 van Koningsveld、Jansen、van Bekkum，Zeolites 10, 235–242 (1990)。用于 MFI 大晶胞结构因子的逐原子复振幅核验。

## 总散射、PDF 与 SAXS

| 本地材料 | 来源与处理 |
|---|---|
| `Ni-neutron.gr`、`Ni-xray.gr` | [GSAS-II PDFfit-I](https://advancedphotonsource.github.io/GSAS-II-tutorials/PDFfit-I/data/)，分别拟合并共享 δ₂ 做联合拟合 |
| `pdf/*K.gr`、`LaMnO3-*.cif` | [PDFfit-II](https://advancedphotonsource.github.io/GSAS-II-tutorials/PDFfit-II/data/) 和 [PDFfit-III](https://advancedphotonsource.github.io/GSAS-II-tutorials/PDFfit-III/data/)，采用文件名和运行标题标称温度，保留原始头部 |
| `pdf/CdSe-*.gr` | [PDFfit-IV](https://advancedphotonsource.github.io/GSAS-II-tutorials/PDFfit-IV/data/)，纤锌矿型晶体初值，体相与 3 nm 标签颗粒分别处理 |
| `pdf/sf6_190k*` | [RMCProfile-I](https://advancedphotonsource.github.io/GSAS-II-tutorials/RMCProfile-I/data/)，190 K 中子干涉与实空间参考。高 Q 另作 SF₆ 分子内拟合 |
| `pdf/srtio3_*` | [RMCProfile-II](https://advancedphotonsource.github.io/GSAS-II-tutorials/RMCProfile-II/data/)，SrTiO₃ 5 K，参考起点见 SRTIO3_5K.EXP |
| `pdf/gapo4_*` | [RMCProfile-III](https://advancedphotonsource.github.io/GSAS-II-tutorials/RMCProfile-III/data/)，GaPO₄ 的 600 μA·h 中子干涉与参考实空间曲线，结构模型来自同组 EXP |
| `ludox.dat`、`saxs/*.dat` | [SAseqref](https://advancedphotonsource.github.io/GSAS-II-tutorials/SAseqref/data/)，1% 对应 S49_Ludox6_1pct，另有 S47、S42、S41、S40、S35 共六种标称浓度 |

[DiffPy PDFgetX 示例包](https://www.diffpy.org/doc/pdfgetx/2.4.0/pdfgetxn3-examples.zip)中的 Ni、CeO₂、Pt、BaTiO₃、Si90Ni10、n-Sapphire、Menthol 和 Au_DNA_NPA 构成 `total/` 八组独立约化对照。保留 CHI 或 DAT 一维输入、Kapton 或空毛细管背景、Au–DNA 单粒子形状因子和 `reference/` 的 G(r)、可用的 F(Q)。参数按参考头部抄录。参考头部标记 diffpy.pdfgetx 2.0.0，Au–DNA 为 2.0.0.post113。Si90Ni10 使用头部指定的 Si 0.95、Ni 0.05 原子比。[Au–DNA 实验论文](https://doi.org/10.1038/nature06560)与 [PDFgetX 软件说明](https://www.diffpy.org/products/pdfgetx.html)提供实验和处理背景。

[镍的 Bragg 与 PDF 联合精修](pdf/ni-bragg-pdf.json)用上述 DiffPy 示例中的 `total/ni300mesh_300k_nor_1-5.chi` 作为 X 射线角度谱。文件头标明五次曝光累加和监视器归一化，波长取自配套参考头部。直接使用观测强度，九项背景表达平滑贡献。中子数据来自 GSAS-II PDFfit-I 的 `Ni-neutron.gr`，头部记录 GPPD、run 32423、300 K 和 Q 范围 0.95–27 Å⁻¹。两份数据来自独立实验，示例检验同相、同温下共用结构参数的假设。

数值程序与开放数据分别记录来源。随轮子附带的第三方许可见 [PocketFFT](../src/powdercore/POCKETFFT_LICENSE.txt) 和 [运行库声明](../src/powdercore/licenses/)。
