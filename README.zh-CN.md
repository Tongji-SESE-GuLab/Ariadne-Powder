# Ariadne Powder

[English](README.md) · **简体中文**

[MIT 开源许可](LICENSE) · [第三方声明](THIRD_PARTY.md) · [数据来源](examples/SOURCES.md)

Ariadne Powder 使用 PowderCore 引擎从粉末峰位搜索晶胞、求解晶体结构，也能从一维总散射强度得到原子对分布函数 G(r)，再用晶体模型、分子内距离或多相模型拟合。CPU 和 CUDA 共用 JSON 输入、物理单位和输出格式。

**[下载 v0.1.1](https://github.com/Tongji-SESE-GuLab/Ariadne-Powder/releases/tag/v0.1.1)** · 查看全部结果时，下载并解压 [完整实验包](https://github.com/Tongji-SESE-GuLab/Ariadne-Powder/releases/download/v0.1.1/Ariadne-powder-0.1.1-lab.zip)，在浏览器中打开 `results/report.html`。包内含电子密度与差值密度数组、实测数据、源码及两个平台的 wheel。用 Git 克隆后可直接从源码编译，或将发布页中匹配平台的 wheel 下载到 `wheels/` 目录。

[离线实测报告](results/report.html)包含 135 个视图，可拖选谱段、旋转分子和查看配位。点击“坐标对照”可切换原子模型并检查差值谱。要打开对应 CIF、参数文件和全精度谱线，请保留整个结果目录。

- [九种材料的十条实测谱](docs/validation.md) · [全晶胞坐标核对](results/coordinates.csv) · [乳糖水氧替换](results/report.html#check-water) · [粉末明细](results/powder.csv) · [蔗糖复测](results/report.html#sucrose-8714) · [CPU 与 CUDA 差异](results/cross_backend.csv)
- [算法、单位和数值实现](docs/algorithms.md) · [数据来源和先验](examples/SOURCES.md) · [运行测试及独立对测](docs/reproduce.md)
- [Ni 粉末与中子 PDF 联合精修](results/report.html#ni-holdout-unit-12) · [Si / Ni 两相 PDF](results/report.html#fit-si-ni) · [BaTiO₃ 长程预测](results/report.html#held-batio3) · [西咪替丁解结构](results/report.html#cimetidine) · [Ludox 浓度系列](results/report.html#saxs-L30)

## 1　安装

Python 包名和命令行名称均为 `powdercore`。使用 Python 3.10 及以上版本，在源码或完整实验包的根目录创建独立虚拟环境。以下命令适用于 macOS、Linux 和 WSL2。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

选择与本机相符的一条安装路径。完整实验包中两个 wheel 都包含原生 CPU 核、CUDA 核源码和离线报告模板。将所需的 wheel 放在 `wheels/` 目录后，pip 会按所选的扩展项安装 Python 依赖。

| 环境 | 安装命令 |
|---|---|
| Apple Silicon，CPython 3.13 | `python -m pip install --find-links wheels "powdercore[stereo]==0.1.1"` |
| Linux x86-64 或 WSL2，glibc ≥ 2.38，CPython 3.12，NVIDIA | `python -m pip install --find-links wheels "powdercore[cuda12,stereo]==0.1.1"` |
| 从源码编译 CPU 版 | `python -m pip install ".[stereo]"` |
| 从源码安装 CUDA 12 版 | `python -m pip install ".[cuda12,stereo]"` |

源码编译需要 C++17。Linux 使用带 OpenMP 的 GCC，macOS 使用 Xcode 命令行工具并安装 `brew install libomp`，也可通过 `OMP_LIBDIR` 指向含 `libomp.dylib` 的目录。无 OpenMP 时可用 `POWDERCORE_OPENMP=0` 编译单线程版，运行时指定 `--threads 1`。立体化学和补氢例子用到 RDKit，安装项为 `stereo`。CUDA 版使用 NVIDIA 驱动、CuPy 和 NVRTC，第一次使用时编译并缓存本机设备代码。

```bash
python -m powdercore info --backend cpu --threads 6
# 在 NVIDIA 机器上确认设备型号、驱动和 CUDA 运行时
python -m powdercore info --backend cuda --threads 6
```

## 2　直接运行实测样品

```bash
# 从实测粉末解出贾达尔石，检查 Li 残差峰与配位
python -m powdercore run examples/structure/jadarite.json -o work/jad --backend cpu --threads 6
python -m powdercore report work/jad -o work/jad.html

# 从实测总散射强度和空容器曲线约化，并联合拟合 Si 和 Ni
python -m powdercore run examples/total/si-ni.json -o work/si-ni --backend cpu --threads 6
python -m powdercore report work/si-ni -o work/si-ni.html

# 由两次 300 K 镍实验联合拟合晶胞和位移，预测留出的中子 PDF
python -m powdercore run examples/pdf/ni-bragg-pdf.json -o work/ni-pair --backend cpu --threads 6
python -m powdercore report work/ni-pair -o work/ni-pair.html

# NVIDIA 工作站，用同一份配置在 GPU 上执行
python -m powdercore run examples/total/si-ni.json -o work/si-ni-gpu --backend cuda --threads 6
python -m powdercore run examples/saxs/joint.json -o work/ludox-gpu --backend cuda --threads 6
```

`-o` 使用新路径，程序会保留先前结果。JSON 中的数据、CIF 和仪器路径相对配置文件。命令返回 0 表示执行成功，1 表示输入或运行错误，2 表示未收敛或没有可接受候选。精修结果查看 `fit.json` 的 `converged`、`at_bound`、参数与残差，`run.json` 记录后端和墙钟时间。

| 你有的数据或目标 | 建议复制的配置 | 重点输出 |
|---|---|---|
| 已知晶系，先筛消光与候选晶胞 | [金红石](examples/symmetry/rutile.json) | `index.json` |
| 已知空间群、分子片段，解柔性有机物 | [西咪替丁](examples/structure/cimetidine.json)、[乳糖一水合物](examples/structure/lactose.json) | `pawley.json`、`solution.json`、`final/refined.cif` |
| 确定化学组成，用相位恢复或特殊位置 | [蔗糖](examples/structure/sucrose.json)、[PbSO₄](examples/structure/pbso4.json) | `final/profile.csv` 与配位检查 |
| 已知结构，正演、分解或精修 | [模拟](examples/lab6-simulate.json)、[Pawley](examples/lab6-pawley.json)、[Le Bail](examples/lab6-lebail.json)、[Rietveld](examples/lab6-moving.json) | 反射表、背景、观测与计算谱 |
| X 射线与中子联合精修 | [PbSO₄](examples/cpd/joint.json) | 共用参数与两个独立直方图 |
| TOF 标定、尺寸与应变 | [CeO₂](examples/tof/ceo2.json) | `analysis.json` 与各阶段结果 |
| 同一物相的粉末衍射和 PDF 共同精修 | [Ni 粉末与中子 PDF](examples/pdf/ni-bragg-pdf.json) | 两侧独立残差、共享参数、两套 CIF 和留出预测 |
| 角度或 Q 上的总散射强度 | [Ni](examples/total/ni.json)、[Si / Ni](examples/total/si-ni.json)、[Au–DNA](examples/total/au-dna.json) | `sq.csv`、`fq.csv`、`gr.csv`，可接 `structure/` |
| 已有 G(r) 或中子干涉信号 | [Ni 联合](examples/pdf/ni-joint.json)、[CdSe](examples/pdf/cdse-3nm.json)、[SrTiO₃](examples/pdf/srtio3.json) | Rw、分相曲线和 CIF |
| 高 Q 分子内距离或孤立原子团 | [SF₆](examples/pdf/sf6-free.json)、[Debye](examples/debye.json) | 距离与峰宽或相干 I(Q) |
| SAXS 粒径与粒间相互作用 | [稀释球](examples/ludox-dilute.json)、[六浓度联合](examples/saxs/joint.json) | 中位半径、分布宽度和有效体积分数 |

## 3　换成自己的粉末谱或 PDF

粉末谱可提供两列 2θ、强度，或第三列标准差 σ。两列文本按等权处理。支持 XY、XYE、逗号分隔、Bruker RAW2 和 RAW1.01、定步长 XDD、GSAS FXY/FXYE、STD 和 ESD。多段文件显式给出 `bank`，GSAS 角度用 `unit` 指明 `deg` 或 `cdeg`。横轴严格递增，提供的 σ 应为正。粉末精修从 CIF 的原子标签指定可动变量，先确认波长、零点及仪器峰宽，再放开晶胞和原子参数。

### 从 F(Q) 或 S(Q) 得到 G(r)

已有 F(Q) 时可以把下列内容保存为与数据同目录的 `transform.json`。两列输入依次为 Q 和 F(Q)，Q 的单位为 Å⁻¹。输入 S(Q) 时将 `kind` 改为 `sq`。

```json
{
  "task": "pdf-transform",
  "data": "measured.fq",
  "kind": "fq",
  "range": [0.8, 25.0],
  "r_grid": [0.0, 40.0, 4001],
  "transform": {"window": "lorch"}
}
```

```bash
python -m powdercore run transform.json -o work/transform --backend cpu
python -m powdercore report work/transform -o work/transform.html
```

### 约化和拟合总散射数据

`pdf-reduce` 面向一维 I(Q) 或 I(2θ)，需填写与实验相符的波长、元素原子数、空容器比例、仪器上限和变换截止。在 `pdf-reduce` 或 `pdf-transform` 中附加 `fit` 即可直接精修。选择 `lorch` 时，计算谱和导数自动匹配实验窗函数，见 [Ni 窗函数对照](results/report.html#lorch-ni)。已有 G(r) 可直接用 `pdf-fit`。比较模型时保持 Q 窗、r 窗和权重一致。分相振幅表示散射贡献，定量质量分数需要相应散射对比和相组成标定。

### 联合精修粉末谱和 PDF

同时有角度谱与 G(r) 时，用 `bragg-pdf`。顶层 `variables` 写两侧共享的结构参数，`bragg.variables` 和 `gr.variables` 写各自独立的仪器或结构参数。`gr.range` 定义计算网格，`gr.fit_range` 选取参与精修的 r 段，`gr.holdout` 可另指定待预测段。两类实验各自归一化后按 `weight` 合并。示例将中子 PDF 拟合到 12 Å，以同一振幅预测 12.5–19.5 Å，见[按窗口和权重比较](results/coupled.csv)。

### 核查粉末解结构结果

结构求解配置写明了空间群、片段或位点与配位先验。九个公开样品用于检验这些条件下的解结构能力。查看独立坐标偏差、不同模型留出预测和原程序回算，见[实测核验](docs/validation.md)。

## 4　开源与引用

Ariadne Powder 和 PowderCore 引擎的自研代码采用 [MIT](LICENSE) 许可证。使用示例数据和参考结构时，请按[样品清单](examples/SOURCES.md)引用数据提供者与原始论文。第三方代码及运行库的许可见[第三方声明](THIRD_PARTY.md)。

随示例提供的 GSAS-II 教程与测试数据采用[原项目声明](examples/GSAS-II-LICENSE.txt)，其中要求保留以下致谢。

> This product includes software produced by UChicago Argonne, LLC under Contract No. DE-AC02-06CH11357 with the Department of Energy.
