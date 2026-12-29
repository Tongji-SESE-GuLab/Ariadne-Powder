# 复现计算与独立程序对测

[安装与单个样品](../README.md) · [样品出处和先验](../examples/SOURCES.md) · [数值核验与计时口径](validation.md) · [物理模型](algorithms.md)

以下命令在解包后的项目根目录运行，使用 Bash 或 Zsh。完整实验包包含 `results/` 和 `wheels/`，源码发行包包含重算所需的公开数据、配置、代码和测试。单个计算使用新目录。下面把新结果写到 `work/`，保留交付时的原始记录。

## 1　准备环境

按[安装步骤](../README.md)创建并激活虚拟环境。验证需要 pytest、ASE 和 RDKit。已从本地 wheel 安装时可以运行 `python -m pip install "pytest>=8" "ase>=3.23" "rdkit>=2024.3"`。从源码安装可选以下一条。

```bash
python -m pip install ".[validation]"
# 或者在有 NVIDIA 驱动的 Linux / WSL2 中
python -m pip install ".[validation,cuda12]"
```

设置独立的 BLAS 线程数，避免多层线程池竞争。基准脚本和命令行另行指定原生 CPU 线程数。

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
mkdir -p work
python -m powdercore info --backend cpu --threads 6
python -m pytest -q
```

默认测试只跑 CPU。加 `--cuda` 会同时检查 CPU 与真实 NVIDIA 设备，首次运行会编译 CUDA 核函数。GSAS-II 与全套粉末求解使用下文的显式选项。用于本次运行的主要版本如下。

| 项目 | Apple Silicon | x86-64 工作站 |
|---|---|---|
| Python | 3.13.14 | 3.12.3 |
| NumPy，SciPy | 2.6.0，1.18.1 | 2.2.6，1.16.3 |
| Gemmi，periodictable | 0.7.5，2.1.0 | 0.7.5，2.1.0 |
| RDKit，pytest | 2026.9.3，9.2.0 | 2026.9.3，9.2.0 |
| 原生编译 | Apple Clang，OpenMP，pybind11 3.1.0 | GCC，OpenMP，pybind11 3.1.0 |
| CUDA | CPU | CuPy 14.2.0，运行时 12.9，计算能力 8.6 |

## 2　重做粉末、总散射与 SAXS 实验

先从 APS 原始的百分之一度角度轴重建 LaB₆ 校准谱。该脚本还核对仪器参数、47,001 个观测值和标准差。

```bash
python benchmarks/prepare_lab6.py -o work/lab6.xye
```

按下列变量选择主机和后端。在 Mac 上使用默认两行。在工作站上将 `machine` 改为 `workstation`，先使用 `backend=cpu`，再使用 `backend=cuda`。每次从变量赋值开始执行整个代码块。各子任务也可独立运行。

```bash
machine=macos
backend=cpu
base="work/$machine"
suffix=""
if [ "$machine" = workstation ]
then
    suffix="-$backend"
fi
python benchmarks/challenges.py --backend "$backend" --threads 6 -o "$base/structures$suffix"
python -m powdercore run examples/repeat/sucrose.json --backend "$backend" --threads 6 -o "$base/repeat$suffix/8714"
python benchmarks/symmetry.py --backend "$backend" --threads 6 --reference "$base/structures$suffix" -o "$base/symmetry$suffix"
python benchmarks/artifacts.py "$base/structures$suffix"

python benchmarks/total_scattering.py --backend "$backend" --threads 6 -o "$base/reduction$suffix"
python benchmarks/windows.py --backend "$backend" --threads 6 -o "$base/windows$suffix"
python benchmarks/coupled.py --backend "$backend" --threads 6 -o "$base/coupled$suffix"
python benchmarks/pdf_series.py --backend "$backend" --threads 6 -o "$base/series$suffix"
python benchmarks/molecular.py --backend "$backend" --threads 6 -o "$base/molecular$suffix"
python benchmarks/complementary.py --backend "$backend" --threads 6 -o "$base/cpd$suffix"
python -m powdercore run examples/tof/ceo2.json --backend "$backend" --threads 6 -o "$base/tof$suffix"
python benchmarks/saxs_series.py --backend "$backend" --threads 6 -o "$base/saxs$suffix"
```

| 要验证的结论 | 重算路径与检查方法 |
|---|---|
| 粉末解结构 | `structures*/summary.json` 记录九种材料各自的组成、配位、残差和失败原因。单独重算柔性分子可在 challenges.py 后加 `--cases cimetidine rod lactose`，改用新目录 |
| 晶胞及空间群筛查 | `symmetry*/summary.json` 在搜索完成后读取已解结构作评分，检查 Niggli 约化度量与等价消光群 |
| 蔗糖复测 | `repeat*/8714/final/` 对应短曝光，长曝光在 `structures*/sucrose/final/`。总核验时做双向移用和位点匹配 |
| 从强度求 G(r) | `reduction*/summary.json` 的 `gr.relative_l2` 给出 PDFgetX 原振幅对照。两相和四方模型的 `controls` 给出留出 Rw |
| 粉末与 PDF 跨实验检验 | `coupled*/comparison.csv` 比较四种共享方式、五个训练上限和两种 PDF 权重，`unit-12/shared/gr/holdout.csv` 对应示例的 701 点预测 |
| 窗函数 | `windows*/sensitivity.csv` 给出直接积分误差与匹配、错配时的 Uiso |
| PDF 结构和粒径 | `series*/cdse.csv` 比较五个 r 上限，`temperature.csv` 和 `reverse.csv` 比较变温精修及初值方向 |
| 多谱与散射 | `molecular*/windows.csv`、`cpd*/summary.json`、`tof*/analysis.json` 和 `saxs*/concentration.csv` 分别记录分子内几何、联合精修、标定与浓度系列 |

## 3　GSAS-II 的对照和回算

使用 [GSAS-II 源码和安装说明](https://github.com/AdvancedPhotonSource/GSAS-II)，本次版本 5837，Mac 记录修订号 `c6e6ff4`。配置与当前 Python 匹配的 GSAS-II 二进制扩展及 `GSASII/inputs/` 数据目录。`GSASII_ROOT` 指向包含 `GSASII/GSASIIscriptable.py` 的目录。以下两组 GPX 用同一台仪器和同一份实测谱生成，B 位点初始 x 分别为 0.22 和 0.28。

```bash
export GSASII_ROOT="/path/to/GSAS-II"
export MPLCONFIGDIR="$PWD/work/mpl"
python benchmarks/gsas_driver.py -o work/gpx-fixed --start-x 0.22
python -m powdercore run work/gpx-fixed/job.json --trusted-gpx --backend cpu --threads 6 -o work/check-fixed
python benchmarks/gsas_driver.py -o work/gpx-moving --moving --start-x 0.28
python -m powdercore run work/gpx-moving/job.json --trusted-gpx --backend cpu --threads 6 -o work/check-moving
```

GPX 采用 Python pickle 序列化，`--trusted-gpx` 用于上述自建工程或来源可信的工程。查看输出 `gsas_check.json` 和 `gsas_check.csv`。表格依次为 2θ、实测、PowderCore、GSAS-II 在同一终值的回算、权重、回算减 PowderCore。原程序独立精修的收敛状态另见对测脚本输出。

```bash
# Mac
OMP_NUM_THREADS=1 python benchmarks/gsas_compare.py -o work/macos/gsas --threads 4 --repeat 7
# NVIDIA 工作站
OMP_NUM_THREADS=1 python benchmarks/gsas_compare.py -o work/workstation/gsas --threads 6 --repeat 7 --cuda
```

计时脚本为每次原程序精修克隆相同初值，并将候选终值代回原程序。查看 `summary.json` 的 `reference.converged`、`reference.rwp_samples_percent`、`variants` 和 `prepare`。峰形可动的 17 参数基准中，GSAS-II 迭代到上限。汇总表将该任务的两列加速比留空。

## 4　PDFfit2 对照

在 Python 3.12 或 3.13 环境按 [DiffPy 安装说明](https://github.com/diffpy/diffpy.pdffit2)装入 `diffpy.pdffit2=1.6.0`、`diffpy.structure` 以及配套的 GSL 运行库。使用 conda-forge 时可在安装本项目前用 `conda create -n pdfcheck -c conda-forge python=3.12 diffpy.pdffit2=1.6.0 gsl pip` 建立环境，激活后按第 1 节安装本项目。

```bash
# Mac
OMP_NUM_THREADS=4 python benchmarks/pdf_reference.py -o work/macos/pdffit --threads 4 --repeat 5 --scans 3
# NVIDIA 工作站
OMP_NUM_THREADS=6 python benchmarks/pdf_reference.py -o work/workstation/pdffit --threads 6 --repeat 5 --scans 3 --cuda
```

脚本先将晶体展开到 P1，统一散射长度、Q 截断和 r 网格，核对六个相同参数的正演。再分别优化 Ni、CdSe 和 LaMnO₃，最后把 PowderCore 终值代回 PDFfit2。查看 `reverse-*.csv` 和 `summary.json`。另存的 256 组颗粒直径和 Qdamp 网格分数只对比固定原子对模型的批量扫描。

## 5　TOPAS 结构交换与计时入口

[TOPAS 接口](../src/powdercore/topas.py)的数值结构块可与 CIF 双向转换，示例为各向同性位移、简单位点标签和相名。结构相编号从 0 开始。导入时读取数值参数，忽略注释，拒绝需要执行表达式的位点记录。导出结构块可插入具备实验设置的 INP。

```bash
mkdir -p work
python -m powdercore topas-export examples/lab6.cif -o work/lab6.inp
python -m powdercore topas-import work/lab6.inp --phase 0 -o work/lab6-return.cif
python -m powdercore run examples/lab6-fixed.json --backend cpu -o work/lab6-fit --threads 6
```

已有 TOPAS 导出谱时，保存为空白分隔的三列 `X Yobs Ycalc` 或四列 `X Yobs Ycalc Ydiff`，Ydiff 为实测减计算。核对轴、观测、波长、零点、背景、变量、初值、权重与截止条件。比较使用原始网格和振幅，对两条曲线用同一个任务的权重重算 Rwp。

```bash
python -m powdercore topas-compare --profile exported.xy --config examples/lab6-fixed.json --fit work/lab6-fit
```

具备授权的 TC 程序时，将可信工程 `trusted.inp` 配置为每轮在当前目录读入 `lab6.xye` 并导出 `result.xy`。每个附加数据文件再给一个 `--file`，文件名应唯一。

```bash
python -m powdercore topas-benchmark --exe /path/to/TC.exe --inp trusted.inp \
  --file examples/lab6.xye --profile result.xy --config examples/lab6-fixed.json \
  --fit work/lab6-fit --repeats 7 -o work/topas
```

每一轮从新目录的输入副本开始，保存 `tc.log`、输出文件和 `comparison.json`。外部计时包含进程启动、读取和输出。当前软件测试用 [TC 协议替身](../tests/test_jobs.py)核对目录隔离、列格式和数值解析。TOPAS 计时留待授权工程运行后填入。

## 6　测试、归档及安装验证

本次带 GSAS-II 的完整测试使用已保存的九种结构结果。要重新做九次搜索，运行前取消 `POWDERCORE_CHALLENGES`。工作站路径中的 `{backend}` 由测试用例替换为 cpu 和 cuda。重新生成结果时把下列路径里的 `results/` 换成 `work/`。

```bash
# Mac
POWDERCORE_CHALLENGES=results/macos/structures python -m pytest -q --gsas --real-challenges --work-threads 6
# 工作站
POWDERCORE_CHALLENGES='results/workstation/structures-{backend}' python -m pytest -q --gsas --real-challenges --cuda --work-threads 6
```

完整包可在一台 CPU 机器上重读全部结果，使用 ASE 和 Gemmi 独立展开结构，并从最终 CIF 重新计算粉末全谱。以下两条命令将更新 `results/` 中的汇总 CSV、`audit.json`、蔗糖迁移预测、外部坐标核查、糖类回算及 `report.html`，建议在解包副本中执行。若改用 `--root work`，需先合并上述两台机器的全部实验目录，并将各自完整测试的标准输出存为 `work/macos/tests/pytest.log` 和 `work/workstation/tests/pytest.log`。

```bash
python benchmarks/audit.py --root results
python benchmarks/report.py --root results
```

若只需核查粉末坐标，以下两条命令可单独运行。第一条读取三端共 30 个终解和外部对照，写出 [coordinates.csv](../results/coordinates.csv)、[逐原子偏差](../results/coordinate_detail.json)与[变换自检](../results/coordinate_transforms.json)。第二条使用 Mac 归档的三条糖类谱和上述映射，在本机 CPU 上回算 21 条固定结构曲线，保存[拟合记录](../results/coordinate_controls/summary.json)和逐点 CSV。两步都已包含在总核验中。

```bash
python benchmarks/coordinate_audit.py --root results
python benchmarks/sugar_controls.py --root results
```

对新实验生成个人报告可直接使用 `python -m powdercore report work/lab6-fit -o work/lab6.html`。上面的总报告按本次公开样品和对照设计，个人报告按新结果目录实际存在的曲线和文件生成。

若要核查 wheel，在一个新的虚拟环境按 [README](../README.md) 选择本地安装包。使用隔离导入，确认 `powdercore` 来自该环境的 site-packages，再与存档的五组实测结果比较。

```bash
python -I benchmarks/installed.py --host macos --backend cpu -o work/installed-mac
python -I benchmarks/installed.py --host workstation --backend cpu -o work/installed-cpu
python -I benchmarks/installed.py --host workstation --backend cuda -o work/installed-cuda
```
