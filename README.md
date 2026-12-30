# Ariadne Powder

**English** · [简体中文](README.zh-CN.md)

[MIT license](LICENSE) · [Third-party notices](THIRD_PARTY.md) · [Data sources](examples/SOURCES.md)

Ariadne Powder uses the PowderCore engine to index powder patterns, solve crystal structures and refine them against measured diffraction data. It also converts one-dimensional total scattering intensities into the atomic pair distribution function G(r). You can fit G(r) with a crystal structure, a set of intramolecular distances or a mixture of phases. The CPU and CUDA backends use the same JSON inputs, physical units and output formats.

**[Download v0.1.1](https://github.com/Tongji-SESE-GuLab/Ariadne-Powder/releases/tag/v0.1.1)** · To explore the results, extract the [full experimental bundle](https://github.com/Tongji-SESE-GuLab/Ariadne-Powder/releases/download/v0.1.1/Ariadne-powder-0.1.1-lab.zip) and open `results/report.html` in your browser. The bundle includes measured data, electron-density and difference-density maps, source code and wheels for both platforms. After cloning the repository, you can build from source or download the wheel for your platform into `wheels/`.

The [offline report](results/report.html) has 135 interactive views. Drag across a pattern to zoom in, rotate molecules to inspect coordination, or use the coordinate comparison control to switch models and inspect difference curves. Keep the `results/` directory intact so that links to CIFs, parameter files and full-resolution profiles work.

- [Ten measured patterns from nine materials](docs/validation.md) · [Full-cell coordinate comparison](results/coordinates.csv) · [Water oxygen in lactose](results/report.html#check-water) · [Powder results](results/powder.csv) · [Repeat sucrose measurement](results/report.html#sucrose-8714) · [CPU and CUDA agreement](results/cross_backend.csv)
- [Algorithms, units and numerical methods](docs/algorithms.md) · [Data sources and structural priors](examples/SOURCES.md) · [Tests and comparisons with other programs](docs/reproduce.md)
- [Joint refinement of Ni diffraction and neutron PDF](results/report.html#ni-holdout-unit-12) · [Two-phase Si/Ni PDF](results/report.html#fit-si-ni) · [Long-range prediction for BaTiO₃](results/report.html#held-batio3) · [Solving cimetidine](results/report.html#cimetidine) · [Ludox concentration series](results/report.html#saxs-L30)

## 1. Installation

The Python package and command-line tool are both named `powdercore`. Use Python 3.10 or later. From the root of the repository or the extracted bundle, create a virtual environment. These commands work on macOS, Linux and WSL2.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Choose one installation method. Both wheels include the native CPU kernels, CUDA kernel sources and offline report templates. For a wheel installation, place the matching file in `wheels/`. Pip installs the Python dependencies for the selected extras.

| Platform | Installation command |
|---|---|
| Apple Silicon, CPython 3.13 | `python -m pip install --find-links wheels "powdercore[stereo]==0.1.1"` |
| Linux x86-64 or WSL2, glibc ≥ 2.38, CPython 3.12, NVIDIA GPU | `python -m pip install --find-links wheels "powdercore[cuda12,stereo]==0.1.1"` |
| CPU build from source | `python -m pip install ".[stereo]"` |
| CUDA 12 installation from source | `python -m pip install ".[cuda12,stereo]"` |

Source builds require a C++17 compiler. On Linux, use GCC with OpenMP. On macOS, install the Xcode Command Line Tools and run `brew install libomp`, or set `OMP_LIBDIR` to the directory containing `libomp.dylib`. For a single-threaded build, set `POWDERCORE_OPENMP=0` during installation and use `--threads 1` at runtime.

The `stereo` extra installs RDKit for stereochemistry and hydrogen placement. The CUDA backend uses the NVIDIA driver, CuPy and NVRTC. It compiles the kernels for your GPU on first use and caches them for subsequent runs.

```bash
python -m powdercore info --backend cpu --threads 6
# On an NVIDIA system, check the device, driver and CUDA runtime.
python -m powdercore info --backend cuda --threads 6
```

## 2. Run measured examples

```bash
# Solve jadarite from a measured pattern and inspect the Li residual peak and coordination.
python -m powdercore run examples/structure/jadarite.json -o work/jad --backend cpu --threads 6
python -m powdercore report work/jad -o work/jad.html

# Reduce sample and empty-container intensities, then fit the Si and Ni phases together.
python -m powdercore run examples/total/si-ni.json -o work/si-ni --backend cpu --threads 6
python -m powdercore report work/si-ni -o work/si-ni.html

# Refine cell and displacement parameters across two 300 K Ni experiments.
# Predict the neutron PDF over the interval held out from the fit.
python -m powdercore run examples/pdf/ni-bragg-pdf.json -o work/ni-pair --backend cpu --threads 6
python -m powdercore report work/ni-pair -o work/ni-pair.html

# Reuse the same configuration files on an NVIDIA GPU.
python -m powdercore run examples/total/si-ni.json -o work/si-ni-gpu --backend cuda --threads 6
python -m powdercore run examples/saxs/joint.json -o work/ludox-gpu --backend cuda --threads 6
```

Give `-o` a new path for each run to preserve earlier results. Paths to data, CIFs and instrument files are relative to the JSON configuration file. Exit code `0` indicates success, `1` an input or runtime error, and `2` a fit that did not converge or a search with no acceptable candidate. Inspect `converged`, `at_bound`, the refined parameters and residuals in `fit.json`. The `run.json` file records the backend and elapsed wall time.

| Goal or input | Example configuration | Key outputs |
|---|---|---|
| Screen systematic absences and candidate cells in a known crystal system | [Rutile](examples/symmetry/rutile.json) | `index.json` |
| Solve a flexible molecule using a known space group and molecular fragments | [Cimetidine](examples/structure/cimetidine.json), [lactose monohydrate](examples/structure/lactose.json) | `pawley.json`, `solution.json`, `final/refined.cif` |
| Use phase retrieval or special positions with a known composition | [Sucrose](examples/structure/sucrose.json), [PbSO₄](examples/structure/pbso4.json) | `final/profile.csv` and coordination checks |
| Simulate, decompose or refine a pattern for a known structure | [Simulation](examples/lab6-simulate.json), [Pawley](examples/lab6-pawley.json), [Le Bail](examples/lab6-lebail.json), [Rietveld](examples/lab6-moving.json) | Reflection tables, background, observed and calculated profiles |
| Refine X-ray and neutron patterns together | [PbSO₄](examples/cpd/joint.json) | Shared parameters and two independent histograms |
| Calibrate time-of-flight data and estimate size and strain | [CeO₂](examples/tof/ceo2.json) | `analysis.json` and results for each stage |
| Refine diffraction and PDF data for the same phase | [Ni powder diffraction and neutron PDF](examples/pdf/ni-bragg-pdf.json) | Separate residuals, shared parameters, two CIFs and predictions for held-out data |
| Reduce total scattering intensities measured against angle or Q | [Ni](examples/total/ni.json), [Si/Ni](examples/total/si-ni.json), [Au–DNA](examples/total/au-dna.json) | `sq.csv`, `fq.csv`, `gr.csv` and optional `structure/` results |
| Fit G(r) or a neutron interference function | [Joint Ni fit](examples/pdf/ni-joint.json), [CdSe](examples/pdf/cdse-3nm.json), [SrTiO₃](examples/pdf/srtio3.json) | Rw, individual phase contributions and CIFs |
| Fit intramolecular distances at high Q or simulate an isolated cluster | [SF₆](examples/pdf/sf6-free.json), [Debye](examples/debye.json) | Distances and peak widths or coherent I(Q) |
| Analyze particle sizes and interactions by small-angle X-ray scattering (SAXS) | [Dilute spheres](examples/ludox-dilute.json), [six concentrations](examples/saxs/joint.json) | Median radius, distribution width and effective volume fraction |

## 3. Analyze your own powder or PDF data

A powder pattern can contain two columns for 2θ and intensity, with an optional third column for the standard deviation σ. Two-column text files receive equal weights. Supported formats include XY, XYE, comma-separated text, Bruker RAW2 and RAW1.01, constant-step XDD, and GSAS FXY/FXYE, STD and ESD.

For files with multiple banks, specify `bank`. For GSAS angles, set `unit` to `deg` or `cdeg`. The horizontal axis must increase strictly and all supplied σ values must be positive. Use atom labels from the CIF to select variables for refinement. Check the wavelength, zero offset and instrumental peak widths before refining lattice and atomic parameters.

### Transform F(Q) or S(Q) into G(r)

For F(Q), save the following as `transform.json` next to your data. Supply two columns, Q in Å⁻¹ and F(Q). For S(Q), change `kind` to `sq`.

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

### Reduce and fit total scattering data

For one-dimensional I(Q) or I(2θ), use `pdf-reduce`. Specify the wavelength, atom counts for each element, empty-container scale, instrumental Q limit and transform cutoff. Add `fit` to a `pdf-reduce` or `pdf-transform` job to refine the structure directly. With `lorch`, the calculated profile and its derivatives use the same window as the data. See the [Ni window comparison](results/report.html#lorch-ni).

For an existing G(r), use `pdf-fit`. Keep the Q range, r range and weights fixed when comparing models. Phase amplitudes describe scattering contributions. Converting them to mass fractions requires calibration for scattering contrast and phase composition.

### Refine powder diffraction and PDF data together

Use `bragg-pdf` for an angular diffraction pattern and G(r). Define shared structural parameters in the top-level `variables` section. Put independent parameters in `bragg.variables` and `gr.variables`.

Set the calculation grid with `gr.range`, the fitted interval with `gr.fit_range` and an optional prediction interval with `gr.holdout`. The two datasets are normalized separately before their contributions are combined using `weight`. The Ni example fits the neutron PDF up to 12 Å and uses the same amplitude to predict 12.5–19.5 Å. See the [comparison across windows and weights](results/coupled.csv).

### Check powder structure solutions

Each configuration records its space group, molecular fragments or site assignments, and coordination constraints. The nine public samples test structure solution under those conditions. The [validation report](docs/validation.md) compares coordinates with independent references, evaluates predictions on held-out data and checks profiles recalculated by the reference programs.

## 4. License and attribution

The original Ariadne Powder and PowderCore code is available under the [MIT License](LICENSE). When using experimental data or reference structures, cite the providers and original publications in the [sample inventory](examples/SOURCES.md). See the [third-party notices](THIRD_PARTY.md) for the terms covering bundled code and runtimes.

The GSAS-II tutorial and test data come with the [original project license](examples/GSAS-II-LICENSE.txt), which requires the following acknowledgment.

> This product includes software produced by UChicago Argonne, LLC under Contract No. DE-AC02-06CH11357 with the Department of Energy.
