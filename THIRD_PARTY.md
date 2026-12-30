# Third-party notices

Ariadne powder uses the PowderCore engine. Its contributors release the original Python, C++ and CUDA code, tests,
benchmark scripts and report interface under the [MIT License](LICENSE).
The following components and scientific records retain their original notices.

## Numerical code and packaged runtimes

| Component | Location and terms |
|---|---|
| [PocketFFT](https://gitlab.mpcdf.mpg.de/mtr/pocketfft) | The header in `native/vendor/` carries its copyright and BSD terms. The [full notice](src/powdercore/POCKETFFT_LICENSE.txt) accompanies the binaries. |
| LLVM OpenMP and libc++ | The macOS wheel includes libomp and libc++ under Apache 2.0 with LLVM exceptions. See the [OpenMP](src/powdercore/licenses/LLVM-OpenMP.txt) and [libc++](src/powdercore/licenses/LLVM-libcxx.txt) notices. |
| GNU OpenMP | The Linux wheel includes libgomp. See [GCC notices and GCC Runtime Library Exception](src/powdercore/licenses/GCC-libgomp.txt), [GPLv3](src/powdercore/licenses/GPL-3.txt) and [GCC sources](https://gcc.gnu.org/releases.html). |

The installed Python package also provides the PocketFFT notice in
`powdercore/POCKETFFT_LICENSE.txt` and the runtime notices in `powdercore/licenses/`.

## Experimental data and crystallographic references

The [data inventory](examples/SOURCES.md) maps each specimen to its source,
scientific reference and processing steps. Cite those sources when using the
measurements and reference structures. The source terms govern reuse of each dataset.

- [APS GSAS-II tutorials](https://github.com/AdvancedPhotonSource/GSAS-II-tutorials)
  and [GSAS-II test inputs](https://github.com/AdvancedPhotonSource/GSAS-II/tree/c6e6ff4/tests/testinp)
  supply experimental data, instrument descriptions and reference structures.
  See the [GSAS-II open source license](examples/GSAS-II-LICENSE.txt).
  PowderCore contributors document the LaB₆ axis conversion and scan selection
  in [prepare_lab6.py](benchmarks/prepare_lab6.py).
- The [Durham TOPAS Academic tutorials](https://topas.webspace.durham.ac.uk/)
  supply the listed powder measurements and crystallographic reference values.
  The TOPAS comparison interface uses a separately installed executable.
- The [DiffPy PDFgetX examples](https://www.diffpy.org/doc/pdfgetx/2.4.0/pdfgetxn3-examples.zip)
  supply total-scattering measurements, backgrounds and reference curves.
  The reduction code in PowderCore implements the analysis independently.
- The [Crystallography Open Database](https://www.crystallography.net/cod/)
  publishes its data under CC0. The COD identifiers and original papers appear
  in the data inventory.
- The [IZA Structure Commission database](https://www.iza-structure.org/databases/)
  supplies the calcined ZSM-5 reference. The CIF preserves its attribution
  to H. van Koningsveld, J. C. Jansen and H. van Bekkum, Zeolites 10, 235–242 (1990).

## GSAS-II acknowledgment

“This product includes software produced by UChicago Argonne, LLC under Contract No. DE-AC02-06CH11357 with the Department of Energy.”
