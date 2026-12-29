#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <type_traits>
#include <array>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>
namespace py = pybind11;
using std::vector;
using std::array;
using std::size_t;
using cd = std::complex<double>;
template<class T> using Arr = py::array_t<T,py::array::c_style | py::array::forcecast>;
using D = Arr<double>;
using I = Arr<int>;
constexpr double pi = 3.1415926535897932384626433832795;
constexpr double rad = pi/180.;
constexpr double tau = 2*pi;
constexpr double biso = 8*pi*pi;
static void require(bool value, const char* why) {
    if (!value) throw std::invalid_argument(why);
}
template<class T> static void check(const Arr<T>& a, std::initializer_list<py::ssize_t> shape) {
    require(a.ndim()==static_cast<py::ssize_t>(shape.size()),"unexpected array dimension");
    int i=0;
    for (auto s: shape) {
        require(s<0 || a.shape(i)==s,"inconsistent array shape");
        ++i;
    }
    if constexpr (std::is_floating_point<T>::value) {
        const T *ptr=a.data();
        unsigned invalid=0;
        #pragma omp simd reduction(|:invalid)
        for(py::ssize_t j=0;j<a.size();++j)invalid|=!std::isfinite(ptr[j]);
        require(!invalid,"non-finite array element");
    }
}
#ifdef _OPENMP
extern "C" int omp_get_max_threads();
extern "C" int omp_get_thread_num();
static int cpu_count=std::min(omp_get_max_threads(),8);
#else
static int cpu_count=1;
#endif
#include "../src/powdercore/small_lm.h"
#include "bragg.h"
#include "index.h"
#include "pose.h"
#include "lm.h"
#include "pair.h"
#define POCKETFFT_CACHE_SIZE 16
#include "pdf_fit.h"
#include "flip.h"
#include "factors.h"
#include "profiles.h"
#include "scattering.h"
#include "reduce.h"
#include "moving.h"
#include "tof.h"
PYBIND11_MODULE(_native,m) {
    m.def("num_threads",[](){return cpu_count;});
    m.def("set_threads",[](int n){
        require(n>0 && n<=1024,"thread count out of range");
#ifndef _OPENMP
        require(n==1,"rebuild with OpenMP for multiple CPU threads");
#endif
        cpu_count=n;
    });
    m.def("flip_cycles",&flip_cycles);
    m.def("flip_density",&flip_density,py::arg("values").noconvert(),py::arg("lo"),py::arg("hi"));
    m.def("flip_step",&flip_step,py::arg("transform").noconvert(),py::arg("field").noconvert(),
          py::arg("index"),py::arg("target"),py::arg("amps").noconvert(),py::arg("previous").noconvert(),py::arg("measure"));
    m.def("moving_cpu",&moving_cpu);
    m.def("tof_rows",&tof_rows);
    m.def("bragg",&bragg);
    m.def("pair_density",&pair_density);
    m.def("orient",&orient);
    m.def("dock_scores",&dock_scores);
    m.def("index_metrics",&index_metrics);
    m.def("normalize_frames",&normalize_frames);
    register_band(m);
    register_factors(m);
    register_profiles(m);
    register_scattering(m);
}
