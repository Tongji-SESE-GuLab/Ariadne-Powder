#include "../src/powdercore/tof_kernel.h"
static D tof_rows(const D &x,const D &w,const D &spec,const D &nodes) {
    check(x,{-1});
    check(w,{x.size()});
    check(spec,{-1,5});
    check(nodes,{-1,2});
    require(x.size()>=2 && spec.shape(0)>0 && spec.shape(0)<65536 &&
            x.size()<2147483647/(6*spec.shape(0)) && nodes.shape(0)>4 && nodes.shape(0)<4096,
            "invalid TOF bank");
    const int n=int(x.size()), m=int(spec.shape(0)), order=int(nodes.shape(0)-4);
    const double *xx=x.data(), *ww=w.data(), *p=spec.data(), *u=nodes.data();
    for(int j=0;j<m;++j) {
        const double *z=p+5*j;
        require(z[1]>0. && z[2]>=0. && z[2]<=1. && z[3]>0. && z[4]>0.,"invalid TOF shape");
    }
    D bank({6,m,n});
    double *out=bank.mutable_data();
    py::gil_scoped_release unlock;
    #pragma omp parallel for num_threads(cpu_count) if(m*n>3000) schedule(dynamic,1)
    for(int j=0;j<m;++j) {
        for(int i=0;i<n;++i) tof_point(xx[i],ww[i],p+5*j,u,order,m*n,out+j*n+i);
    }
    return bank;
}
