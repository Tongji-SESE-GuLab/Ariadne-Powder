#include "../src/powdercore/bragg_kernel.h"
static py::tuple bragg(const I &h,const D &mult,const D &table,const I &id,const D &state,
                       const D &direction,const D &metric,const D &instr) {
    check(h,{3,-1});check(id,{-1});check(table,{-1,10});check(metric,{-1,7});
    require(metric.shape(0)>=1 && metric.shape(0)<=17 && h.shape(1)<10000000 && id.size()<10000000,
            "compact Bragg model exceeds capacity");
    int n=int(h.shape(1)),no=int(id.size()),k=int(metric.shape(0))-1;
    check(mult,{n});check(state,{no,5});check(direction,{k,no,5});check(instr,{k+1,10});
    for(int i=0;i<no;++i) require(id.data()[i]>=0 && id.data()[i]<table.shape(0),"bad site index");
    D peaks({3,n}),a({k+1,n}),shape({k,3,n});
    {
        py::gil_scoped_release unlock;
        #pragma omp parallel for if(double(n)*no>80000) num_threads(cpu_count) schedule(static)
        for(int i=0;i<n;i++) bragg_one(i,n,no,k,h.data(),mult.data(),table.data(),id.data(),
                    state.data(),direction.data(),metric.data(),instr.data(),
                    peaks.mutable_data(),a.mutable_data(),shape.mutable_data());
    }
    return py::make_tuple(peaks,a,shape);
}
