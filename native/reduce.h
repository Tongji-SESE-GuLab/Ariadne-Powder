// Regularize a stack of detector frames on the same Q axis. Empty cell
// scattering, self-scattering and the interpolation stencil are invariant.
static py::tuple normalize_frames(const D &frames,const I &indices,const D &coef){
    check(indices,{-1});
    check(frames,{-1,-1});
    const auto n=indices.size(), nx=frames.shape(1), nf=frames.shape(0);
    check(coef,{4,n});
    require(n>=2 && nx>=2 && nf>=1,"empty scattering frame");
    const int* j=indices.data();
    for(py::ssize_t i=0;i<n;++i) require(j[i]>=0 && j[i]<nx-1,"invalid Q stencil");
    D out({nf,n}),scales(nf);
    const double *f=frames.data(),*mix=coef.data(),*target=mix+3*n;
    double *result=out.mutable_data(),*sc=scales.mutable_data();
    {
        py::gil_scoped_release unlock;
        #pragma omp parallel for if(nf*n>32000) num_threads(cpu_count) schedule(static)
        for(py::ssize_t b=0;b<nf;++b){
            const double *x=f+nx*b;
            double *y=result+n*b;
            double cross=0.,power=0.;
            #pragma omp simd reduction(+:cross,power)
            for(py::ssize_t i=0;i<n;++i) {
                const double p=x[j[i]]*mix[i]+x[j[i]+1]*mix[i+n]-mix[2*n+i];
                y[i]=p;
                cross+=p*target[i];
                power+=p*p;
            }
            double scale=power>0?cross/power:0.;
            sc[b]=scale;
            for(py::ssize_t i=0;i<n;++i) y[i]=y[i]*scale-target[i];
        }
    }
    return py::make_tuple(out,scales);
}

