// RFFT/R2C arrays have one representative for frequencies away from l=0.
// Sparse modulus projection only visits nonzero experimental amplitudes.
using CArray=py::array_t<cd,py::array::c_style>;
static void flip_density(py::array_t<double,py::array::c_style> values,double lo,double hi) {
    require(lo>0. && hi>lo && values.writeable(),"invalid charge flipping threshold or map");
    auto *x=values.mutable_data();
    auto n=values.size();
    py::gil_scoped_release unlocked;
    #pragma omp parallel for simd schedule(static) num_threads(cpu_count) if(n>65536)
    for(py::ssize_t i=0;i<n;i++){
        double u=x[i];
        x[i]=(u>=lo && u<=hi)?u:-u;
    }
}
static void flip_step(const CArray &transform,CArray field,const I &index,const D &target,
                      D amps,CArray previous,bool measure) {
    check(index,{-1});
    const int m=int(index.size());
    check(target,{m});
    require(field.ndim()==2 && transform.ndim()==2 && field.shape(1)==transform.shape(1)
        && field.shape(0)==transform.shape(0) && field.writeable(),"invalid Fourier field");
    const int b=int(field.shape(0));
    const auto n=field.shape(1);
    require(amps.ndim()==2 && amps.shape(0)==b && amps.shape(1)==m && amps.writeable()
        && previous.ndim()==2 && previous.shape(0)==b && previous.shape(1)==m
        && previous.writeable(),"invalid compact amplitudes");
    auto *ids=index.data();
    for(int i=0;i<m;i++)require(ids[i]>=0 && ids[i]<n && (!i || ids[i]>ids[i-1]),"invalid FFT index");
    const auto *z=transform.data();
    auto *f=field.mutable_data(),*old=previous.mutable_data();
    auto *values=amps.mutable_data();
    const auto *a=target.data();
    py::gil_scoped_release unlocked;
    #pragma omp parallel for schedule(static) num_threads(cpu_count) if(b*m>8000)
    for(int j=0;j<b;j++){
        for(int i=0;i<m;i++){
            auto k=j*n+ids[i];
            double x=z[k].real(),y=z[k].imag(),r=std::sqrt(x*x+y*y);
            if(measure){
                old[j*m+i]=f[k];
                values[j*m+i]=r;
            }
            double t=a[i]/std::max(1.e-20,r);
            f[k]=cd(x*t,y*t);
        }
    }
}


// Execute independent Fourier trajectories on separate cores. The complex
// half-spectrum is private to each worker. Only selected reflections survive
// a modulus projection and only the best phase set leaves the parallel region.
static py::tuple flip_cycles(const D &initial,const I &index,const D &target,const D &weight,
        double norm,double lo,double hi,int cycles) {
    check(initial,{-1,-1,-1,-1});check(index,{-1});
    const int batch=int(initial.shape(0)),m=int(index.size());
    const size_t a=initial.shape(1),b=initial.shape(2),c=initial.shape(3),h=c/2+1;
    require(batch>0 && initial.size()<=30000000 && a>0 && b>0 && c>=2 && m>0 &&
        cycles>0 && cycles<=50000 && hi>lo && lo>0. && norm>0.,"invalid charge-flipping trajectory");
    const size_t n=a*b*c,nf=a*b*h;
    check(target,{m});check(weight,{m});
    const auto *ids=index.data();
    const double *x=initial.data(), *t=target.data(), *w=weight.data();
    for(int j=0;j<m;j++)require(ids[j]>=0 && size_t(ids[j])<nf && (j==0 || ids[j-1]<ids[j]) &&
               t[j]>0. && w[j]>0.,"invalid trajectory reflection");
    CArray best({batch,m});D errors(batch);I at(batch);
    double *err=errors.mutable_data();int *step=at.mutable_data();
    cd *output=best.mutable_data();
    const pocketfft::shape_t shape{a,b,c},axes{0,1,2};
    const pocketfft::stride_t rs{ptrdiff_t(8*b*c),ptrdiff_t(8*c),8},cs{ptrdiff_t(16*b*h),ptrdiff_t(16*h),16};
    {
        py::gil_scoped_release unlock;
        const int workers=std::min(cpu_count,batch);
        #pragma omp parallel num_threads(workers) if(workers>1)
        {
            vector<double> rho(n),amps(m);
            vector<cd> field(nf),tmp(nf);
            #pragma omp for schedule(static)
            for(int row=0;row<batch;row++) {
                err[row]=1.e300;step[row]=0;
                cd *win=output+size_t(row)*m;
                pocketfft::r2c(shape,rs,cs,axes,true,x+size_t(row)*n,tmp.data(),1.);
                for(int pass=0;pass<=cycles;pass++){
                    const bool measure=pass>0 && (pass%5==0 || pass==cycles);
                    if(measure){
                        double total=0.;
                        for(int j=0;j<m;j++){
                            amps[j]=std::sqrt(std::norm(tmp[ids[j]]));
                            total+=w[j]*amps[j];
                        }
                        double scale=norm/std::max(1.e-20,total),error=0.;
                        for(int j=0;j<m;j++)error+=w[j]*std::abs(amps[j]*scale-t[j]);
                        error/=norm;
                        if(error<err[row]){
                            err[row]=error;step[row]=pass;
                            for(int j=0;j<m;j++)win[j]=field[ids[j]];
                        }
                    }
                    if(pass==cycles)break;
                    for(int j=0;j<m;j++){
                        const cd v=tmp[ids[j]];
                        const double abs_v=measure?amps[j]:std::sqrt(std::norm(v));
                        field[ids[j]]=v*(t[j]/std::max(1.e-20,abs_v));
                    }
                    pocketfft::c2r(shape,cs,rs,axes,false,field.data(),rho.data(),1./n);
                    #pragma omp simd
                    for(size_t i=0;i<n;i++) {
                        double u=rho[i];
                        rho[i]=(u>=lo && u<=hi)?u:-u;
                    }
                    pocketfft::r2c(shape,rs,cs,axes,true,rho.data(),tmp.data(),1.);
                }
            }
        }
    }
    return py::make_tuple(best,errors,at);
}
