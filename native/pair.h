#include "../src/powdercore/pair_kernel.h"
static D pair_density(const D &record,const D &meta,const D &step,int n,double dr) {
    check(step,{-1});
    require(step.size()<=PAIR_K && n>1 && n<=2000000 && dr>0.,"invalid PDF dimensions");
    const int k=int(step.size()),width=1+4*(k+1);
    check(record,{-1,width});check(meta,{k+1,PAIR_WIDTH});
    require(record.shape(0)>0 && record.shape(0)<10000000,"invalid pair count");
    int m=int(record.shape(0));
    const size_t size=size_t(k+1)*n;
    const int threads=std::max(1,std::min({cpu_count,m/64,int(32000000/size)}));
    D output({k+1,n});
    double *out=output.mutable_data();
    auto *v=step.data(),*mdata=meta.data(),*pairs=record.data();
    int bad=0;
    {
        py::gil_scoped_release unlock;
        vector<double> partial(threads*size,0.);
        #pragma omp parallel num_threads(threads) if(threads>1) reduction(max:bad)
        {
            int thread=0;
#ifdef _OPENMP
            thread=omp_get_thread_num();
#endif
            double *y=partial.data()+thread*size;
            vector<double> d1(n),d2(n);
            #pragma omp for schedule(static)
            for(int j=0;j<m;j++) {
                Shell s;
                if(!setup_pair(s,pairs+size_t(j)*width,mdata,v,k,n,dr)){bad=1;continue;}
                if(s.first>=s.end)continue;
                if(!k){
                    for(int i=s.first;i<s.end;i++){
                        const double t=((i+1.)*dr-s.center)*s.inv;
                        y[i]+=s.area*std::exp(-.5*t*t);
                    }
                    continue;
                }
                for(int i=s.first;i<s.end;i++) {
                    const double t=((i+1.)*dr-s.center)*s.inv;
                    const double a=s.area*std::exp(-.5*t*t);
                    y[i]+=a; d1[i]=a*t*s.inv;d2[i]=a*(t*t-1.);
                }
                for(int h=0;h<k;h++) {
                    auto *u=y+(h+1)*n;
                    const double a=s.dc[h],b=s.dl[h];
                    if(a==0. && b==0.)continue;
                    for(int i=s.first;i<s.end;++i) u[i]+=a*d1[i]+b*d2[i];
                }
            }
        }
        std::copy_n(partial.data(),size,out);
        for(int j=1;j<threads;j++) for(size_t i=0;i<size;++i) out[i]+=partial[j*size+i];
        for(int i=0;i<n;i++) finish_pair(i,n,k,dr,mdata,out);
    }
    require(!bad,"nonphysical pair distance or width");
    return output;
}

