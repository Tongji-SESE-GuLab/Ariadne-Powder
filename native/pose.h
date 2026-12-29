#include "../src/powdercore/pose_kernel.h"
static D orient(const D& base,const D& axis,const I& mask,const D& inv,const D& values,int solvent) {
    check(base,{-1,3});check(axis,{-1,6});check(inv,{3,3});
    int n=int(base.shape(0)),m=int(axis.shape(0));
    require(solvent>=0 && solvent<n && n<100000 && m<1000,"invalid fragment size");
    check(mask,{m,n});check(values,{-1,6+m+3*solvent});
    int count=int(values.shape(0));
    D output({count,n,3});
    auto *q=output.mutable_data();
    auto *v=values.data(),*x=base.data(),*a=axis.data(),*b=inv.data();
    auto *r=mask.data();
    py::gil_scoped_release unlock;
    #pragma omp parallel for num_threads(cpu_count) if(count*n>5000) schedule(static)
    for(int c=0;c<count;c++) {
        for(int i=0;i<n;i++)
            orient_atom(i,x,a,r,b,v+size_t(c)*(6+m+3*solvent),n,m,solvent,q+(size_t(c)*n+i)*3);
    }
    return output;
}

static D dock_scores(const D& base,const D& axis,const I& mask,const D& inv,const D& orth,
        const D& values,const D& volume,const I& active,const I& pairs,double min_d2){
    check(base,{-1,3});check(axis,{-1,6});check(inv,{3,3});check(orth,{3,3});
    const int n=int(base.shape(0)),m=int(axis.shape(0));
    require(n>1 && n<=256 && m>=1 && m<=128 && min_d2>=0 && std::isfinite(min_d2),"invalid docking dimensions");
    check(mask,{m,n});check(values,{-1,6+m});check(active,{n});check(pairs,{-1,2});
    require(volume.ndim()==3 && volume.size()>0 && volume.size()<=30000000,"invalid density grid");
    const int count=int(values.shape(0)),np=int(pairs.shape(0));
    const int a=int(volume.shape(0)),b=int(volume.shape(1)),c=int(volume.shape(2));
    const int *act=active.data(), *p=pairs.data(), *r=mask.data();
    for(int j=0;j<2*np;j++) require(p[j]>=0 && p[j]<n && act[p[j]],"invalid contact index");
    D out(count);
    auto *dest=out.mutable_data();
    const double *v=values.data(),*x=base.data(),*u=axis.data(),*f=inv.data(),*o=orth.data(),*map=volume.data();
    py::gil_scoped_release unlock;
    #pragma omp parallel for num_threads(cpu_count) if(count*n>2000) schedule(static)
    for(int j=0;j<count;j++){
        double xyz[3*256],z=0.;
        for(int i=0;i<n;i++)if(act[i]){
            orient_atom(i,x,u,r,f,v+size_t(j)*(6+m),n,m,0,xyz+3*i);
            z+=map_sample(map,xyz+3*i,a,b,c);
        }
        for(int k=0;k<np;k++)z-=clash_cost(xyz+3*p[2*k],xyz+3*p[2*k+1],o,min_d2);
        dest[j]=z;
    }
    return out;
}
