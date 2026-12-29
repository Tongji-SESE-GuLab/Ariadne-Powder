static inline double stable_sinc(double x) {
    const double z=x*x;
    return z<1e-6 ? 1.+z*(-1./6.+z*(1./120.-z/5040.)) : std::sin(x)/x;
}
static inline double sphere(double x) {
    const double z=x*x;
    if(z<.01) return 1.+z*(-.1+z*(1./280.+z*(-1./15120.+z/1330560.)));
    return 3.*(std::sin(x)-x*std::cos(x))/(z*x);
}
static D sphere_matrix(const D &q,const D &r) {
    check(q,{-1});check(r,{-1});
    auto n=q.size(),m=r.size();
    D ret({n,m}); double *p=ret.mutable_data();
    const double *qq=q.data(),*rr=r.data();
    py::gil_scoped_release unlock;
    #pragma omp parallel for if(n*m>200000) num_threads(cpu_count) schedule(static)
    for(py::ssize_t i=0;i<n;++i) {
        for(py::ssize_t j=0;j<m;++j) p[i*m+j]=sphere(qq[i]*rr[j]);
    }
    return ret;
}
// Distance moments stored by unordered species pair and radial bin.
// Sum sinc(Q r) by Taylor expanding exp(i Q (r-r_bin)), not rounding r.
static py::tuple moments(const D &xyz,const I &id,const D &occ,int types,
                         double step,int bins,int order) {
    check(xyz,{-1,3});const auto n=xyz.shape(0);
    check(id,{n});check(occ,{n});
    require(types>0 && types<=512 && bins>1 && step>0 && order>1 && order<32,"bad moment grid");
    for(py::ssize_t i=0;i<n;++i) require(id.data()[i]>=0 && id.data()[i]<types,"bad scatterer");
    int pairs=types*(types+1)/2;
    require(size_t(pairs)*order*bins<200000000,"excessive distance workspace");
    D out({pairs,order,bins}),zeros(pairs),sums(pairs);
    double *m=out.mutable_data(), *z=zeros.mutable_data(), *s=sums.mutable_data();
    std::fill_n(m,out.size(),0.);std::fill_n(z,pairs,0.);std::fill_n(s,pairs,0.);
    vector<vector<int>> indices(types);
    for(int i=0;i<n;++i) indices[id.data()[i]].push_back(i);
    int bad=0;
    const double *p=xyz.data(),*w=occ.data();
    {
        py::gil_scoped_release unlock;
        #pragma omp parallel for if(pairs>1 && n>500) num_threads(cpu_count) schedule(dynamic,1) reduction(max:bad)
        for(int pair=0;pair<pairs;++pair) {
            const int a=int((std::sqrt(1.+8.*pair)-1.)*.5),b=pair-a*(a+1)/2;
            double total=0.,zero=0.;
            for(const int i:indices[a]) for(const int j:indices[b]) {
                if(a==b && j>=i) break;
                const double x=p[3*i]-p[3*j],y=p[3*i+1]-p[3*j+1],zz=p[3*i+2]-p[3*j+2];
                const double r=std::sqrt(x*x+y*y+zz*zz);
                const double weight=2*w[i]*w[j];
                total+=weight;
                if(r==0.) {zero+=weight; continue;}
                if(r/step+.5>=bins) {bad=1;continue;}
                const int bin=int(r/step+.5);
                const double dx=r-bin*step;
                auto t=m+size_t(pair)*order*bins+bin;
                double v=weight/r;
                for(int k=0;k<order;++k) { t[size_t(k)*bins]+=v;v*=dx/(k+1); }
            }
            z[pair]=zero;s[pair]=total;
        }
    }
    require(!bad,"pair outside moment grid");
    return py::make_tuple(out,zeros,sums);
}
// Direct finite-cluster Debye sum for arbitrary Q, with bounded memory.
static D direct(const D &xyz,const D &q,const D &f,const I& id,const D &occ) {
    check(xyz,{-1,3});check(q,{-1});check(f,{-1,q.size()});
    const auto n=xyz.shape(0),nq=q.size();check(id,{n});check(occ,{n});
    for(int i=0;i<n;++i) require(id.data()[i]>=0 && id.data()[i]<f.shape(0),"bad type index");
    const double *p=xyz.data(),*qr=q.data(),*ff=f.data(),*oc=occ.data();
    const int *types=id.data();D out(nq);double *result=out.mutable_data();
    py::gil_scoped_release unlock;
    #pragma omp parallel for if(double(n)*n*nq>200000) num_threads(cpu_count) schedule(static)
    for(py::ssize_t k=0;k<nq;++k) {
        double v=0.;
        for(int i=0;i<n;++i) {
            const double ai=ff[types[i]*nq+k]*oc[i];
            double row=0.;
            for(int j=0;j<i;++j) {
                const double x=p[3*i]-p[3*j],y=p[3*i+1]-p[3*j+1],z=p[3*i+2]-p[3*j+2];
                const double d=std::sqrt(x*x+y*y+z*z);
                row+=ff[types[j]*nq+k]*oc[j]*stable_sinc(qr[k]*d);
            }
            v+=ai*(ai+2.*row);
        }
        result[k]=v;
    }
    return out;
}
#include "../src/powdercore/pdf_kernel.h"
static D pdf_rows(const D &d,const D &w,int n,double dr,double rho,const D &pars) {
    check(d,{-1});check(w,{d.size()});check(pars,{5});
    require(n>0 && n<100000000 && d.size()>0 && d.size()<100000000 && dr>0 && rho>0,
            "invalid PDF geometry");
    D out({6,n});
    const double *shell=d.data(), *weights=w.data(), *v=pars.data();
    const int m=int(d.size());
    double *ptr=out.mutable_data();
    py::gil_scoped_release unlock;
    #pragma omp parallel for if(n>2000) num_threads(cpu_count) schedule(static)
    for(int i=0;i<n;++i) pdf_point(i,n,shell,weights,m,dr,rho,v,ptr);
    return out;
}
#include "../src/powdercore/molecular_kernel.h"
static D molecule_rows(const D &q,const D &f,const I &group,const D &ratio,const D &v) {
    check(q,{-1});
    check(group,{-1});
    check(v,{-1});
    auto n=q.size(), m=group.size(), k=v.size()-m;
    require(0<m && m<=256 && 0<k && k<=m && n>=2 && n<2147483647/(k+m+1),"invalid molecular dimensions");
    check(f,{m,n});check(ratio,{m});
    const auto *g=group.data();
    const double *qq=q.data(), *ff=f.data(), *rr=ratio.data(), *vv=v.data();
    for(int i=0;i<m;++i) require(g[i]>=0 && g[i]<k && rr[i]>0.,"invalid pair class");
    for(int j=0;j<m+k;++j) require(j<k ? vv[j]>0. : vv[j]>=0.,"invalid distance or width");
    D result({k+m+1,n});
    double *out=result.mutable_data();
    py::gil_scoped_release unlock;
    #pragma omp parallel for if(n*m>12000) num_threads(cpu_count) schedule(static)
    for(int i=0;i<n;++i) molecule_point(i,int(n),int(m),int(k),qq[i],ff,g,rr,vv,out);
    return result;
}
#include "../src/powdercore/saxs_kernel.h"
static D sas_tangent(const D &data,const D &form,const I &id,const D &params) {
    check(id,{-1}); check(params,{-1,6});
    const auto n=id.size(),groups=params.shape(0);
    require(n>=2 && n<200000000 && groups>=1 && groups<1000000,"invalid SAXS dimensions");
    check(data,{4,n});check(form,{3,n});
    const int *bank=id.data();
    const double *a=data.data(),*b=form.data(),*p=params.data();
    for(int j=0;j<groups;++j)
        require(p[6*j]>0 && p[6*j+1]>=0 && p[6*j+1]<.64,"invalid hard spheres");
    for(int i=0;i<n;++i) require(bank[i]>=0 && bank[i]<groups && a[i]>=0,"invalid bank or momentum");
    D result({py::ssize_t(9),n});
    double *out=result.mutable_data();
    py::gil_scoped_release unlock;
    #pragma omp parallel for if(n>=8192) num_threads(cpu_count) schedule(static)
    for(int i=0;i<n;++i) pc_sas_point(i,int(n),a,b,p+6*bank[i],out);
    return result;
}
static void register_scattering(py::module_ &m) {
    m.def("sas_tangent",&sas_tangent);
    m.def("molecule_rows",&molecule_rows);
    m.def("pdf_rows",&pdf_rows);
    m.def("spheres",&sphere_matrix);
    m.def("moments",&moments);
    m.def("direct",&direct);
}
