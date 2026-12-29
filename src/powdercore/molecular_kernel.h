// One Q channel of F_intra(Q) and its exact first derivatives.
// The coefficient table includes 2*m_ij*f_i*f_j/(N*mean(f)^2).
#ifdef __CUDACC__
#define PC_MOL __device__ __forceinline__
#else
#define PC_MOL inline
#endif
PC_MOL void molecule_point(int i, int n, int m, int k, double q,
                             const double *f, const int *group, const double *ratio,
                             const double *v, double *out) {
    for(int j=1;j<=k;++j) out[j*n+i]=0.;
    double sum=0.;
    for(int j=0;j<m;++j) {
        const int g=group[j];
        const double d=ratio[j]*v[g],w=v[k+j];
        const double x=q*d;
        double s,c;
#ifdef __CUDACC__
        sincos(x,&s,&c);
#else
        s=std::sin(x); c=std::cos(x);
#endif
        const double h=f[j*n+i]*exp(-.5*w*w*q*q)/d;
        const double y=h*s;
        const double deriv=fabs(x)<1.e-3 ?
            x*x*x*(-1./3.+x*x*(1./30.-x*x/840.)) : x*c-s;
        sum+=y;
        out[(1+g)*n+i]+=h*deriv/v[g];
        out[(1+k+j)*n+i]=-y*q*q*w;
    }
    out[i]=sum;
}
#undef PC_MOL
