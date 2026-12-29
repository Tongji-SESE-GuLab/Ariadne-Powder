// Pointwise pair-density evaluation and analytic derivatives in binary64.
// The Gaussian cutoff at +/-10 sigma omits <1.6e-23 normal mass per pair.
#ifdef __CUDACC__
#define PC_PDF __device__ __forceinline__
#else
#define PC_PDF inline
#endif
PC_PDF void pdf_point(int i,int n,const double *shell,const double *weight,int m,
        double dr,double rho,const double *v,double *out) {
    const double scale=v[0],u=v[1],damp2=v[2],delta=v[3],broad2=v[4];
    const double r=(i+1.)*dr;
    const double base=12.56637061435917295*r*rho/(scale*scale*scale);
    const double spread=10.*sqrt(2.*u),zmax=spread*sqrt(broad2);
    const double lim=zmax<1.?(spread+zmax*r)/(1.-zmax):spread*sqrt(1.+broad2*shell[m-1]*shell[m-1]*scale*scale);
    int lo=0,hi=m;
    while(lo<hi) {
        int mid=(hi+lo)/2;
        if(shell[mid]*scale<r-lim) lo=mid+1;
        else hi=mid;
    }
    double y=-base,ds=3.*base/scale,du=0.,dd=0.,db=0.;
    for(int j=lo;j<m && shell[j]*scale<=r+lim;j++) {
        const double d=shell[j]*scale,d2=d*d;
        const double t=1.-delta/d2+broad2*d2;
        const double inv=1./sqrt(2.*u*t);
        const double z=(r-d)*inv;
        if(fabs(z)>10.) continue;
        const double a=weight[j]*inv*.39894228040143267794*exp(-.5*z*z)/r;
        const double dl=a*(z*z-1.);
        y+=a;
        ds+=a*z*inv*shell[j]+dl*(delta/d2+broad2*d2)/(scale*t);
        du+=dl/(2.*u);
        dd-=dl/(2.*d2*t);
        db+=dl*.5*d2/t;
    }
    const double env=exp(-.5*damp2*r*r);
    out[i]=env*y;
    out[n+i]=env*ds;
    out[2*n+i]=env*du;
    out[3*n+i]=-env*y*.5*r*r;
    out[4*n+i]=env*dd;
    out[5*n+i]=env*db;
}
#undef PC_PDF
