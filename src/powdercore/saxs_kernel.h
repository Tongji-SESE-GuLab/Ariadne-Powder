// Analytic hard-sphere intensity and a complete weighted residual tangent.
// All arrays are structure-of-arrays. The CPU and CUDA use identical FP64 math.
#ifdef __CUDACC__
#define PC_SAS __device__ __forceinline__
#else
#define PC_SAS inline
#endif
// I_n = integral from 0 to 1 of t^n sinc(xt) dt. D_n = x dI_n/dx.
// The small-x representation avoids subtracting two almost equal values.
template<int N> PC_SAS void pc_sas_integral(double x, double &I, double &D) {
    double a=1.;
    I=1./(N+1);
    D=0.;
    for (int k=1;k<=12;++k) {
        a*=-x*x/((2*k)*(2*k+1));
        const double b=a/(N+2*k+1);
        I+=b;
        D+=2*k*b;
    }
}
PC_SAS double pc_sas_factor(double q, double radius,double f,double &dr,double &df) {
    const double x=2.*radius*q;
    double u,v,w,du,dv,dw;
    if (x<2.) {
        pc_sas_integral<2>(x,u,du);
        pc_sas_integral<3>(x,v,dv);
        pc_sas_integral<5>(x,w,dw);
    } else {
        double s,t;
#ifdef __CUDACC__
        sincos(x,&s,&t);
#else
        s=std::sin(x); t=std::cos(x);
#endif
        const double z=1./x,z2=z*z;
        u=z2*(s*z-t);
        v=z2*(-t+2.*s*z+2.*(t-1.)*z2);
        w=z2*(-t+4.*s*z+12.*t*z2-24.*s*z2*z+24.*(1.-t)*z2*z2);
        du=s*z-3.*u; dv=s*z-4.*v; dw=s*z-6.*w;
    }
    const double h=1./(1.-f), h4=h*h*h*h;
    const double a=(1.+2.*f)*(1.+2.*f)*h4;
    const double b=-6.*f*(1.+.5*f)*(1.+.5*f)*h4;
    const double c=.5*f*a;
    const double da=4.*(1.+2.*f)*h4+4.*a*h;
    const double db=-6.*(1.+.5*f)*(1.+1.5*f)*h4+4.*b*h;
    const double dc=.5*(a+f*da);
    const double j=a*u+b*v+c*w;
    const double sf=1./(1.+24.*f*j);
    dr=-24.*sf*sf*f*(a*du+b*dv+c*dw)/radius;
    df=-24.*sf*sf*(j+f*(da*u+db*v+dc*w));
    return sf;
}
PC_SAS void pc_sas_point(int i,int n,const double *data,const double *form,const double *p,double *out) {
    double dr,df;
    const double sf=pc_sas_factor(data[i],p[0],p[1],dr,df);
    const double I=exp(p[3]), logq=data[i+3*n], power=exp(p[4]+p[2]*logq);
    const double shape=I*form[i], signal=shape*sf, sqrtw=data[i+2*n];
    out[i]=(signal+power+p[5]-data[i+n])*sqrtw;
    out[i+n]=I*form[i+n]*sf*sqrtw;
    out[i+2*n]=I*form[i+2*n]*sf*sqrtw;
    out[i+3*n]=shape*dr*sqrtw;
    out[i+4*n]=shape*df*sqrtw;
    out[i+5*n]=power*logq*sqrtw;
    out[i+6*n]=signal*sqrtw;
    out[i+7*n]=power*sqrtw;
    out[i+8*n]=sqrtw;
}
#undef PC_SAS
