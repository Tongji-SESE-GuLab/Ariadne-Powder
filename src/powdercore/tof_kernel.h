// TOF pseudo-Voigt convolved with a normalized back-to-back exponential.
// Each thread owns a peak,channel pair. Value and five tangents share the
// same quadrature, Gaussian exponential and Lorentzian reciprocal.
#ifdef __CUDACC__
#define PC_TOF __device__ __forceinline__
#else
#define PC_TOF inline
#endif
PC_TOF void tof_point(double x,double sqrtw,const double *peak,const double *nodes,
                      int order,int stride,double *out) {
    const double dx=x-peak[0], h=peak[1], mix=peak[2], a=peak[3], b=peak[4];
    const double inv=1./h, f=1./(a+b);
    // The distant wings are slowly varying. A four-node Laguerre formula
    // integrates the first eight terms of the expansion in decay time.
    const bool wing=fabs(dx)>16.*h && fabs(dx)>64.*fmax(a,b);
    const int start=wing ? 0 : 4, end=wing ? 4 : 4+order;
    double sum=0.,dc=0.,dh=0.,dm=0.,da=0.,db=0.;
    for(int side=0;side<2;++side) {
        const double decay=side ? b : a;
        const double signed_t=side ? -b : a;
        double dv=0.;
        for(int k=start;k<end;++k) {
            const double t=nodes[2*k],w=nodes[2*k+1];
            const double shift=signed_t*t;
            const double z=(dx+shift)*inv;
            const double g=fabs(z)>6. ? 0. : .93943727869965134*exp(-2.7725887222397812*z*z);
            const double r=1./(1.+4.*z*z),l=.63661977236758134*r;
            const double y=g+mix*(l-g);
            const double d=-z*(5.5451774444795623*(1.-mix)*g + 8.*mix*r*l);
            const double scale=w*decay;
            sum+=scale*y;
            dc-=scale*d;
            dh-=scale*(y+d*z);
            dm+=scale*(l-g);
            dv+=w*(y+shift*inv*d);
        }
        if(side) db=dv;
        else da=dv;
    }
    const double scale=inv*f*sqrtw;
    out[0]=scale*sum;
    out[stride]=scale*inv*dc;
    out[2*stride]=scale*inv*dh;
    out[3*stride]=scale*dm;
    out[4*stride]=scale*(da-sum*f);
    out[5*stride]=scale*(db-sum*f);
}
#undef PC_TOF
