// Shared host/device Levenberg-Marquardt step for a background-projected
// least-squares problem. The independent scale is solved exactly at each step.
// The caller supplies [f J]' G [f J] and [f J]' c, row-major with stride 10.
#ifdef __CUDACC__
#define PC_INLINE __device__ __forceinline__
#else
#define PC_INLINE inline
#endif
struct SmallLM {
    double x[8],trial[8],g[8],h[64],best,lambda;
    int status;
    PC_INLINE void init(const double *initial,int k) {
        for(int i=0;i<k;i++) x[i]=trial[i]=initial[i];
        lambda=1.e-4;best=1.e300;status=0;
    }
    PC_INLINE void step(const double *m,const double *lo,const double *hi,
                        const int k,double yy,double tol) {
        const double den=m[0],num=m[k+1];
        const double scale=num/den, cost=yy-num*scale;
        const bool valid=den>0. && num>0. && cost<=yy;
        if(valid && cost<=best+3.e-15*yy) {
            lambda=fmax(1.e-14,lambda*.25);
            best=cost;
            double norm=0.;
            for(int i=0;i<k;i++) {
                x[i]=trial[i];
                const double a=m[(i+1)*10],b=m[(i+1)*10+k+1];
                g[i]=scale*(scale*a-b);
                for(int j=0;j<k;j++) {
                    // Exact projected Jacobian normal matrix, including d(scale).
                    const double v=m[(j+1)*10],w=m[(j+1)*10+k+1];
                    h[8*i+j]=scale*scale*(m[(i+1)*10+j+1]-a*v/den)
                               +(scale*a-b)*(scale*v-w)/den;
                }
                if((x[i]<=lo[i] && g[i]>0.) || (x[i]>=hi[i] && g[i]<0.)) continue;
                if(!(h[8*i+i]>0.)) {status=-1;return;}
                norm=fmax(norm,fabs(g[i])/sqrt(h[8*i+i]*yy));
            }
            if(norm<tol) {status=1;return;}
        } else {
            if(best>=1.e299) {status=-1;return;}
            lambda*=10.;
        }
        // Normalize each column, freeze outward-pointing active bounds, solve
        // by Cholesky. State from the last accepted step survives a rejection.
        double l[64],s[8],rhs[8];
        for(int i=0;i<k;i++) {
            const bool fixed=(x[i]<=lo[i] && g[i]>0.) || (x[i]>=hi[i] && g[i]<0.);
            s[i]=fixed ? 0. : 1./sqrt(h[i*8+i]);
            rhs[i]=-g[i]*s[i];
            for(int j=0;j<=i;j++) {
                double t=(i==j)?1.+lambda:h[8*i+j]*s[i]*s[j];
                for(int r=0;r<j;r++) t-=l[i*8+r]*l[j*8+r];
                if(i==j && !(t>0.)) {status=-1;return;}
                l[i*8+j]=(i==j)?sqrt(t):t/l[j*8+j];
            }
            for(int j=0;j<i;j++) rhs[i]-=l[i*8+j]*rhs[j];
            rhs[i]/=l[i*8+i];
        }
        double change=0.;
        for(int i=k-1;i>=0;i--) {
            for(int j=i+1;j<k;j++) rhs[i]-=l[j*8+i]*rhs[j];
            rhs[i]/=l[i*8+i];
            trial[i]=fmin(hi[i],fmax(lo[i],x[i]+s[i]*rhs[i]));
            change=fmax(change,fabs(trial[i]-x[i])/(hi[i]-lo[i]));
        }
        if(lambda>1.e10) status=-1;
        else if(change<tol && valid && cost<=best+3.e-15*yy) status=1;
    }
};
#undef PC_INLINE
