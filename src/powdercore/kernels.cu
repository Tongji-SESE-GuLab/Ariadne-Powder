// Compiled with NVRTC. All intensities, phases, form factors and reductions
// use FP64. No fast_math and no atomics in the structure-factor reduction.
using ll = long long;
constexpr double PI = 3.1415926535897932384626433832795;
__device__ __forceinline__ double2 cmul(double2 a,double2 b) {
    return make_double2(fma(a.x,b.x,-a.y*b.y),fma(a.y,b.x,a.x*b.y));
}
__device__ __forceinline__ double2 phasor(double x) {
    double s,c; sincospi(2.*x,&s,&c);return make_double2(c,s);
}
__device__ __forceinline__ double product(double4 a,double4 b,int pair) {
    return pair ? a.x*b.x+a.y*b.y+a.z*b.z+a.w*b.w :
        (a.x-a.w)*(b.x-b.w)+(a.y+a.z)*(b.y+b.z);
}
// ASU-to-orbit linear map is prepared on the host once. Base and delta
// coefficients here already include each image rotation and translation.
extern "C" __global__ void states(
        const double* __restrict__ input,const double* __restrict__ base,
        const double* __restrict__ coeff,double* state,int no,int k,int batch) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=5*no*batch) return;
    int g=j/(5*no), i=j%(5*no);
    double v=base[i];
    for(int p=0;p<k;p++) v=fma(coeff[p*5*no+i],input[g*k+p],v);
    state[j]=v;
}
// Three one-dimensional tables replace one sincos call for every hkl/atom.
// A warp writes consecutive harmonic orders, then hkls share the read cache.
extern "C" __global__ void harmonics(const double* __restrict__ state,
        double2* powers, int span, int no, int batch) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=3*span*no*batch) return;
    int a=j/span;
    powers[j]=phasor((j%span-span/2)*state[(a/3)*5+(a%3)]);
}
// mode -2 builds the fixed-orbit field, -1 evaluates values, 0..k-1 forms J.
// Templates specialize the neutral/isotropic and anomalous/anisotropic paths.
template<bool LOOKUP,bool DERIV,bool COMPLEX,bool ANISO>
__device__ void sum_factors(const int * __restrict__ h,const double* __restrict__ dw,
        const double* __restrict__ table,const double * __restrict__ imag,
        const int * __restrict__ ids,const double* __restrict__ ustar,
        const double * __restrict__ state,const double * __restrict__ coeff,
        const double2 * __restrict__ powers,const double4 * __restrict__ fixed,
        double4 *amp,double *out,int n,int no,int k,int span,int mode,int average,int batch) {
    const int tid=blockIdx.x*blockDim.x+threadIdx.x;
    if(tid>=batch*n) return;
    const int j=tid%n, b=tid/n, p=DERIV ? int(blockIdx.y) : mode;
    const int u=h[j], v=h[n+j], w=h[2*n+j];
    const double sf=dw[j];
    double4 a=(!DERIV && mode==-1) ? fixed[j] : make_double4(0.,0.,0.,0.);
    for(int i=0;i<no;i++) {
        const int s=ids[i],r=b*no+i;
        const double *x=state+5*r;
        double2 z;
        if(LOOKUP) {
            const double2 *q=powers+(ll)3*r*span+span/2;
            z=cmul(cmul(q[u],q[span+v]),q[2*span+w]);
        } else {
            z=phasor(u*x[0]+v*x[1]+w*x[2]);
        }
        double atten=1.;
        if(ANISO && ustar[7*i+6]!=0.) {
            const double *U=ustar+7*i;
            atten=exp(-2*PI*PI*(U[0]*u*u+U[1]*v*v+U[2]*w*w+
                            2*(U[3]*u*v+U[4]*u*w+U[5]*v*w)));
        } else if(x[4]!=0.) atten=exp(sf*x[4]);
        double ma=x[3],phi=0.;
        if(DERIV) {
            const double *d=coeff+5*(p*no+i);
            phi=2*PI*ma*(d[0]*u+d[1]*v+d[2]*w); ma=d[3]+ma*sf*d[4];
        }
        const double re=atten*(ma*z.x-phi*z.y), im=atten*(ma*z.y+phi*z.x);
        const double c=table[(ll)s*n+j];
        a.x=fma(c,re,a.x);a.y=fma(c,im,a.y);
        if(COMPLEX) {a.z=fma(imag[s],re,a.z);a.w=fma(imag[s],im,a.w);}
    }
    if(DERIV) out[(ll)p*batch*n+tid]=2.*product(amp[tid],a,average);
    else {
        if(mode==-2 || k>0) amp[tid]=a;
        if(mode!=-2) out[tid]=product(a,a,average);
    }
}
#define SF_ARGS const int *h,const double *dw,const double *table,const double *imag, \
 const int *ids,const double *ustar,const double *state,const double *coeff, \
 const double2 *powers,const double4 *fixed,double4 *amp,double *out, \
 int n,int no,int k,int span,int mode,int average,int batch
#define SF_PASS h,dw,table,imag,ids,ustar,state,coeff,powers,fixed,amp,out,n,no,k,span,mode,average,batch
#define GEN_SF(name,lookup,deriv,cx,an) \
extern "C" __global__ void name(SF_ARGS) {sum_factors<lookup,deriv,cx,an>(SF_PASS);}
GEN_SF(sf_d,false,false,false,false)
GEN_SF(sf_p,true,false,false,false)
GEN_SF(sf_jd,false,true,false,false)
GEN_SF(sf_jp,true,true,false,false)
GEN_SF(sf_dx,false,false,true,true)
GEN_SF(sf_px,true,false,true,true)
GEN_SF(sf_jdx,false,true,true,true)
GEN_SF(sf_jpx,true,true,true,true)
__device__ __forceinline__ double warp_sum(double x) {
    #pragma unroll
    for(int s=16;s>0;s>>=1) x+=__shfl_down_sync(0xffffffff,x,s);
    return x;
}
// One warp per candidate. No per-candidate output patterns are materialized.
// G is column-major or symmetric. The constant background space is projected out.
extern "C" __global__ void score_small(const double * __restrict__ a,
        const double * __restrict__ G,const double * __restrict__ cross,
        double *out,int n,int batch,double yy,double norm) {
    int tid=blockIdx.x*blockDim.x+threadIdx.x, b=tid/32, lane=tid%32;
    if(b>=batch) return;
    const double *f=a+(ll)b*n;
    double dot=0.,den=0.;
    for(int j=lane;j<n;j+=32) {
        double z=0.;
        for(int i=0;i<n;i++) z=fma(G[i*n+j],f[i],z);
        dot=fma(f[j],cross[j],dot);den=fma(z,f[j],den);
    }
    dot=warp_sum(dot);den=warp_sum(den);
    if(!lane) out[b]=sqrt(fmax(0.,yy-((den>0 && dot>0)?dot*dot/den:0.))/norm)*100.;
}
// One thread owns an output point. No atomics, and no overlap races.
extern "C" __global__ void render(const double * __restrict__ x,
        const int * __restrict__ ptr,const int * __restrict__ index,
        const double * __restrict__ val,double *y,int m,int n,int batch) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=batch*n) return;
    const int r=j%n;
    const double *a=x+(ll)(j/n)*m;
    double v=0.;
    for(int i=ptr[r];i<ptr[r+1];i++) v=fma(a[index[i]],val[i],v);
    y[j]=v;
}
extern "C" __global__ void spheres(const double *q,const double *r,
                                   double *val,int nq,int nr) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=nq*nr) return;
    double x=q[j/nr]*r[j%nr],z=x*x;
    if(z<.01) val[j]=1.+z*(-.1+z*(1./280.+z*(-1./15120.+z/1330560.)));
    else {double s,c;sincos(x,&s,&c);val[j]=3.*(s-x*c)/(x*z);}
}
extern "C" __global__ void distance_moments(const double *xyz,const int *id,const double *occ,
        double *mom,double *zeros,double *sums,int n,int bins,int order,double step) {
    int i=blockIdx.y*blockDim.y+threadIdx.y;
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n || j>=i) return;
    double x=xyz[3*i]-xyz[3*j],y=xyz[3*i+1]-xyz[3*j+1],z=xyz[3*i+2]-xyz[3*j+2];
    double r=sqrt(x*x+y*y+z*z),w=2.*occ[i]*occ[j];
    int a=max(id[i],id[j]),b=min(id[i],id[j]), pair=a*(a+1)/2+b;
    atomicAdd(sums+pair,w);
    if(r==0.) {atomicAdd(zeros+pair,w);return;}
    int bin=(int)(r/step+.5);
    double v=w/r, dr=r-bin*step;
    for(int k=0;k<order;k++) {
        atomicAdd(mom+((ll)pair*order+k)*bins+bin,v);
        v*=dr/(k+1);
    }
}

#include "small_lm.h"
// A block owns a complete refinement. Local intensity and derivative planes
// stay in shared memory across the projected normal-equation iterations.
extern "C" __global__ void refine_small(
        const int *h, const double *dw, const double *table, const double *imag,
        const int *ids,const double *ustar,const double *base,const double *coeff,
        const double4 *fixed,const double *G,const double *cross,const double *initial,
        const double *bounds,double *output,double yy,double tol,int steps,
        int n,int no,int k,int average) {
    __shared__ SmallLM lm;
    __shared__ double mm[100];
    extern __shared__ double buf[];
    double *fj=buf, *gf=fj+(k+1)*n;
    const int j=threadIdx.x;
    if(j==0) lm.init(initial+blockIdx.x*k,k);
    __syncthreads();
    int it=0;
    for(;it<steps && lm.status==0;it++) {
        if(j<n) {
            int u=h[j], v=h[j+n], w=h[j+2*n];
            double4 a=fixed[j];
            double4 b[8];
            for(int p=0;p<k;p++) b[p]=make_double4(0.,0.,0.,0.);
            for(int i=0;i<no;i++) {
                const int s=ids[i];
                double x[5];
                #pragma unroll
                for(int t=0;t<5;t++) x[t]=base[5*i+t];
                for(int p=0;p<k;p++) {
                    const double *c=coeff+(p*no+i)*5;
                    #pragma unroll
                    for(int t=0;t<5;t++) x[t]=fma(lm.trial[p],c[t],x[t]);
                }
                double2 z=phasor(x[0]*u+x[1]*v+x[2]*w);
                double attenuation;
                if(ustar[7*i+6]!=0.) {
                    const double *U=ustar+7*i;
                    attenuation=exp(-2.*PI*PI*(U[0]*u*u+U[1]*v*v+U[2]*w*w+
                                    2*(U[3]*u*v+U[4]*u*w+U[5]*v*w)));
                } else attenuation=exp(dw[j]*x[4]);
                const double real=attenuation*table[(ll)s*n+j], im=attenuation*imag[s];
                a.x+=x[3]*z.x*real; a.y+=x[3]*z.y*real;
                a.z+=x[3]*z.x*im; a.w+=x[3]*z.y*im;
                for(int p=0;p<k;p++) {
                    const double *c=coeff+(p*no+i)*5;
                    const double dp=x[3]*2*PI*(c[0]*u+c[1]*v+c[2]*w);
                    const double da=c[3]+x[3]*dw[j]*c[4];
                    const double re=da*z.x-dp*z.y, ii=da*z.y+dp*z.x;
                    b[p].x+=re*real; b[p].y+=ii*real;
                    b[p].z+=re*im; b[p].w+=ii*im;
                }
            }
            fj[j]=product(a,a,average);
            for(int p=0;p<k;p++) fj[(p+1)*n+j]=2.*product(a,b[p],average);
        }
        __syncthreads();
        for(int i=j;i<(k+1)*n;i+=blockDim.x) {
            double val=0.;
            int row=i/n, col=i%n;
            for(int r=0;r<n;r++) val=fma(fj[row*n+r],G[r*n+col],val);
            gf[i]=val;
        }
        __syncthreads();
        for(int i=j;i<(k+1)*(k+2);i+=blockDim.x) {
            double val=0.;
            const int row=i/(k+2),col=i%(k+2);
            const double *t=col==k+1?cross:gf+col*n;
            for(int r=0;r<n;r++) val=fma(fj[row*n+r],t[r],val);
            mm[10*row+col]=val;
        }
        __syncthreads();
        if(j==0) lm.step(mm,bounds,bounds+k,k,yy,tol);
        __syncthreads();
    }
    double *r=output+blockIdx.x*(k+2);
    if(j<k) r[j]=lm.x[j];
    if(j==0) {r[k]=lm.status;r[k+1]=it;}
}

// Sparse drawing for changing unit cells / instrument widths. Each block owns
// a tile of one reflection. Value, dpos, dsig and dgam are consumed in registers.
extern "C" __global__ void dynamic_profile(const double *x,const double *spec,
        const double *a,const double *shape,double *out,int n,int m,int k,int pitch) {
    const int j=blockIdx.x;
    const double *q=spec+(ll)j*pitch;
    if(q[0]<0.) { if(!threadIdx.x && !blockIdx.y) atomicAdd(out,nan(""));return; }
    if(q[1]<=q[0]) return;
    const double c=2.7725887222397812377,inv=1./q[2],eta=q[3];
    const double ga=sqrt(c/PI)*inv,la=2./PI*inv;
    for(int idx=int(q[0])+blockIdx.y*blockDim.x+threadIdx.x;idx<int(q[1]);idx+=gridDim.y*blockDim.x) {
        double value=0.,dp=0.,ds=0.,dg=0.;
        for(int u=0;u<int(q[8]);u++) {
            const double *row=q+9+4*u;
            const double z=(x[idx]-row[0])*inv,zz=z*z,den=1./(1.+4*zz);
            const double l=la*den,g=ga*exp(-c*zz);
            const double v=eta*l+(1.-eta)*g;
            const double dc=z*inv*(8*eta*l*den+2*c*(1.-eta)*g);
            const double dw=z*dc-v*inv;
            value+=row[1]*v;
            dp+=row[1]*dc*row[2]+row[3]*v;
            ds+=row[1]*(dw*q[4]+(l-g)*q[6]);
            dg+=row[1]*(dw*q[5]+(l-g)*q[7]);
        }
        atomicAdd(out+idx,value*a[j]);
        for(int p=0;p<k;p++) {
            const double *d=shape+((ll)p*3)*m+j;
            double deriv=value*a[(ll)(p+1)*m+j]+a[j]*(d[0]*dp+d[m]*ds+d[2*m]*dg);
            if(deriv!=0.) atomicAdd(out+(ll)(p+1)*n+idx,deriv);
        }
    }
}

// Nonuniform-Q fallback. One CTA per Q, coalesced atom loads in tiled rows.
extern "C" __global__ void debye_q(const double *x,const double *q,const double *f,
        const int *id,const double *occ,double *out,int n,int nq) {
    const int k=blockIdx.x,lane=threadIdx.x;
    __shared__ double parts[8];
    double y=0.;
    for(int i=lane;i<n;i+=blockDim.x) {
        double row=0.,a=occ[i]*f[(ll)id[i]*nq+k];
        for(int j=0;j<i;j++) {
            double dx=x[3*i]-x[3*j],dy=x[3*i+1]-x[3*j+1],dz=x[3*i+2]-x[3*j+2];
            double t=q[k]*sqrt(dx*dx+dy*dy+dz*dz),z=t*t;
            double s=(z<1.e-6)?1.+z*(-1./6.+z*(1./120.-z/5040.)):sin(t)/t;
            row+=occ[j]*f[(ll)id[j]*nq+k]*s;
        }
        y+=a*(a+2.*row);
    }
    y=warp_sum(y);
    if(!(lane%32)) parts[lane/32]=y;
    __syncthreads();
    if(lane<32) {
        y=warp_sum(lane<blockDim.x/32?parts[lane]:0.);
        if(!lane) out[k]=y;
    }
}

#include "pdf_kernel.h"
extern "C" __global__ void pdf_rows(const double *d,const double *w,int n,int m,
        double dr,double rho,const double *v,double *out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) pdf_point(i,n,d,w,m,dr,rho,v,out);
}

#include "bragg_kernel.h"
extern "C" __global__ void bragg_kernel(const int *h,const double *mult,const double *table,
    const int *id,const double *state,const double *direction,const double *metric,
    const double *instr,double *peaks,double *a,double *shape,int n,int no,int k) {
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<n) bragg_one(j,n,no,k,h,mult,table,id,state,direction,metric,instr,peaks,a,shape);
}

__device__ __forceinline__ int left_edge(const double *x,int n,double pos) {
    int i=0;
    while(i<n) {
        int r=(i+n)/2;
        if(x[r]<pos) i=r+1;else n=r;
    }
    return i;
}
__device__ __forceinline__ double edge_angle(double pos,double h) {
    const double rad=PI/180.;
    return acos(fmin(1.,fmax(-1.,sqrt(1.+h*h)*cos(pos*rad))))/rad;
}
__device__ __forceinline__ double2 axial_node(double pos,double edge,double h,double2 q) {
    const double rad=PI/180.;
    const double shift=(edge-pos)*q.x*q.x;
    const double diff=-sin((2.*pos+shift)*rad)*sin(shift*rad);
    double contrast=h*fabs(cos(pos*rad))/sqrt(diff)-1.;
    return make_double2(pos+shift,q.y*q.x*fmax(0.,contrast)/fabs(cos((pos+shift)*rad)));
}
extern "C" __global__ void peak_spec(const double *x,const double *peaks,double *spec,
        const double2 *nodes,const int *rules,double shl,int full,int n,int m,int pitch,int adaptive) {
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=m) return;
    double *r=spec+(ll)j*pitch;
    const double pos=peaks[j],s=peaks[m+j],g=peaks[2*m+j];
    if(!(pos>0. && pos<180. && s>0. && g>=0.)) {r[0]=-1.;r[1]=0.;return;}
    const double f=fmax(.0001,.01*(2.355*sqrt(s)+g));
    double l=50.*(f+shl*fabs(cos(pos*PI/180.))),h=75.*f;
    if(pos>90.) {double tmp=l;l=h;h=tmp;}
    r[0]=full?0:left_edge(x,n,pos-l);
    r[1]=full?n:left_edge(x,n,pos+h);
    const double a=sqrt(5.545177444479562475*s)*.01,b=.01*g;
    const double a2=a*a,a3=a2*a,a4=a2*a2,b2=b*b,b3=b2*b,b4=b2*b2;
    const double px=5.*a4+4.*2.69269*a3*b+3.*2.42843*a2*b2+2.*4.47163*a*b3+.07842*b4;
    const double py=2.69269*a4+2.*2.42843*a3*b+3.*4.47163*a2*b2+4.*.07842*a*b3+5.*b4;
    const double p=.2*(a*px+b*py);
    const double w=pow(p,.2), z=b/w;
    r[2]=w;r[3]=z*(1.36603+z*(-.47719+z*.11116));
    r[4]=.2*w*px/p*(.5*a/s); r[5]=.2*w*py/p*.01;
    const double dm=1.36603+z*(-.95438+.33348*z);
    r[6]=dm*(-z*r[4])/w;r[7]=dm*(.01-z*r[5])/w;
    const double edge=edge_angle(pos,shl);
    if(shl==0. || fabs(pos-90.)<1.e-9 || fabs(pos-edge)<1.e-10) {
        r[8]=1.; r[9]=pos; r[10]=r[11]=1.;r[12]=0.;return;
    }
    const int pick=adaptive?min(400,int(fabs(pos-edge)*(g>0.?300./g:200.))):0;
    const int offset=rules[2*pick],count=rules[2*pick+1];
    if(count==1) {
        const double t=nodes[offset].x;
        const double dc=(edge>0. && edge<180.)?sqrt(1.+shl*shl)*sin(pos*PI/180.)/sin(edge*PI/180.):0.;
        r[8]=1.; r[9]=pos+(edge-pos)*t*t;r[10]=1.;r[11]=1.+(dc-1.)*t*t;r[12]=0.;
        return;
    }
    const double eps=fmin(1.e-4,.1*fmin(fabs(pos-90.),fmin(pos,180.-pos)));
    const double em=edge_angle(pos-eps,shl),ep=edge_angle(pos+eps,shl);
    double sum=0.,minus=0.,plus=0.;
    r[8]=count;
    for(int i=0;i<count;++i) {
        const double2 q=nodes[offset+i],u=axial_node(pos,edge,shl,q);
        const double2 v=axial_node(pos-eps,em,shl,q),t=axial_node(pos+eps,ep,shl,q);
        sum+=u.y;minus+=v.y;plus+=t.y;
        double *o=r+9+4*i;
        o[0]=u.x;o[1]=u.y;o[2]=(t.x-v.x)/ (2.*eps);
    }
    for(int i=0;i<count;++i) {
        const double2 q=nodes[offset+i],v=axial_node(pos-eps,em,shl,q),t=axial_node(pos+eps,ep,shl,q);
        double *o=r+9+4*i;
        o[1]/=sum;o[3]=(t.y/plus-v.y/minus)/(2.*eps);
    }
}

// Only the q changing rows enter the normal product. Static background /
// observation products are computed once. Each point is weighted on load,
// then the same FP64 value is shared among all relevant products.
extern "C" __global__ void normal_tiles(const double *a,const double *sqrtw,const int2 *pairs,
             double *partial,int m,int n,int tile,int count) {
    extern __shared__ double scratch[];
    int start=blockIdx.x*tile,tid=threadIdx.x;
    int width=min(n-start,tile);
    for (int j=tid;j<tile*m;j+=blockDim.x) {
        int row=j/tile,x=j%tile;
        scratch[row*(tile+1)+x]=x<width?a[(ll)row*n+start+x]*sqrtw[start+x]:0.;
    }
    __syncthreads();
    for(int j=tid;j<count;j+=blockDim.x) {
        int2 rc=pairs[j];
        const double *v=scratch+rc.x*(tile+1),*u=scratch+rc.y*(tile+1);
        double a0=0.,a1=0.,a2=0.,a3=0.;
        #pragma unroll 4
        for(int l=0;l<tile;l+=4) {
            a0=fma(v[l],u[l],a0);
            a1=fma(v[l+1],u[l+1],a1);
            a2=fma(v[l+2],u[l+2],a2);
            a3=fma(v[l+3],u[l+3],a3);
        }
        partial[(ll)j*gridDim.x+blockIdx.x]=(a0+a1)+(a2+a3);
    }
}

extern "C" __global__ void normal_sum(const double *a,double *out,int tiles) {
    __shared__ double sums[4];
    int i=threadIdx.x;
    double v=0.;
    for(int j=i;j<tiles;j+=128) v+=a[(ll)blockIdx.x*tiles+j];
    v=warp_sum(v);
    if((i%32)==0) sums[i/32]=v;
    __syncthreads();
    if(i<32) {
        v=warp_sum(i<4?sums[i]:0.);
        if(!i) out[blockIdx.x]=v;
    }
}

#include "index_kernel.h"
extern "C" __global__ void index_metrics(const double *seeds,const int *rows,
        const double *obs,const double *tol,const double *limits,double *out,
        int dim,int small,int nb,int nr,int no,int tasks) {
    const int lane=threadIdx.x,b=blockIdx.x,i=b*blockDim.x+lane;
    double v[4]={};
    double score=0.;
    if(i<tasks) {
        switch(dim) {
        case 1: score=metric_hypothesis<1>(i,seeds,nb,rows,nr,small,obs,tol,no,limits,v); break;
        case 2: score=metric_hypothesis<2>(i,seeds,nb,rows,nr,small,obs,tol,no,limits,v); break;
        case 3: score=metric_hypothesis<3>(i,seeds,nb,rows,nr,small,obs,tol,no,limits,v); break;
        case 4: score=metric_hypothesis<4>(i,seeds,nb,rows,nr,small,obs,tol,no,limits,v); break;
        }
    }
    __shared__ double s[256];
    __shared__ int rank[256];
    s[lane]=score;
    rank[lane]=lane;
    __syncthreads();
    for (int d=blockDim.x/2;d>0;d/=2) {
        if(lane<d && (s[lane+d]>s[lane] || (s[lane+d]==s[lane] && rank[lane+d]<rank[lane]))) {
            s[lane]=s[lane+d];rank[lane]=rank[lane+d];
        }
        __syncthreads();
    }
    if(rank[0]==lane) {
        out[b*(dim+1)]=score;
        for(int j=0;j<dim;j++) out[b*(dim+1)+1+j]=v[j];
    }
}

#include "pair_kernel.h"
extern "C" __global__ void pair_scatter(const double *record,const double *meta,const double *step,
                  double *out,int k,int n,double dr) {
    __shared__ Shell z;
    __shared__ int ok;
    if(threadIdx.x==0) {
        ok=setup_pair(z,record+(ll)blockIdx.x*(1+4*(k+1)),meta,step,k,n,dr);
        if(!ok) atomicAdd(out+n-1,nan(""));
    }
    __syncthreads();
    if(!ok)return;
    for(int i=z.first+threadIdx.x;i<z.end;i+=blockDim.x) {
        const double t=((i+1.)*dr-z.center)*z.inv;
        const double a=z.area*exp(-.5*t*t);
        atomicAdd(out+i,a);
        const double d1=a*t*z.inv,d2=a*(t*t-1.);
        for(int j=0;j<k;j++) {
            if(z.dc[j]!=0. || z.dl[j]!=0.)
                atomicAdd(out+(ll)(j+1)*n+i,d1*z.dc[j]+d2*z.dl[j]);
        }
    }
}
extern "C" __global__ void pair_finish(double *out,const double *meta,int k,int n,double dr) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)finish_pair(i,n,k,dr,meta,out);
}

#include "pose_kernel.h"
// A block builds a whole molecule once, then expands it into the orbit.
// Only Euler angles, translations and torsions are uploaded per candidate.
extern "C" __global__ void pose_states(const double *base,const double *axis,const int *mask,
        const double *inv,const double *p,const int *ids,const double *sym,
        const double *initial,double *state,int atoms,int torsions,int solvent,int no) {
    extern __shared__ double xyz[];
    int b=blockIdx.x;
    for(int i=threadIdx.x;i<atoms;i+=blockDim.x)
        orient_atom(i,base,axis,mask,inv,p+(ll)b*(6+torsions+3*solvent),atoms,torsions,solvent,xyz+3*i);
    __syncthreads();
    for(int i=threadIdx.x;i<no;i+=blockDim.x) {
        const double *s=sym+12*i,*x=xyz+3*ids[i];
        double *y=state+((ll)b*no+i)*5;
        for(int a=0;a<3;a++) y[a]=s[a*3]*x[0]+s[a*3+1]*x[1]+s[a*3+2]*x[2]+s[9+a];
        y[3]=initial[5*i+3];y[4]=initial[5*i+4];
    }
}

// One reflection per CTA for small cells. A warp builds the orbit amplitudes,
// a second warp forms Bragg geometry, and one warp per tangent contracts dF.
extern "C" __global__ void bragg_warp(const int *h,const double *mult,const double *table,
    const int *id,const double *state,const double *dirs,const double *metric,
    const double *inst,double *peaks,double *a,double *shape,int n,int no,int k) {
    int j=blockIdx.x,tid=threadIdx.x,lane=tid&31,warp=tid>>5;
    const double rad=PI/180.,thermal=-8.*PI*PI;
    __shared__ double F[4],dFdq,s2,lp,dlp,dtheta,t,sec,dsg,dga,sc,products[6];
    __shared__ double4 components[32];
    int u=h[j],v=h[n+j],w=h[2*n+j];
    const double pr[]={double(u)*u,double(v)*v,double(w)*w,double(u)*v,double(u)*w,double(v)*w};
    double q=0.;
    #pragma unroll
    for(int r=0;r<6;r++) q=fma(metric[r],pr[r],q);
    if(tid<6) products[tid]=pr[tid];
    if(warp==0) {
        double re=0.,im=0.,x=0.,y=0.,dre=0.,dim=0.,dx=0.,dy=0.;
        if(lane<no) {
            const double *co=table+10*id[lane],*p=state+5*lane;
            double f=co[8],df=0.;
            #pragma unroll
            for(int r=0;r<4;r++) {
                double term=co[r]*exp(-co[4+r]*q);
                f+=term;df-=co[r+4]*term;
            }
            double atten=exp(thermal*q*p[4]);
            double2 z=phasor(u*p[0]+v*p[1]+w*p[2]);
            double g=co[9]*atten;
            f*=atten;
            df=df*atten+thermal*p[4]*f;
            double dg=thermal*p[4]*g;
            components[lane]=make_double4(f*z.x,f*z.y,g*z.x,g*z.y);
            re=p[3]*f*z.x;im=p[3]*f*z.y;x=p[3]*g*z.x;y=p[3]*g*z.y;
            dre=p[3]*df*z.x;dim=p[3]*df*z.y;dx=p[3]*dg*z.x;dy=p[3]*dg*z.y;
        }
        re=warp_sum(re);im=warp_sum(im);x=warp_sum(x);y=warp_sum(y);
        dre=warp_sum(dre);dim=warp_sum(dim);dx=warp_sum(dx);dy=warp_sum(dy);
        if(!lane) {
            F[0]=re;F[1]=im;F[2]=x;F[3]=y;
            dFdq=2.*(re*dre+im*dim+x*dx+y*dy);
            sc=re*re+im*im+x*x+y*y;
        }
    } else if(tid==32) {
        const double st0=inst[0]*sqrt(q),ct0=sqrt(1.-st0*st0);
        const double pos=2.*(asin(st0)-inst[9]*ct0)/rad+inst[1];
        double st,ct;sincos(.5*pos*rad,&st,&ct);
        t=st/ct;sec=1./ct;
        const double sp=2.*st*ct,cp=ct*ct-st*st;
        const double p=1.-inst[8]*sp*sp;
        lp=mult[j]*metric[6]*p/(2.*st*st*ct);
        dlp=rad*(.5*t-1./t-inst[8]*2.*sp*cp/p);
        dtheta=(1.+inst[9]*st0)*st0/(ct0*q*rad);
        s2=q;
        peaks[j]=pos;
        peaks[n+j]=inst[2]*t*t+inst[3]*t+inst[4];
        peaks[2*n+j]=inst[5]*sec+inst[6]*t+inst[7];
        dsg=.5*rad*(2.*inst[2]*t+inst[3])*(1.+t*t);
        dga=.5*rad*(inst[5]*sec*t+inst[6]*(1.+t*t));
    }
    __syncthreads();
    if(tid==0) a[j]=lp*sc;
    if(warp>=k)return;
    double v0=0.;
    if(lane<no) {
        const double *d=dirs+5*(warp*no+lane);
        const double occ=state[5*lane+3];
        const double da=d[3]+occ*thermal*s2*d[4];
        const double phase=occ*2.*PI*(u*d[0]+v*d[1]+w*d[2]);
        const double4 z=components[lane];
        v0=(z.x*F[0]+z.y*F[1]+z.z*F[2]+z.w*F[3])*da+
           (z.x*F[1]-z.y*F[0]+z.z*F[3]-z.w*F[2])*phase;
    }
    v0=warp_sum(v0);
    if(!lane) {
        const double *m=metric+7*(warp+1),*i=inst+10*(warp+1);
        double dq=0.;
        #pragma unroll
        for(int l=0;l<6;l++) dq=fma(m[l],products[l],dq);
        double dp=i[1]+dtheta*dq-2.*i[9]*sqrt(1.-inst[0]*inst[0]*s2)/rad;
        a[(warp+1)*n+j]=lp*(2.*v0+dFdq*dq+sc*(dlp*dp-m[6]));
        shape[3*warp*n+j]=dp;
        shape[(3*warp+1)*n+j]=dsg*dp+i[2]*t*t+i[3]*t+i[4];
        shape[(3*warp+2)*n+j]=dga*dp+i[5]*sec+i[6]*t+i[7];
    }
}

// The real-density threshold and sign operation share one read/write.
// Keep the modulus projection sparse in reciprocal space.
extern "C" __global__ void flip_density(double *x,double lo,double hi,int count){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i>=count) return;
    double v=x[i];
    x[i]=(v>=lo && v<=hi)?v:-v;
}
extern "C" __global__ void flip_step(const double2 *transform,double2 *field,
          const int *index,const double *target,double *amps,double2 *previous,
          int m,int n,int measure) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=m)return;
    int k=blockIdx.y*n+index[i];
    double2 z=transform[k];
    double r=sqrt(fma(z.x,z.x,z.y*z.y));
    if(measure){
        previous[blockIdx.y*m+i]=field[k];
        amps[blockIdx.y*m+i]=r;
    }
    double t=target[i]/fmax(r,1.e-20);
    field[k]=make_double2(z.x*t,z.y*t);
}

#include "moving_lm.cuh"

// Batch of complete envelopes. Each CTA writes a contiguous span of r.
extern "C" __global__ void envelope_rows(const double *bare,const double *parameters,
                      double *out,double dr,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int j=blockIdx.y;
    const double damp=parameters[2*j],diam=parameters[2*j+1];
    const double r=(i+1.)*dr,t=diam>0.?r/diam:0.;
    out[(ll)j*n+i]=t<1.?bare[i]*exp(-.5*damp*damp*r*r)*(1.+.5*t)*(1.-t)*(1.-t):0.;
}

// The frame stays in global memory after one interpolation. Warp exchange
// reduces two moments into one scale. The full background never crosses PCIe
// during a series. Grid is one 256-thread block per frame.
extern "C" __global__ void normalize_frames(const double* __restrict__ frames,
          const int* __restrict__ idx,const double* __restrict__ a,
          double* out,double* scales,int nx,int n){
    int t=threadIdx.x,l=t%32,w=t/32;
    const double* x=frames+(ll)blockIdx.x*nx;
    double *y=out+(ll)blockIdx.x*n;
    double cross=0.,power=0.;
    for(int i=t;i<n;i+=256){
        int j=idx[i];
        double v=fma(x[j],a[i],fma(x[j+1],a[n+i],-a[2*n+i]));
        y[i]=v;
        cross=fma(v,a[3*n+i],cross);
        power=fma(v,v,power);
    }
    cross=warp_sum(cross);power=warp_sum(power);
    __shared__ double2 partial[8];
    __shared__ double scale;
    if(l==0) partial[w]=make_double2(cross,power);
    __syncthreads();
    if(w==0){
        double2 v=l<8?partial[l]:make_double2(0.,0.);
        cross=warp_sum(v.x);power=warp_sum(v.y);
        if(l==0) scales[blockIdx.x]=scale=power>0.?cross/power:0.;
    }
    __syncthreads();
    for(int i=t;i<n;i+=256) y[i]=fma(scale,y[i],-a[3*n+i]);
}
// Write the band directly into the zero-padded half-complex FFT buffer.
extern "C" __global__ void sine_spectrum(const double* __restrict__ sqm1,
        const double* __restrict__ qwindow,double2* f,int n,int keep,int first,int stride){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<keep) f[(ll)blockIdx.y*stride+first+i]=make_double2(0.,-sqm1[(ll)blockIdx.y*n+i]*qwindow[i]);
}
extern "C" __global__ void sample_sine(const double* __restrict__ source,
        const int* __restrict__ ix,const double* __restrict__ weights,
        double* result,int n,int stride,double factor){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n){
        int j=ix[i];
        const double *b=source+(ll)blockIdx.y*stride;
        result[(ll)blockIdx.y*n+i]=factor*fma(weights[i],b[j+1]-b[j],b[j]);
    }
}

// Stages for a resident real-space structure refinement. The LM step and
// trial input stay on device. Geometry is renewed from a conservative pair
// list, so changing lattice lengths or atom positions needs no CPU work.
extern "C" __global__ void pdf_meta(const double *base,const double *axes,
             const double *input,double *meta,int k){
    if(threadIdx.x<=k)pair_meta(threadIdx.x,k,base,axes,input,meta);
}
extern "C" __global__ void pdf_pack(const double *raw,const double *taper,double *packed,
             int n,int first,int length,int sine) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=length)return;
    const double *row=raw+blockIdx.y*n;
    double v=0.;
    if(sine) {
        if(i>0 && i<=n)v=row[i-1]*taper[i-1];
        if(i>n+1)v=-row[length-1-i]*taper[length-1-i];
    }else if(i<n-first)v=row[first+i];
    packed[(ll)blockIdx.y*length+i]=v;
}
extern "C" __global__ void pdf_mask(double2 *frequency,const double *response,int stride,int low,int high,int weighted) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=stride)return;
    double2 &v=frequency[(ll)blockIdx.y*stride+t];
    if(t<low || t>=high)v=make_double2(0.,0.);
    else if(weighted) {
        const double a=response[t-1];
        v=make_double2(a*v.x,a*v.y);
    }
}
extern "C" __global__ void pdf_crop(const double *raw,double *signal,int first,int nr,int stride,double divisor) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<nr)signal[(ll)blockIdx.y*nr+i]=raw[(ll)blockIdx.y*stride+i+first]*divisor;
}
// One warp per Gram entry. Short r grids benefit from many independent
// reductions rather than a few long serial inner products.
extern "C" __global__ void pdf_gram(const double *signal,const double *weight,
         const int2 *indices,double *out,int n) {
    const int lane=threadIdx.x&31;
    int2 ij=indices[blockIdx.x];
    const double *a=signal+(ll)n*ij.x,*b=signal+(ll)n*ij.y;
    double v=0.;
    for(int i=threadIdx.x;i<n;i+=blockDim.x)v=fma(a[i]*weight[i],b[i],v);
    v=warp_sum(v);
    __shared__ double s[8];
    if(lane==0)s[threadIdx.x>>5]=v;
    __syncthreads();
    if(threadIdx.x<32){
        v=warp_sum(lane<blockDim.x/32?s[lane]:0.);
        if(!lane)out[blockIdx.x]=v;
    }
}
// Save the last *accepted* curve and Gram matrix even if a subsequent
// rejected proposal is the last permitted evaluation.
extern "C" __global__ void pdf_save(const double *storage,const double *normal,const double *signal,
            double *saved,int count,int n){
    if(storage[4]==0.)return;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n+count)saved[i]=i<count?normal[i]:signal[i-count];
}

// Real-space binning path for dense PDF models. Prepare each pair exactly
// once. Counts are integers and no floating-point atomics are needed.
extern "C" __global__ void pdf_index(const double* records,const double *meta,
        const double* delta,double* items,int* counts,int* bins,int k,int m,int n,double dr) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=m)return;
    Shell s;
    if(!setup_pair(s,records+(ll)j*(1+4*(k+1)),meta,delta,k,n,dr)){
        atomicExch(counts+(n+31)/32,1);
        return;
    }
    if(s.first>=s.end)return;
    double *p=items+(ll)j*(6+2*k);
    p[0]=s.center;p[1]=s.inv;p[2]=s.area;
    p[3]=s.first;p[4]=s.end;
    for(int a=0;a<k;a++) {
        p[6+2*a]=s.dc[a];p[7+2*a]=s.dl[a];
    }
    for(int tile=s.first>>5;tile<=(s.end-1)>>5;tile++){
        int dst=atomicAdd(counts+tile,1);
        bins[(ll)tile*m+dst]=j;
    }
}
// Each warp owns 32 contiguous r points. Four warps process independent
// pair subsets and combine once in shared memory. The split axis provides
// enough parallelism for narrow r intervals on wide devices.
template<int K> __device__ void sum_pdf_tiles(
        const double* __restrict__ items,const int* __restrict__ counts,const int* __restrict__ bins,
        double* __restrict__ out,int k,int m,int n,double dr){
    const int t=threadIdx.x,lane=t&31,warp=t>>5;
    const int tile=blockIdx.x,part=blockIdx.y,i=tile*32+lane;
    const double r=(i+1.)*dr;
    double v[K+1]={};
    int total=counts[tile];
    const int *js=bins+(ll)tile*m;
    for(int j=part*4+warp;j<total;j+=gridDim.y*4){
        const double *p=items+(ll)js[j]*(6+2*k);
        if(i<p[3] || i>=p[4])continue;
        const double inv=p[1],z=(r-p[0])*inv;
        const double a=p[2]*exp(-.5*z*z);
        const double a1=a*z*inv,a2=a*(z*z-1.);
        v[0]+=a;
        #pragma unroll
        for(int h=0;h<K;h++) if(h<k){
            v[h+1]=fma(p[6+2*h],a1,fma(p[7+2*h],a2,v[h+1]));
        }
    }
    __shared__ double temp[K+1][128];
    #pragma unroll
    for(int h=0;h<=K;h++)temp[h][t]=v[h];
    __syncthreads();
    for(int h=warp;h<=k && i<n;h+=4){
        out[((ll)part*(k+1)+h)*n+i]=(temp[h][lane]+temp[h][32+lane])+(temp[h][64+lane]+temp[h][96+lane]);
    }
}
#define PDF_TILES(NAME,K) extern "C" __global__ void NAME(const double* items,const int* counts,const int* bins, \
          double* out,int k,int m,int n,double dr){sum_pdf_tiles<K>(items,counts,bins,out,k,m,n,dr);}
PDF_TILES(pdf_tiles8,8)
PDF_TILES(pdf_tiles16,16)
extern "C" __global__ void pdf_merge(double *raw,const int *counts,const double *meta,int k,int n,
        int parts,double dr) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int pitch=(k+1)*n;
    for(int j=0;j<=k;j++){
        int a=j*n+i;
        double v=raw[a];
        for(int p=1;p<parts;p++)v+=raw[a+p*pitch];
        raw[a]=v;
    }
    if(counts[(n+31)/32])raw[i]=nan("");
    finish_pair(i,n,k,dr,meta,raw);
}

// A point-owned fused kernel for sparse patterns. A warp first votes on
// which reflections intersect its 32 channels. The Jacobian stays in shared
// memory until the Gram partials have been written. No scatter or atomics.
extern "C" __global__ void profile_gram(const double* x,const double* spec,
         const double* a,const double* shape,double* all,const double* sqrtw,
         const int2* pairs,double *partial,int n,int m,int k,int pitch,int rows,int tile,int count) {
    extern __shared__ double scratch[];
    const int t=threadIdx.x,lane=t&31,start=blockIdx.x*tile,i=start+t,stride=tile+1;
    if(t<tile){
        double y[17]={};
        const int left=start+t-lane,right=left+32;
        const double xi=i<n?x[i]:0.;
        const double c=2.7725887222397812377;
        for(int b=0;b<m;b+=32){
            bool active=false;
            if(b+lane<m){
                const double* r=spec+(ll)(b+lane)*pitch;
                active=r[0]<0. || (r[0]<right && r[1]>left);
            }
            unsigned mask=__ballot_sync(0xffffffff,active);
            while(mask){
                int j=b+__ffs(mask)-1;
                mask&=(mask-1);
                const double* q=spec+(ll)j*pitch;
                if(q[0]<0.) { y[0]=nan(""); continue; }
                if(i<q[0] || i>=q[1])continue;
                const double inv=1./q[2],eta=q[3];
                const double ga=sqrt(c/PI)*inv,la=2./PI*inv;
                double value=0.,dp=0.,ds=0.,dg=0.;
                for(int u=0;u<int(q[8]);u++){
                    const double *row=q+9+4*u;
                    const double z=(xi-row[0])*inv,zz=z*z,den=1./(1.+4.*zz);
                    const double l=la*den,g=c*zz<80.?ga*exp(-c*zz):0.;
                    const double v=eta*l+(1.-eta)*g;
                    const double dc=z*inv*(8*eta*l*den+2*c*(1.-eta)*g);
                    const double dw=z*dc-v*inv;
                    value+=row[1]*v;
                    dp+=row[1]*dc*row[2]+row[3]*v;
                    ds+=row[1]*(dw*q[4]+(l-g)*q[6]);
                    dg+=row[1]*(dw*q[5]+(l-g)*q[7]);
                }
                double intensity=a[j];
                y[0]=fma(value,intensity,y[0]);
                #pragma unroll
                for(int p=0;p<16;++p)if(p<k){
                    const double *d=shape+((ll)p*3)*m+j;
                    y[p+1]+=value*a[(p+1)*m+j]+intensity*(d[0]*dp+d[m]*ds+d[2*m]*dg);
                }
            }
        }
        if(i<n)all[i]=y[0];
        const double weight=i<n?sqrtw[i]:0.;
        #pragma unroll
        for(int p=0;p<17;p++)if(p<=k)scratch[p*stride+t]=y[p]*weight;
        for(int p=k+1;p<rows;p++)scratch[p*stride+t]=i<n?all[(ll)p*n+i]*weight:0.;
    }
    __syncthreads();
    for(int j=t;j<count;j+=blockDim.x){
        const int2 rc=pairs[j];
        const double* v=scratch+rc.x*stride,*u=scratch+rc.y*stride;
        double a0=0.,a1=0.,a2=0.,a3=0.;
        #pragma unroll 4
        for(int h=0;h<tile;h+=4){
            a0=fma(v[h],u[h],a0);a1=fma(v[h+1],u[h+1],a1);
            a2=fma(v[h+2],u[h+2],a2);a3=fma(v[h+3],u[h+3],a3);
        }
        partial[(ll)j*gridDim.x+blockIdx.x]=(a0+a1)+(a2+a3);
    }
}

// One warp per torsion candidate. No atom trajectories are materialized in
// global memory. Read positions once to score density and nonbonded contacts.
extern "C" __global__ void dock_scores(const double *base,const double *axis,const int *mask,
    const double *inv,const double *orth,const double *poses,const double *volume,const int *active,
    const int *pairs,double *out,double min_d2,int atoms,int nt,int np,int a,int b,int c){
    extern __shared__ double xyz[];
    const int lane=threadIdx.x,row=blockIdx.x;
    double z=0.;
    for(int i=lane;i<atoms;i+=32) if(active[i]){
        orient_atom(i,base,axis,mask,inv,poses+(ll)row*(6+nt),atoms,nt,0,xyz+3*i);
        z+=map_sample(volume,xyz+3*i,a,b,c);
    }
    __syncwarp();
    for(int j=lane;j<np;j+=32)
        z-=clash_cost(xyz+3*pairs[2*j],xyz+3*pairs[2*j+1],orth,min_d2);
    z=warp_sum(z);
    if(!lane)out[row]=z;
}

// The inverse real transform can destroy its input. Keep the current phases
// only on the list of observed reflections. Separate buffers are used to
// recover the previous phase set when it achieves a new residual minimum.
extern "C" __global__ void flip_compact(const double2 *in,double2 *spectrum,
      const int *index,const double *target,double2 *phase,double2 *previous,double *amplitudes,
      int m,int n,int measure) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=m)return;
    int j=blockIdx.y*m+i,k=blockIdx.y*n+index[i];
    double2 v=in[k];
    double r=sqrt(fma(v.x,v.x,v.y*v.y));
    if(measure){ previous[j]=phase[j];amplitudes[j]=r; }
    const double scale=target[i]/fmax(r,1.e-20);
    phase[j]=spectrum[k]=make_double2(v.x*scale,v.y*scale);
}
extern "C" __global__ void flip_select(const double *amp,const double2 *before,
       const double *target,const double *weight,double2 *best,double *error,int *at,int *pass,
       double norm,int step,int m) {
    int t=threadIdx.x,b=blockIdx.x;
    __shared__ double results[256];
    __shared__ int keep;
    double z=0.;
    for(int i=t;i<m;i+=256)z+=weight[i]*amp[b*m+i];
    results[t]=z;
    __syncthreads();
    for(int d=128;d;d/=2){
        if(t<d)results[t]+=results[t+d];
        __syncthreads();
    }
    double scale=norm/fmax(1.e-20,results[0]);
    __syncthreads();
    z=0.;
    for(int i=t;i<m;i+=256)z+=weight[i]*fabs(scale*amp[b*m+i]-target[i]);
    results[t]=z;
    __syncthreads();
    for(int d=128;d;d/=2){
        if(t<d)results[t]+=results[t+d];
        __syncthreads();
    }
    if(!t){
        pass[b]+=step;
        double val=results[0]/norm;
        keep=val<error[b];
        if(keep){ error[b]=val;at[b]=pass[b];}
    }
    __syncthreads();
    if(keep)for(int i=t;i<m;i+=256) best[b*m+i]=before[b*m+i];
}
extern "C" __global__ void flip_real(double *rho,double scale,double lo,double hi,int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    double v=rho[i]*scale;
    rho[i]=(v>=lo && v<=hi)?v:-v;
}

#include "molecular_kernel.h"
extern "C" __global__ void molecule_rows(const double *q,const double *f,
         const int *group,const double *ratio,const double *v,double *out,int n,int m,int k) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) molecule_point(i,n,m,k,q[i],f,group,ratio,v,out);
}

#include "tof_kernel.h"
extern "C" __global__ void tof_rows(const double *x,const double *sqrtw,const double *spec,
                                     const double *nodes,double *out,int n,int m,int order) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int j=blockIdx.y;
    if(i<n && j<m) tof_point(x[i],sqrtw[i],spec+5*j,nodes,order,m*n,out+j*n+i);
}

#include "saxs_kernel.h"
extern "C" __global__ void sas_tangent(const double *data,const double *particle,const int *bank,
                                      const double *params,double *out,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) pc_sas_point(i,n,data,particle,params+6*bank[i],out);
}

// Normalized number-distribution weights times V^2 and both centered tangents.
// A single 256-thread block processes arbitrary radius counts in strided loops.
extern "C" __global__ void sas_weights(const double *logr,const double *logw,
        const double *state,double *weight,int nr) {
    __shared__ double a[256],u[256],v[256];
    const int t=threadIdx.x;
    const double r=state[0],width=state[1],m=log(r),var=width*width;
    double best=-1.e300;
    for(int j=t;j<nr;j+=256) {
        const double d=logr[j]-m;
        const double z=logw[j]+6.*logr[j]-.5*d*d/var;
        weight[j]=z;
        best=fmax(best,z);
    }
    a[t]=best;
    __syncthreads();
    for(int k=128;k;k>>=1) {
        if(t<k)a[t]=fmax(a[t],a[t+k]);
        __syncthreads();
    }
    const double peak=a[0];
    double s0=0.,s1=0.,s2=0.;
    for(int j=t;j<nr;j+=256) {
        const double p=exp(weight[j]-peak),d=logr[j]-m;
        weight[j]=p;
        s0+=p;s1+=p*d;s2+=p*d*d;
    }
    __syncthreads();
    a[t]=s0;u[t]=s1;v[t]=s2;
    __syncthreads();
    for(int k=128;k;k>>=1) {
        if(t<k){a[t]+=a[t+k];u[t]+=u[t+k];v[t]+=v[t+k];}
        __syncthreads();
    }
    for(int j=t;j<nr;j+=256) {
        const double d=logr[j]-m,p=weight[j]/a[0];
        weight[j]=p;
        weight[j+nr]=p*(d-u[0]/a[0])/(var*r);
        weight[j+2*nr]=p*(d*d-v[0]/a[0])/(var*width);
    }
}
// Packed upper triangle of (residual, Jacobian)^T (residual, Jacobian).
// Every block handles one dot product for one curve. No atomics or transfers
// proportional to the number of Q channels during the optimizer iterations.
extern "C" __global__ void sas_gram(const double *rows,const int *offset,
        const int *pair,double *packed,int n) {
    int k=blockIdx.x,b=blockIdx.y,t=threadIdx.x;
    const double *a=rows+pair[2*k]*n,*c=rows+pair[2*k+1]*n;
    double sum=0.;
    for(int i=offset[b]+t;i<offset[b+1];i+=128)sum=fma(a[i],c[i],sum);
    __shared__ double part[4];
    sum=warp_sum(sum);
    if((t&31)==0)part[t>>5]=sum;
    __syncthreads();
    if(t<32){
        sum=warp_sum(t<4?part[t]:0.);
        if(!t)packed[45*b+k]=sum;
    }
}

// Skinny projection: one warp loads each radius row once to accumulate
// intensity and both derivatives. Output buffers are stable under capture.
extern "C" __global__ void sas_project(const double *form_factor,const double *weights,
        double *out,int nr,int n) {
    const int warp=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x&31;
    if(warp>=n)return;
    double a=0.,b=0.,c=0.;
    for(int j=lane;j<nr;j+=32) {
        const double y=form_factor[warp*nr+j];
        a=fma(y,weights[j],a);
        b=fma(y,weights[j+nr],b);
        c=fma(y,weights[j+2*nr],c);
    }
    a=warp_sum(a);b=warp_sum(b);c=warp_sum(c);
    if(lane==0){out[warp]=a;out[warp+n]=b;out[warp+2*n]=c;}
}
