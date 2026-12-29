// One physical ordered pair and all of its derivatives. Each record holds
// pair weight, initial (fractional separation, U_i + U_j) and tangent vectors.
// The small metadata table holds the direct-space metric, density and envelope.
#ifdef __CUDACC__
#define PC_PAIR __device__ __forceinline__
#else
#define PC_PAIR inline
#endif
constexpr int PAIR_K=24;
constexpr int PAIR_WIDTH=13;
struct Shell {
    double center,inv,area;
    double dc[PAIR_K],dl[PAIR_K];
    int first,end;
};
PC_PAIR double bilinear(const double *v,const double *g,const double *w) {
    return v[0]*w[0]*g[0]+v[1]*w[1]*g[1]+v[2]*w[2]*g[2]+
        (v[0]*w[1]+v[1]*w[0])*g[3]+(v[0]*w[2]+v[2]*w[0])*g[4]+
        (v[1]*w[2]+v[2]*w[1])*g[5];
}
PC_PAIR bool setup_pair(Shell &z,const double *row,const double *meta,const double *step,int k,int n,double dr) {
    double y[4];
    for(int j=0;j<4;j++) {
        y[j]=row[1+j];
        for(int i=0;i<k;i++) y[j]+=step[i]*row[5+4*i+j];
    }
    double d2=bilinear(y,meta,y);
    if(!(d2>1.e-12 && y[3]>0.))return false;
    const bool legacy=meta[12]>0.;
    // PDFfit's real-space cutoff precedes its zero-padded Q convolution.
    if(legacy && (d2<meta[11] || d2>meta[12])) {
        z.first=z.end=0;return true;
    }
    // Qdamp^2 and Qbroad^2 are the internal resolution coordinates.
    double a=meta[8],b2=meta[9],f=1.-a/d2+b2*d2;
    if(!(f>1.e-12))return false;
    z.center=sqrt(d2);
    double sigma=sqrt(y[3]*f);
    z.inv=1./sigma;
    z.area=.39894228040143267794*row[0]*z.inv;
    double start=(z.center-10.*sigma)/dr, end=(z.center+10.*sigma)/dr;
    if(legacy){
        start=(z.center-5.*sigma)/dr-.5;
        end=(z.center+5.*sigma)/dr+.5;
    }
    z.first=start<=0.?0:(start>=n?n:int(start));
    z.end=end<=0.?0:(end>=n?n:int(end));
    if(z.first>=z.end)return true;
    for(int i=0;i<k;i++) {
        auto *d=row+5+4*i;
        auto *g=meta+(i+1)*PAIR_WIDTH;
        double q=bilinear(y,g,y)+2.*bilinear(y,meta,d);
        z.dc[i]=.5*q/z.center;
        double df=(a/(d2*d2)+b2)*q-g[8]/d2+g[9]*d2;
        z.dl[i]=.5*(d[3]/y[3]+df/f);
    }
    return true;
}
PC_PAIR void finish_pair(int i,int n,int k,double dr,const double *meta,double *out) {
    const double r=(i+1.)*dr,diam=meta[10],t=diam>0?r/diam:0.;
    const double shape=t<1?(1.+.5*t)*(1.-t)*(1.-t):0.;
    const double dd=diam>0 && t<1?1.5*t*(1.-t*t)/diam:0.;
    const double damp=exp(-.5*meta[7]*r*r);
    const double c=12.56637061435917295*r;
    const double y=out[i]/r-c*meta[6];
    out[i]=y*damp*shape;
    for(int a=0;a<k;a++) {
        const auto *v=meta+PAIR_WIDTH*(a+1);
        double &w=out[(a+1)*n+i];
        w=damp*(shape*(w/r-c*v[6]-y*.5*v[7]*r*r)+y*dd*v[10]);
    }
}
// One metadata row (base or derivative) for a changed lattice. Each column
// of axes stores d(length / length0) / dx_j for the conventional cell.
PC_PAIR void pair_meta(int row,int k,const double *base,const double *axes,
                       const double *delta,double *out) {
    double ratio[3]={1.,1.,1.};
    for(int i=0;i<k;++i)for(int j=0;j<3;++j)ratio[j]+=axes[i*3+j]*delta[i];
    const int ix[6]={0,1,2,0,0,1},iy[6]={0,1,2,1,2,2};
    double d[3]={};
    if(row)for(int j=0;j<3;++j)d[j]=axes[3*(row-1)+j]/ratio[j];
    double *dest=out+row*PAIR_WIDTH;
    for(int j=0;j<6;++j) {
        double t=base[j]*ratio[ix[j]]*ratio[iy[j]];
        dest[j]=row?t*(d[ix[j]]+d[iy[j]]):t;
    }
    double rho=base[6]/(ratio[0]*ratio[1]*ratio[2]);
    dest[6]=row?-rho*(d[0]+d[1]+d[2]):rho;
    for(int j=7;j<PAIR_WIDTH;++j){
        double v=base[row*PAIR_WIDTH+j];
        if(!row && j<11)for(int i=0;i<k;++i)v+=delta[i]*base[(i+1)*PAIR_WIDTH+j];
        dest[j]=v;
    }
}
#undef PC_PAIR
