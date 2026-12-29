// Fragment internal rotations are ordered from the leaves towards the center.
// Angles are in radians, axes and centroids in Cartesian angstrom.
#ifdef __CUDACC__
#define PC_POSE __device__ __forceinline__
#else
#define PC_POSE inline
#endif
PC_POSE void orient_atom(int i,const double *base,const double *axis,const int *mask,
        const double *inv,const double *p,int atoms,int torsions,int solvent,double *out) {
    if(i>=atoms-solvent) {
        for(int j=0;j<3;j++) out[j]=p[6+torsions+3*(i-atoms+solvent)+j];
        return;
    }
    double x=base[i*3],y=base[i*3+1],z=base[i*3+2];
    for(int k=0;k<torsions;k++) {
        if(!mask[k*atoms+i])continue;
        const auto *a=axis+6*k;
        double u=x-a[0],v=y-a[1],w=z-a[2];
        double c=cos(p[6+k]),s=sin(p[6+k]),t=(1.-c)*(u*a[3]+v*a[4]+w*a[5]);
        x=a[0]+c*u+s*(a[4]*w-a[5]*v)+t*a[3];
        y=a[1]+c*v+s*(a[5]*u-a[3]*w)+t*a[4];
        z=a[2]+c*w+s*(a[3]*v-a[4]*u)+t*a[5];
    }
    const double u=x*cos(p[5])-y*sin(p[5]),v=x*sin(p[5])+y*cos(p[5]);
    const double w=cos(p[4])*u+sin(p[4])*z;
    x=cos(p[3])*w-sin(p[3])*v;
    y=sin(p[3])*w+cos(p[3])*v;
    z=-sin(p[4])*u+cos(p[4])*z;
    for(int j=0;j<3;j++)out[j]=p[j]+inv[3*j]*x+inv[3*j+1]*y+inv[3*j+2]*z;
}
#undef PC_POSE

#ifdef __CUDACC__
#define PC_MAP __device__ __forceinline__
#else
#define PC_MAP inline
#endif

// Unit-cell periodic trilinear interpolation. Correct for negative coordinates
// and the point immediately below a cell face after floating point rounding.
PC_MAP double map_sample(const double *map,const double *x,int a,int b,int c) {
    int dims[3]={a,b,c},idx[3][2];
    double w[3][2];
    for(int k=0;k<3;k++){
        double v=(x[k]-floor(x[k]))*dims[k];
        int j=int(v);
        double f=v-j;
        if(j>=dims[k])j=0;
        idx[k][0]=j;idx[k][1]=j==dims[k]-1 ? 0 : j+1;
        w[k][0]=1.-f;w[k][1]=f;
    }
    double value=0.;
    for(int i=0;i<2;i++)for(int j=0;j<2;j++){
        const double *src=map+(idx[0][i]*b+idx[1][j])*c;
        value+=w[0][i]*w[1][j]*(w[2][0]*src[idx[2][0]]+w[2][1]*src[idx[2][1]]);
    }
    return fmin(6.,fmax(-1.,value));
}
PC_MAP double clash_cost(const double *x,const double *y,const double *orth,double min_d2) {
    double r2=0.;
    for(int i=0;i<3;i++){
        double a=0.;
        for(int j=0;j<3;j++)a+=orth[i*3+j]*(x[j]-y[j]);
        r2+=a*a;
    }
    return 2.*fmax(0.,min_d2-r2);
}
#undef PC_MAP
