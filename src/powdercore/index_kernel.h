// Integer reciprocal-metric search. Each work item assigns low-angle lines to
// independent hkl rows, solves the metric and scores all remaining observations.
#ifdef __CUDACC__
#define PC_INDEX __device__ __forceinline__
#else
#define PC_INDEX inline
#endif
template<int D>
PC_INDEX double metric_hypothesis(int task,const double *seeds,int nb,const int *rows,int nr,
        int small,const double *obs,const double *tol,int no,const double *limits,double *out) {
    const double *q=seeds+(task%nb)*D;
    task/=nb;
    double a[D][D+1];
    for(int i=0;i<D;i++) {
        const int *v=rows+(task%small)*D;
        task/=small;
        for(int j=0;j<D;j++) a[i][j]=v[j];
        a[i][D]=q[i];
    }
    for(int i=0;i<D;i++) {
        int p=i;
        for(int j=i+1;j<D;j++) if(fabs(a[j][i])>fabs(a[p][i]))p=j;
        if(fabs(a[p][i])<1.e-9)return -1.;
        for(int t=i;t<=D;t++) {
            double w=a[i][t];a[i][t]=a[p][t];a[p][t]=w;
        }
        const double inv=1./a[i][i];
        for(int t=i;t<=D;t++) a[i][t]*=inv;
        for(int j=0;j<D;j++) if(j!=i) {
            double w=a[j][i];
            for(int t=i;t<=D;t++) a[j][t]-=w*a[i][t];
        }
    }
    for(int i=0;i<D;i++)out[i]=a[i][D];
    if(D==4 && out[3]<-1e-12)return -1.;
    double A=out[0],B=D>=3?out[1]:A,C=D>=3?out[2]:(D==2?out[1]:A);
    if(A<=0. || B<=0. || C<=0.)return -1.;
    double sin2=D==4?1.-out[3]*out[3]/(4*A*C):1.;
    if(sin2<limits[4])return -1.;
    double invV2=A*B*C*sin2;
    if(invV2<limits[2] || invV2>limits[3])return -1.;
    if(A*sin2<limits[0] || B<limits[0] || C*sin2<limits[0] ||
       A*sin2>limits[1] || B>limits[1] || C*sin2>limits[1])return -1.;
    // Each observed peak counts once. Extra predicted lines lower the merit.
    unsigned mask=0;
    int lines=0;
    double score=0.;
    for(int i=0;i<nr;i++) {
        double u=0.;
        for(int j=0;j<D;j++) u+=out[j]*rows[D*i+j];
        if(u<limits[5] || u>obs[no-1]+tol[no-1])continue;
        ++lines;
        int left=0,right=no-1;
        while(left<right) {
            int mid=(left+right)>>1;
            if(u>.5*(obs[mid]+obs[mid+1]))left=mid+1;
            else right=mid;
        }
        const double dev=fabs(u-obs[left])/tol[left];
        if(dev<=1. && !(mask&(1u<<left))) {
            score+=1.-.35*dev*dev;
            mask|=1u<<left;
        }
    }
    return 2.*score/(lines+no);
}
#undef PC_INDEX
