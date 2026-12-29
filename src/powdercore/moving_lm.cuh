// CUDA-resident bounded LM for single-line, constant or cubic metrics.
// All candidates have a linear background and an independently eliminated
// positive scale. The step uses precisely the same projected Jacobian as
// optimize.bounded_lm. Only a few status words leave the device per graph.
struct MovingState {
    double status, evaluations, lambda, cost, fresh;
    double x[16], g[16], H[16][16];
};
__device__ __forceinline__ int normal_index(int i,int j,int m) {
    int a=min(i,j);
    return a*(2*m-1-a)/2+max(i,j);
}
extern "C" __global__ void moving_reset(double *storage,double *input,const double *base,int size) {
    int t=threadIdx.x;
    for(int j=t;j<size;j+=blockDim.x) input[j]=base[j];
    if(!t){
        MovingState *s=(MovingState*)storage;
        s->status=s->evaluations=s->fresh=0.;
        s->lambda=.001;
        s->cost=1.e300;
    }
}

// Control table = starts, lower/upper absolute bounds, inverse B'WB and B'Wy.
// The captured graph may contain several evaluations. On convergence all
// later steps keep the accepted point without changing the evaluation count.
extern "C" __global__ void moving_step(double *storage,double *input,
     const double *normal,const double *base,const double *controls,const double *limit,
     double norm,double yy,int k,int b,int cubic) {
    MovingState *s=(MovingState*)storage;
    if(s->status!=0.)return;
    constexpr int MAX_Q=17;
    int t=threadIdx.x,q=k+1,m=q+b+1;
    const double *start=controls,*lower=start+k,*upper=lower+k,*inv=upper+k,*by=inv+b*b;
    const double tol=limit[0];
    if(cubic==-2)norm=yy=limit[2]; // PDF, no polynomial background.
    __shared__ double inner[MAX_Q][16],projected[MAX_Q][MAX_Q+1],a[16][16];
    __shared__ double scale,newcost,diff[16],diag[16],rhs[16],local_g[16],u[16];
    __shared__ int active[16],accepted,done;
    if(t<k) diff[t]=(s->evaluations==0.)?0.:input[t]-s->x[t];
    for(int j=t;j<q*b;j+=blockDim.x){
        int r=j/b,c=j%b;
        double v=0.;
        for(int i=0;i<b;i++) v=fma(normal[normal_index(r,q+i,m)],inv[i*b+c],v);
        inner[r][c]=v;
    }
    __syncthreads();
    for(int j=t;j<q*(q+1);j+=blockDim.x){
        int r=j/(q+1),c=j%(q+1);
        double v=normal[normal_index(r,c==q?m-1:c,m)];
        for(int i=0;i<b;i++) v=fma(-inner[r][i],c==q?by[i]:normal[normal_index(c,q+i,m)],v);
        projected[r][c]=v;
    }
    if(t<k) {
        double p=0.;
        if(s->evaluations>0.) {
            p=2.*s->g[t];
            for(int j=0;j<k;j++)p=fma(s->H[t][j],diff[j],p);
        }
        u[t]=-diff[t]*p;
    }
    __syncthreads();
    if(t==0){
        const double aa=projected[0][0],ay=projected[0][q];
        scale=ay/aa;
        newcost=yy-scale*ay;
        bool valid=aa>0. && scale>0. && isfinite(newcost);
        bool initial=s->evaluations==0.;
        accepted=valid && (initial || newcost<s->cost);
        s->fresh=accepted;
        ++s->evaluations;
        if(accepted){
            if(!initial){
                double pred=0.;
                for(int j=0;j<k;j++)pred+=u[j];
                double change=s->cost-newcost;
                if(change<tol*fmax(1.,s->cost)) s->status=3.;
                if(change>.75*pred)s->lambda=fmax(1.e-12,s->lambda*.25);
            }
            s->cost=newcost;
        }else if(initial){
            s->status=-1.;
        }else{
            s->lambda*=valid?8.:10.;
            if(s->lambda>(valid?1.e9:1.e10))s->status=valid?-3.:-4.;
        }
        if(!s->status && s->evaluations>=limit[1])s->status=-2.;
        done=s->status!=0.;
    }
    __syncthreads();
    if(t<k && accepted){
        s->x[t]=input[t];
        local_g[t]=scale*projected[t+1][0]-projected[t+1][q];
        s->g[t]=scale*local_g[t];
    }
    __syncthreads();
    int row=t/k,col=t%k;
    if(t<k*k && accepted){
        double cross=projected[row+1][0]*projected[col+1][0];
        s->H[row][col]=scale*scale*(projected[row+1][col+1]-cross/projected[0][0])
                     +local_g[row]*local_g[col]/projected[0][0];
    }
    __syncthreads();
    if(done) return;
    if(t<k) {
        double x=s->x[t],g=s->g[t];
        active[t]=(x<=lower[t]-start[t] && g>0.) || (x>=upper[t]-start[t] && g<0.);
        diag[t]=active[t]?0.:1./sqrt(s->H[t][t]);
        rhs[t]=-g*diag[t];
    }
    __syncthreads();
    if(!t) {
        double g=0.;
        int free=0;
        for(int j=0;j<k;j++) {
            free+=!active[j];g=fmax(g,fabs(rhs[j]));
            if(!isfinite(diag[j]) || !isfinite(rhs[j]))s->status=-5.;
        }
        if(!s->status){
            if(!free)s->status=4.;
            else if(g<tol*sqrt(norm))s->status=1.;
        }
        done=s->status!=0.;
    }
    if(t<k*k) a[row][col]=row==col?1.+s->lambda:s->H[row][col]*diag[row]*diag[col];
    __syncthreads();
    if(!done){
        // Right-looking Cholesky. One warp owns each vector, the CTA owns
        // the Schur updates. Diagonal scaling avoids unit-dependent damping.
        for(int j=0;j<k;j++){
            if(t==0)u[j]=1./sqrt(a[j][j]);
            __syncthreads();
            if(t>j && t<k)a[t][j]*=u[j];
            if(t==j)rhs[j]*=u[j];
            __syncthreads();
            if(t<k*k && row>=col && col>j)a[row][col]-=a[row][j]*a[col][j];
            if(t>j && t<k)rhs[t]-=a[t][j]*rhs[j];
            __syncthreads();
        }
        for(int j=k-1;j>=0;j--){
            if(t==j)rhs[j]*=u[j];
            __syncthreads();
            if(t<j)rhs[t]-=a[j][t]*rhs[j];
            __syncthreads();
        }
        if(t<k){
            double step=rhs[t]*diag[t];
            double trial=fmin(upper[t],fmax(lower[t],start[t]+s->x[t]+step));
            u[t]=isfinite(step)?(trial-start[t]):nan("");
        }
        __syncthreads();
        if(!t){
            double relative=0.;
            for(int j=0;j<k;j++){
                if(!isfinite(u[j]))s->status=-5.;
                relative=fmax(relative,fabs(u[j]-s->x[j])/(upper[j]-lower[j]));
            }
            if(!s->status && relative<tol && s->lambda<1.e3)s->status=2.;
            done=s->status!=0.;
        }
        __syncthreads();
    }
    if(t<k)input[t]=done?s->x[t]:u[t];
    __syncthreads();
    if(cubic==-2)return;
    double *metric=input+k,*instrument=metric+7*q;
    const double *base_inst=base+k+7*q;
    if(t<10){
        double v=base_inst[t];
        for(int j=0;j<k;j++)v=fma(base_inst[(j+1)*10+t],input[j],v);
        instrument[t]=v;
    }
    if(cubic>=0 && t<4){
        double inv_a=1./(start[cubic]+input[cubic]),inv3=inv_a*inv_a*inv_a;
        double *gradient=metric+7*(cubic+1);
        if(t<3){
            metric[t]=.25*inv_a*inv_a;
            gradient[t]=-.5*inv3;
        }else{
            metric[6]=inv3;
            gradient[6]=3.*inv_a;
        }
    }
}

