// Scaled, box-constrained LM. M contains [f,J]'W[f,J,y] after elimination
// of the fixed background basis. A rejected trial never replaces the accepted
// parameter vector, gradient or curvature.
struct ProfileSteps {
    static constexpr int MAX_K=24;
    int k,maxeval,evaluations=0,status=0;
    double damping=.001,best=1.e300,norm,yy,tol;
    const double *lo,*hi;
    double x[MAX_K],trial[MAX_K],g[MAX_K]{},H[MAX_K][MAX_K]{};
    bool fresh=false;
    ProfileSteps(int count,const double *initial,const double *lower,const double *upper,
                 double norm_,double yy_,int iterations,double tol_)
        : k(count),maxeval(iterations),norm(norm_),yy(yy_),tol(tol_),lo(lower),hi(upper) {
        require(k>=1 && k<=MAX_K && norm>0. && std::isfinite(yy) && maxeval>=1 &&
            maxeval<=100000 && tol>0. && tol<1.,"invalid optimizer controls");
        for(int j=0;j<k;j++){
            require(lo[j]<hi[j] && initial[j]>=lo[j] && initial[j]<=hi[j],"invalid initial parameters");
            x[j]=trial[j]=initial[j];
        }
    }

    bool advance(const double *matrix,int pitch) {
        ++evaluations;
        fresh=false;
        const int q=k+1;
        bool valid=matrix && matrix[0]>0. && matrix[q]>0.;
        if(valid){
            const double scale=matrix[q]/matrix[0];
            const double cost=yy-scale*matrix[q];
            valid=std::isfinite(cost);
            if(valid && cost<best){
                if(evaluations>1){
                    double predicted=0.;
                    for(int i=0;i<k;i++){
                        double r=2.*g[i];
                        for(int j=0;j<k;j++) r+=H[i][j]*(trial[j]-x[j]);
                        predicted-=(trial[i]-x[i])*r;
                    }
                    if(best-cost>.75*predicted)damping=std::max(1.e-12,damping*.25);
                    if(best-cost<tol*std::max(1.,best))status=3;
                }
                best=cost;
                fresh=true;
                double r[MAX_K];
                for(int i=0;i<k;i++){
                    x[i]=trial[i];
                    const double *row=matrix+(i+1)*pitch;
                    r[i]=scale*row[0]-row[q];
                    g[i]=scale*r[i];
                }
                for(int i=0;i<k;i++){
                    const double *row=matrix+(i+1)*pitch;
                    for(int j=0;j<k;j++)
                        H[i][j]=scale*scale*(row[j+1]-row[0]*matrix[(j+1)*pitch]/matrix[0])
                                    +r[i]*r[j]/matrix[0];
                }
            }
        }
        if(!fresh){
            require(evaluations>1,"unidentified scale or invalid profile");
            damping*=valid?8.:10.;
            if(damping>(valid?1.e9:1.e10))status=valid?-3:-4;
        }
        if(status || evaluations==maxeval)return false;
        double factor[MAX_K][MAX_K],rhs[MAX_K],scale[MAX_K],grad=0.;
        bool any=false;
        for(int i=0;i<k;i++){
            const bool active=(x[i]<=lo[i] && g[i]>0.) || (x[i]>=hi[i] && g[i]<0.);
            require(active || H[i][i]>0.,"unidentified nonlinear parameter");
            any|=!active;
            scale[i]=active?0.:1./std::sqrt(H[i][i]);
            rhs[i]=-g[i]*scale[i];
            grad=std::max(grad,std::abs(rhs[i]));
        }
        if(!any){status=4;return false;}
        if(grad<tol*std::sqrt(norm)){status=1;return false;}
        for(int i=0;i<k;i++){
            for(int j=0;j<=i;j++){
                double s=i==j?1.+damping:H[i][j]*scale[i]*scale[j];
                for(int h=0;h<j;h++)s-=factor[i][h]*factor[j][h];
                require(i!=j || s>0.,"singular scaled normal matrix");
                factor[i][j]=i==j?std::sqrt(s):s/factor[j][j];
            }
            for(int j=0;j<i;j++)rhs[i]-=factor[i][j]*rhs[j];
            rhs[i]/=factor[i][i];
        }
        double relative=0.;
        for(int i=k-1;i>=0;i--){
            for(int j=i+1;j<k;j++)rhs[i]-=factor[j][i]*rhs[j];
            rhs[i]/=factor[i][i];
            trial[i]=std::clamp(x[i]+scale[i]*rhs[i],lo[i],hi[i]);
            relative=std::max(relative,std::abs(trial[i]-x[i])/(hi[i]-lo[i]));
        }
        if(relative<tol && damping<1.e3){status=2;return false;}
        return true;
    }
};

