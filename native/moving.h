// Host-side loop for a single source with fixed angles or one cubic dilation.
// One workspace per call keeps the buffers live across all trial geometries.
// The final curve and full normal matrix leave this loop together.
static py::tuple moving_cpu(const I &h,const D &mult,const D &table,const I &id,const D &base,
             const D &dir,const D &metric0,const D &instr0,int cubic,
             const D &start,const D &lower,const D &upper,const D &axis,const D &wt,
             const D &weighted_tail,const D &inv,const D &by,double norm,double yy,
             const D &gauss,double shl,bool full,int iterations,double tol) {
    check(start,{-1});check(axis,{-1});check(h,{3,-1});check(id,{-1});check(by,{-1});
    require(start.size()>=1 && start.size()<=16 && axis.size()>=2 && axis.size()<1e9 &&
            h.shape(1)>0 && h.shape(1)<=4000 && id.size()>0 && id.size()<1000000 &&
            by.size()<=64,"invalid moving profile dimensions");
    const int k=int(start.size()),q=k+1,n=int(h.shape(1)),no=int(id.size()),b=int(by.size());
    const int width=q+b+1;
    check(mult,{n});check(base,{no,5});check(dir,{k,no,5});check(table,{-1,10});
    check(metric0,{q,7});check(instr0,{q,10});check(wt,{axis.size()});
    check(weighted_tail,{b+1,axis.size()});check(inv,{b,b});check(lower,{k});check(upper,{k});
    require(cubic>=-1 && cubic<k && norm>0. && std::isfinite(yy) &&
            iterations>0 && iterations<=100000 && tol>0. && tol<1.,"invalid solver inputs");
    for(int j=0;j<k;j++)
        require(lower.data()[j]<upper.data()[j] && start.data()[j]>=lower.data()[j] &&
                start.data()[j]<=upper.data()[j] && (j!=cubic || lower.data()[j]>0.),"bad parameter box");
    for(int i=0;i<no;i++) require(id.data()[i]>=0 && id.data()[i]<table.shape(0),"bad ASU index");
    D values(k),peaks({3,n}),a({q,n}),shape({k,3,n}),state({no,5}),phase,small;
    D pos(n),sig(n),gam(n),area({1,n});
    vector<double> metric(metric0.data(),metric0.data()+metric0.size());
    vector<double> inst(instr0.data(),instr0.data()+instr0.size());
    const auto *lo=lower.data(),*hi=upper.data(),*v0=start.data();
    ProfileSteps lm(k,v0,lo,hi,norm,yy,iterations,tol);
    double delta[16];
    ProfileWorkspace workspace(axis);
    auto geometry=[&](const double *v)->Profiles&{
        for(int j=0;j<k;j++)delta[j]=v[j]-v0[j];
        if(cubic>=0) {
            const double a=v[cubic],v3=1./(a*a*a);
            for(int l=0;l<3;l++){
                metric[l]=.25/(a*a);
                metric[7*(cubic+1)+l]=-.5*v3;
            }
            metric[6]=v3;metric[7*(cubic+1)+6]=3./a;
        }
        std::copy_n(instr0.data(),10,inst.data());
        std::copy_n(base.data(),5*no,state.mutable_data());
        for(int j=0;j<k;j++){
            for(int l=0;l<10;l++)inst[l]+=delta[j]*inst[10*(j+1)+l];
            for(int i=0;i<5*no;i++)state.mutable_data()[i]+=delta[j]*dir.data()[size_t(j)*5*no+i];
        }
        {
            py::gil_scoped_release unlock;
            #pragma omp parallel for if(double(n)*no>80000) num_threads(cpu_count) schedule(static)
            for(int i=0;i<n;i++)bragg_one(i,n,no,k,h.data(),mult.data(),table.data(),id.data(),state.data(),
                      dir.data(),metric.data(),inst.data(),peaks.mutable_data(),a.mutable_data(),shape.mutable_data());
        }
        std::copy_n(peaks.data(),n,pos.mutable_data());
        std::copy_n(peaks.data()+n,n,sig.mutable_data());
        std::copy_n(peaks.data()+2*n,n,gam.mutable_data());
        return workspace.update(pos,sig,gam,shl,gauss,full);
    };
    Profiles *bank=nullptr;
    bool more;
    do {
        bool valid=true;
        D current;
        try{
            bank=&geometry(lm.trial);
            current=bank->normal(a,shape,wt,weighted_tail);
        } catch(const std::invalid_argument&){
            if(lm.evaluations==0)throw;
            valid=false;
            bank=nullptr;
        }
        double P[17*18];
        if(valid){
            const double *v=current.data();
            // Eliminate polynomial background and scale exactly.
            for(int i=0;i<q;i++){
                double y[64]{};
                for(int j=0;j<b;j++)for(int l=0;l<b;l++)
                    y[j]+=v[i*width+q+l]*inv.data()[l*b+j];
                for(int j=0;j<=q;j++){
                    double w=v[i*width+(j==q?width-1:j)];
                    if(j==q)for(int l=0;l<b;l++)w-=y[l]*by.data()[l];
                    else for(int l=0;l<b;l++)w-=y[l]*v[j*width+q+l];
                    P[i*18+j]=w;
                }
            }
        }
        more=lm.advance(valid?P:nullptr,18);
        if(lm.fresh)small=std::move(current);
    } while(more);
    if(!lm.fresh){bank=&geometry(lm.x);lm.evaluations++;}
    std::copy_n(lm.x,k,values.mutable_data());
    std::copy_n(a.data(),n,area.mutable_data());
    phase=bank->apply(area);
    return py::make_tuple(values,small,phase,lm.status,lm.evaluations);
}
