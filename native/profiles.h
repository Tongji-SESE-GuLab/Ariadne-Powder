// Angles and widths are in degrees here. Inputs sig and gam below use the
// GSAS instrument convention (centidegree^2 and centidegree).
struct TCH {
    double width,mix,dw[2],dm[2];
    TCH(double sig,double gam) {
        require(sig>0 && gam>=0,"nonphysical Gaussian variance or Lorentzian FWHM");
        const double a=std::sqrt(8*std::log(2.)*sig)*.01,b=gam*.01;
        const double scale=std::max(a,b);
        const double x=a/scale,y=b/scale;
        const double x2=x*x,x3=x2*x,x4=x2*x2,y2=y*y,y3=y2*y,y4=y2*y2;
        const double px=5.*x4+4.*2.69269*x3*y+3.*2.42843*x2*y2+2.*4.47163*x*y3+.07842*y4;
        const double py=2.69269*x4+2.*2.42843*x3*y+3.*4.47163*x2*y2+4.*.07842*x*y3+5.*y4;
        const double p=.2*(x*px+y*py);
        const double w=std::pow(p,.2);
        width=w*scale;
        dw[0]=.2*w*px/p*(.5*a/sig); dw[1]=.2*w*py/p*.01;
        const double u=b/width;
        mix=u*(1.36603+u*(-.47719+u*.11116));
        const double dmdu=1.36603+u*(-.95438+.33348*u);
        for(int i=0;i<2;++i) dm[i]=dmdu*((i?.01:0.)-u*dw[i])/width;
    }
};
// Equal source and detector axial lengths. The t^2 substitution removes the
// square-root endpoint singularity in the Finger-Cox-Jephcoat integral.
struct Node { double center,weight,dc,dw; };
static vector<Node> axial(double pos,double shl,const double *t,const double *w,int n) {
    if(shl==0. || std::abs(pos-90.)<1.e-9) return {{pos,1.,1.,0.}};
    const double c=std::cos(pos*rad);
    const double edge=std::acos(std::clamp(std::hypot(1.,shl)*c,-1.,1.))/rad;
    if(std::abs(edge-pos)<1.e-10) return {{pos,1.,1.,0.}};
    vector<Node> nodes; double sum=0.;
    for(int j=0;j<n;++j) {
        const double shift=(edge-pos)*t[j]*t[j],center=pos+shift;
        const double diff=-std::sin((2*pos+shift)*rad)*std::sin(shift*rad);
        const double cp=std::abs(std::cos(center*rad));
        const double weight=w[j]*t[j]*std::max(0.,shl*std::abs(c)/std::sqrt(diff)-1.)/cp;
        nodes.push_back({center,weight,1.,0.});
        sum+=weight;
    }
    require(sum>0 && std::isfinite(sum),"invalid axial divergence");
    for(auto &v:nodes) v.weight/=sum;
    return nodes;
}
static int legacy_nodes(double pos,double gam,double shl) {
    if(shl==0.) return 1;
    const double end=std::acos(std::clamp(std::hypot(1.,shl)*std::cos(pos*rad),-1.,1.))/rad;
    const int k=int(std::min(400.,std::abs(pos-end)*(gam>0?300./gam:200.)));
    for(int n:{2,4,6,8,10,12,14,16,18,20,22,24,26,28,30,40,50,60,70,80,90,100,110,120,140,160,180,200,220,240,260,280,300,400})
        if(n>=k) return n/2;
    return 200;
}
static vector<Node> kernels(double pos,double gam,double shl,const D &gauss,bool deriv) {
    int q=int(gauss.shape(1));
    const double *t=gauss.data(), *w=t+q;
    // Positive half of the GSAS-style Gauss-Legendre quadrature. Keep the
    // same discrete rule while evaluating angles and widths in binary64.
    vector<double> tw;
    if(q==0) {
        q=legacy_nodes(pos,gam,shl);
        tw.resize(2*q);
        if(q==1) {tw[0]=std::sqrt(1.-1./std::sqrt(3.));tw[1]=1.;}
        else for(int j=0;j<q;++j) {
            double u=std::cos(pi*(j+.75)/(2*q+.5)), dp=0.;
            for(int ii=0;ii<16;++ii) {
                double c=1.,d=0.;
                for(int l=1;l<=2*q;l++) {
                    double e=c;
                    c=((2*l-1)*u*c-(l-1)*d)/l;d=e;
                }
                dp=2*q*(u*c-d)/(u*u-1.);
                u-=c/dp;
                if(std::abs(c/dp)<1.e-15) break;
            }
            tw[j]=std::sqrt(1-u);tw[j+q]=2./((1-u*u)*dp*dp*tw[j]);
        }
        t=tw.data();w=t+q;
    }
    auto out=axial(pos,shl,t,w,q);
    if(deriv && q==1 && shl!=0. && out[0].center!=pos) {
        double edge=std::acos(std::clamp(std::hypot(1.,shl)*std::cos(pos*rad),-1.,1.))/rad;
        double dc=(edge>0. && edge<180.)?std::hypot(1.,shl)*std::sin(pos*rad)/std::sin(edge*rad):0.;
        out[0].dc=1.+(dc-1.)*t[0]*t[0];
    }
    if(deriv && out.size()>1) {
        const double e=std::min({1.e-4,.1*pos,.1*(180.-pos),.1*std::abs(pos-90.)});
        const auto a=axial(pos-e,shl,t,w,q),b=axial(pos+e,shl,t,w,q);
        if(a.size()==out.size() && b.size()==out.size()) {
            for(int j=0;j<q;++j) {
                out[j].dc=(b[j].center-a[j].center)/ (2*e);
                out[j].dw=(b[j].weight-a[j].weight)/ (2*e);
            }
        }
    }
    return out;
}
// Packed intervals retain the instrument's window, including overlapping tails.
// The contiguous entries in a row are one peak, with zero fill outside it.
class Profiles {
    int n,m;
    Profiles()=default;
    friend class ProfileWorkspace;
    vector<int> lo;
    vector<size_t> ptr;
    vector<double> v,dp,ds,dg;
    static double dot(const double* a,const double* b,int n) {
        double sum=0.;
        #pragma omp simd reduction(+:sum)
        for(int i=0;i<n;i++) sum+=a[i]*b[i];
        return sum;
    }
    int length(int j) const {return int(ptr[j+1]-ptr[j]);}
public:
    Profiles(int points,const I &start,const vector<D> &cols):n(points),m(int(cols.size())) {
        require(n>0 && m>0,"empty profile bank");
        check(start,{m});lo.assign(start.data(),start.data()+m);
        ptr.push_back(0);
        for(int j=0;j<m;++j) {
            check(cols[j],{-1});
            require(lo[j]>=0 && lo[j]<=n && cols[j].size()<=n-lo[j],"bad interval");
            v.insert(v.end(),cols[j].data(),cols[j].data()+cols[j].size()); ptr.push_back(v.size());
        }
    }
    Profiles(const D &x,const D &pos,const D &sig,const D &gam,double shl,
             const D &gauss,bool full,bool deriv) {
        validate(x);
        initialize(x,pos,sig,gam,shl,gauss,full,deriv);
    }

    static void validate(const D &x){
        check(x,{-1});
        require(x.size()>=2 && x.size()<1e9,"invalid profile axis");
        const double *a=x.data();
        for(int i=1;i<x.size();++i) require(a[i]>a[i-1],"profile grid must increase");
    }
    void initialize(const D &x,const D &pos,const D &sig,const D &gam,double shl,
                    const D &gauss,bool full,bool deriv) {
        check(pos,{-1});check(gauss,{2,-1});
        require(pos.size()>0 && pos.size()<1e8,"invalid profile dimensions");
        n=int(x.size());m=int(pos.size());check(sig,{m});check(gam,{m});
        require(shl>=0 && shl<1,"bad quadrature or SH/L");
        const double *a=x.data();
        py::gil_scoped_release unlock;
        lo.clear();ptr.clear();
        ptr.push_back(0);
        for(int j=0;j<m;++j) {
            const double p=pos.data()[j],s=sig.data()[j],g=gam.data()[j];
            require(p>0 && p<180 && s>0 && g>=0,"invalid peak geometry");
            const double f=std::max(.0001,.01*(2.355*std::sqrt(s)+g));
            double left=50*(f+shl*std::abs(std::cos(p*rad))),right=75*f;
            if(p>90.) std::swap(left,right);
            const int start=full?0:int(std::lower_bound(a,a+n,p-left)-a);
            const int end=full?n:int(std::lower_bound(a,a+n,p+right)-a);
            lo.push_back(start);ptr.push_back(ptr.back()+end-start);
        }
        require(ptr.back()<=size_t(400000000)/(deriv?4:1),"excessive profile bank, process in blocks");
        v.resize(ptr.back());
        if(deriv) {dp.resize(v.size());ds.resize(v.size());dg.resize(v.size());}
        else {dp.clear();ds.clear();dg.clear();}
        const double c=4*std::log(2.);
        vector<vector<Node>> allnodes(m);
        for(int j=0;j<m;++j) if(length(j))
            allnodes[j]=kernels(pos.data()[j],gam.data()[j],shl,gauss,deriv);
        #pragma omp parallel for num_threads(cpu_count) if(v.size()>25000 && m>=4) schedule(static)
        for(int j=0;j<m;++j) {
            if(!length(j)) continue;
            const TCH shape(sig.data()[j],gam.data()[j]);
            const auto &nodes=allnodes[j];
            const double inv=1./shape.width,ga=std::sqrt(c/pi)*inv,la=2/pi*inv;
            const int len=length(j);
            if(deriv && nodes.size()==1){
                // In the tails the Gaussian is below exp(-80). Keep the entire
                // Lorentzian and its derivatives. Only the central interval
                // needs exp(). Separate loops let the compiler vectorize division.
                const auto nd=nodes[0];
                const auto *axis=a+lo[j];
                auto *value=v.data()+ptr[j],*center=dp.data()+ptr[j];
                auto *sigma=ds.data()+ptr[j],*gamma=dg.data()+ptr[j];
                const double bound=std::sqrt(80./c)*shape.width;
                const double alpha=8.*shape.mix*la*inv;
                const double amp=shape.mix*la;
                const double bs=shape.dw[0]*inv,bl=shape.dw[1]*inv;
                const double cs=shape.dm[0]*la-amp*bs,cl=shape.dm[1]*la-amp*bl;
                #pragma omp simd
                for(int i=0;i<len;i++){
                    double z=(axis[i]-nd.center)*inv;
                    double d=1./(1.+4.*z*z);
                    double dc=alpha*z*d*d;
                    value[i]=amp*d;
                    center[i]=dc*nd.dc;
                    sigma[i]=cs*d+z*dc*shape.dw[0];
                    gamma[i]=cl*d+z*dc*shape.dw[1];
                }
                const int lo0=int(std::lower_bound(axis,axis+len,nd.center-bound)-axis);
                const int hi0=int(std::upper_bound(axis,axis+len,nd.center+bound)-axis);
                for(int i=lo0;i<hi0;i++){
                    double z=(axis[i]-nd.center)*inv;
                    double g=ga*std::exp(-c*z*z),y=(1.-shape.mix)*g;
                    double dc=2*c*z*inv*y,dw=z*dc-y*inv;
                    value[i]+=y;center[i]+=dc*nd.dc;
                    sigma[i]+=dw*shape.dw[0]-g*shape.dm[0];
                    gamma[i]+=dw*shape.dw[1]-g*shape.dm[1];
                }
                continue;
            }
            std::fill_n(v.data()+ptr[j],len,0.);
            if(deriv){
                std::fill_n(dp.data()+ptr[j],len,0.);
                std::fill_n(ds.data()+ptr[j],len,0.);
                std::fill_n(dg.data()+ptr[j],len,0.);
            }
            for(auto nd:nodes) {
                for(int i=0;i<length(j);++i) {
                    const auto r=ptr[j]+i;
                    const double z=(a[lo[j]+i]-nd.center)*inv;
                    const double zz=z*z, den=1./(1.+4*zz);
                    const double l=la*den, g=c*zz>80.?0.:ga*std::exp(-c*zz);
                    const double val=shape.mix*l+(1.-shape.mix)*g;
                    v[r]+=nd.weight*val;
                    if(!deriv) continue;
                    const double dc=z*inv*(8*shape.mix*l*den+2*c*(1.-shape.mix)*g);
                    const double dw=z*dc-val*inv;
                    dp[r]+=nd.weight*dc*nd.dc+nd.dw*val;
                    ds[r]+=nd.weight*(dw*shape.dw[0]+(l-g)*shape.dm[0]);
                    dg[r]+=nd.weight*(dw*shape.dw[1]+(l-g)*shape.dm[1]);
                }
            }
        }
    }
    // Weighted sum of corresponding primary/secondary columns for Pawley.
    // Each wavelength retains its own support, asymmetry and line widths.
    Profiles combined(const Profiles &t,const D &factor) const {
        require(t.n==n && t.m==m,"incompatible line channels");
        check(factor,{m});
        py::gil_scoped_release unlock;
        Profiles z;
        z.n=n;z.m=m;
        z.ptr.push_back(0);
        for(int j=0;j<m;j++){
            int a=std::min(lo[j],t.lo[j]);
            int b=std::max(lo[j]+length(j),t.lo[j]+t.length(j));
            if(!length(j))a=t.lo[j],b=t.lo[j]+t.length(j);
            if(!t.length(j))a=lo[j],b=lo[j]+length(j);
            z.lo.push_back(a);
            z.ptr.push_back(z.ptr.back()+b-a);
        }
        require(z.ptr.back()<=400000000,"excessive doublet profile bank");
        z.v.resize(z.ptr.back());
        for(int j=0;j<m;j++){
            if(length(j))std::copy_n(v.data()+ptr[j],length(j),z.v.data()+z.ptr[j]+lo[j]-z.lo[j]);
            for(int i=0;i<t.length(j);i++)
                z.v[z.ptr[j]+t.lo[j]-z.lo[j]+i]+=factor.data()[j]*t.v[t.ptr[j]+i];
        }
        return z;
    }
    // Input has a row for every intensity/derivative vector, in reflection order.
    D apply(const D &coefs) const {
        check(coefs,{-1,m}); const int k=int(coefs.shape(0)); D out({k,n});
        py::gil_scoped_release unlock;
        auto data=out.mutable_data(); std::fill_n(data,out.size(),0.);
        #pragma omp parallel for if(k>1 && k*v.size()>500000) num_threads(cpu_count) schedule(static)
        for(int r=0;r<k;++r) for(int j=0;j<m;++j) {
            const double a=coefs.data()[size_t(r)*m+j]; if(a==0.) continue;
            auto y=data+size_t(r)*n+lo[j];
            for(int i=0;i<length(j);++i) y[i]+=a*v[ptr[j]+i];
        }
        return out;
    }
    D adjoint(const D &y) const {
        check(y,{n});
        D out(m);
        py::gil_scoped_release unlock;
        for(int j=0;j<m;++j)
            out.mutable_data()[j]=length(j)?dot(v.data()+ptr[j],y.data()+lo[j],length(j)):0.;
        return out;
    }
    D shape_jac(const D &scaled) const {
        check(scaled,{-1,3,m});
        require(dp.size()==v.size(),"profile derivatives were not requested");
        const int k=int(scaled.shape(0)); D out({k,n});
        py::gil_scoped_release unlock;
        auto data=out.mutable_data(); std::fill_n(data,out.size(),0.);
        #pragma omp parallel for if(k>1 && k*v.size()>500000) num_threads(cpu_count) schedule(static)
        for(int r=0;r<k;++r) for(int j=0;j<m;++j) {
            const double *a=scaled.data()+size_t(r)*3*m+j;
            auto y=data+size_t(r)*n+lo[j];
            for(int i=0;i<length(j);++i) {
                auto h=ptr[j]+i; y[i]+=a[0]*dp[h]+a[m]*ds[h]+a[2*m]*dg[h];
            }
        }
        return out;
    }
    // Cross-products only need the intersection of two peak intervals.
    py::tuple gram(const D &weights,const D &other) const {
        check(weights,{n});check(other,{-1,n});
        require(m<=5000,"use direct projection for large banks");
        int k=int(other.shape(0));
        D gram({m,m}), cross({m,k});
        {
            py::gil_scoped_release unlock;
            auto g=gram.mutable_data(),c=cross.mutable_data();
            std::fill_n(g,gram.size(),0.);std::fill_n(c,cross.size(),0.);
            #pragma omp parallel for if(v.size()>100000 && m>20) num_threads(cpu_count) schedule(dynamic,8)
            for(int j=0;j<m;++j) {
                const int l=length(j); if(!l) continue;
                vector<double> w(l);
                for(int i=0;i<l;++i) w[i]=v[ptr[j]+i]*weights.data()[lo[j]+i];
                for(int h=0;h<k;++h)
                    c[size_t(j)*k+h]=dot(w.data(),other.data()+size_t(h)*n+lo[j],l);
                for(int h=0;h<=j;++h) {
                    int b=std::max(lo[j],lo[h]),e=std::min(lo[j]+l,lo[h]+length(h));
                    if(e>b) g[size_t(j)*m+h]=g[size_t(h)*m+j]=
                        dot(w.data()+(b-lo[j]),v.data()+ptr[h]+(b-lo[h]),e-b);
                }
            }
        }
        return py::make_tuple(gram,cross);
    }
    // Assemble J'WJ and J'W[B,y] on intersections of the supports. Local
    // dimension is four (intensity, position, variance, Lorentzian width);
    // the cost per detector point is independent of the number of variables.
    D normal(const D &coefs,const D &changes,const D &weights,const D &weighted_tail) const {
        check(coefs,{-1,m});const int k=int(coefs.shape(0));
        require(k>0 && dp.size()==v.size(),"need derivative profiles and intensities");
        check(changes,{k-1,3,m});
        require(weights.ndim()==1 && weights.size()==n && weighted_tail.ndim()==2 &&
                weighted_tail.shape(1)==n,"bad profile weight grid");
        const int b=int(weighted_tail.shape(0));
        const size_t size=size_t(k)*(k+b);
        D output({k,k+b});
        const double *w=weights.data(), *bt=weighted_tail.data();
        const auto *a=coefs.data(),*c=changes.data();
        double *dst=output.mutable_data();
        std::fill_n(dst,size,0.);
        py::gil_scoped_release unlock;
        vector<double> matrix(size_t(m)*k*4,0.);
        for(int j=0;j<m;++j) {
            double *row=matrix.data()+size_t(j)*4*k;
            for(int r=0;r<k;++r) {
                row[4*r]=a[size_t(r)*m+j];
                if(r>0) for(int z=0;z<3;++z)
                    row[4*r+1+z]=c[(size_t(r-1)*3+z)*m+j]*a[j];
            }
        }
        const double *fields[]={v.data(),dp.data(),ds.data(),dg.data()};
        const int threads=v.size()>25000?std::min(cpu_count,m):1;
        vector<double> partial(size*threads,0.);
        #pragma omp parallel num_threads(threads) if(threads>1)
        {
            int thread=0;
#ifdef _OPENMP
            thread=omp_get_thread_num();
#endif
            auto *g=partial.data()+size*thread;
            vector<double> tmp;
            vector<double> cols((k+b)*4);
            #pragma omp for schedule(static)
            for(int j=0;j<m;++j) {
                const int len=length(j);if(!len) continue;
                tmp.resize(size_t(len)*4);
                auto left=matrix.data()+size_t(j)*4*k;
                for(int r=0;r<4;++r) {
                    auto z=tmp.data()+size_t(r)*len;
                    const auto y=fields[r]+ptr[j];
                    for(int u=0;u<len;++u) z[u]=y[u]*w[lo[j]+u];
                    // Contiguous SIMD products with the same weight vector.
                    int h=0;
                    for(;h+3<b;h+=4){
                        const double *p=bt+size_t(h)*n+lo[j];
                        double a0=0.,a1=0.,a2=0.,a3=0.;
                        #pragma omp simd reduction(+:a0,a1,a2,a3)
                        for(int u=0;u<len;u++){
                            a0+=y[u]*p[u];a1+=y[u]*p[u+n];a2+=y[u]*p[u+2*n];a3+=y[u]*p[u+size_t(3)*n];
                        }
                        int a=4*(k+h)+r;
                        cols[a]=a0;cols[a+4]=a1;cols[a+8]=a2;cols[a+12]=a3;
                    }
                    for(;h<b;h++)cols[4*(k+h)+r]=dot(y,bt+size_t(h)*n+lo[j],len);
                }
                std::fill_n(cols.data(),4*k,0.);
                for(int h=0;h<m;++h) {
                    const int begin=std::max(lo[j],lo[h]), end=std::min(lo[j]+len,lo[h]+length(h));
                    if(end<=begin) continue;
                    const auto right=matrix.data()+size_t(h)*4*k;
                    double inner[16];
                    if(j==h){
                        for(int r=0;r<4;++r)for(int s=r;s<4;s++)
                            inner[4*s+r]=inner[4*r+s]=dot(tmp.data()+size_t(r)*len,fields[s]+ptr[h],len);
                    }else{
                        size_t u=ptr[h]+(begin-lo[h]);
                        const double *y=fields[0]+u,*p=fields[1]+u,*s=fields[2]+u,*g0=fields[3]+u;
                        for(int r=0;r<4;r++){
                            const double *x=tmp.data()+size_t(r)*len+(begin-lo[j]);
                            double a0=0.,a1=0.,a2=0.,a3=0.;
                            #pragma omp simd reduction(+:a0,a1,a2,a3)
                            for(int l=0;l<end-begin;l++){
                                a0+=x[l]*y[l];a1+=x[l]*p[l];a2+=x[l]*s[l];a3+=x[l]*g0[l];
                            }
                            inner[4*r]=a0;inner[4*r+1]=a1;inner[4*r+2]=a2;inner[4*r+3]=a3;
                        }
                    }
                    for(int col=0;col<k;col++) for(int row=0;row<4;row++)
                        cols[4*col+row]+=inner[row*4]*right[col*4]+inner[row*4+1]*right[col*4+1]+
                                           inner[row*4+2]*right[col*4+2]+inner[row*4+3]*right[col*4+3];
                }
                for(int r=0;r<k;++r) for(int col=0;col<k+b;++col)
                    g[r*(k+b)+col]+=left[4*r]*cols[4*col]+left[4*r+1]*cols[4*col+1]+
                                       left[4*r+2]*cols[4*col+2]+left[4*r+3]*cols[4*col+3];
            }
        }
        for(int i=0;i<threads;++i) for(size_t j=0;j<size;++j) dst[j]+=partial[size*i+j];
        return output;
    }
    py::tuple export_data() const {
        Arr<long long> offset(ptr.size());
        for(size_t i=0;i<ptr.size();++i) offset.mutable_data()[i]=static_cast<long long>(ptr[i]);
        return py::make_tuple(I(lo.size(),lo.data()),offset,D(v.size(),v.data()));
    }
    size_t count() const {return v.size();}
};
// CUDA consumes these O(peaks) shape coefficients. Each row contains the
// support, TCH polynomial, then normalized quadrature nodes with derivatives.
static D shape_spec(const D &x,const D &pos,const D &sig,const D &gam,double shl,
                    const D &gauss,bool full) {
    check(x,{-1});check(pos,{-1});check(gauss,{2,-1});
    require(x.size()>1 && pos.size()>0 && shl>=0 && shl<1,"invalid peak specification");
    const int m=int(pos.size()),n=int(x.size());
    check(gam,{m});
    int max_nodes=shl>0?int(gauss.shape(1)):1;
    if(max_nodes==0) for(int i=0;i<m;i++)
        max_nodes=std::max(max_nodes,legacy_nodes(pos.data()[i],gam.data()[i],shl));
    const int pitch=9+4*max_nodes;
    check(sig,{m});check(gam,{m});
    D out({m,pitch});auto *dst=out.mutable_data();std::fill_n(dst,out.size(),0.);
    for(int j=0;j<m;++j) {
        const double p=pos.data()[j],s=sig.data()[j],g=gam.data()[j];
        const TCH shape(s,g);
        require(p>0 && p<180,"invalid Bragg geometry");
        const double f=std::max(.0001,.01*(2.355*std::sqrt(s)+g));
        double left=50*(f+shl*std::abs(std::cos(p*rad))),right=75*f;
        if(p>90.) std::swap(left,right);
        auto a=x.data();
        auto r=dst+size_t(j)*pitch;
        r[0]=full?0:std::lower_bound(a,a+n,p-left)-a;
        r[1]=full?n:std::lower_bound(a,a+n,p+right)-a;
        r[2]=shape.width; r[3]=shape.mix; r[4]=shape.dw[0]; r[5]=shape.dw[1];
        r[6]=shape.dm[0]; r[7]=shape.dm[1];
        const auto nodes=kernels(p,g,shl,gauss,true);
        r[8]=double(nodes.size());
        for(size_t i=0;i<nodes.size();++i) {
            auto t=r+9+4*i;
            t[0]=nodes[i].center; t[1]=nodes[i].weight; t[2]=nodes[i].dc; t[3]=nodes[i].dw;
        }
    }
    return out;
}
// One plan owns its grid and scratch bank. Reuse it only inside one fit.
class ProfileWorkspace {
    const D &x;
    Profiles bank;
public:
    explicit ProfileWorkspace(const D &axis):x(axis){
        Profiles::validate(axis);
    }
    Profiles &update(const D &pos,const D &sig,const D &gam,double shl,const D &gauss,bool full){
        bank.initialize(x,pos,sig,gam,shl,gauss,full,true);
        return bank;
    }
};
static void register_profiles(py::module_ &m) {
    m.def("shape_spec",&shape_spec);
    py::class_<Profiles>(m,"Profiles")
        .def(py::init<int,const I&,const vector<D>&>())
        .def(py::init<const D&,const D&,const D&,const D&,double,const D&,bool,bool>())
        .def("combined",&Profiles::combined)
        .def("adjoint",&Profiles::adjoint)
        .def("apply",&Profiles::apply)
        .def("shape_jac",&Profiles::shape_jac)
        .def("gram",&Profiles::gram)
        .def("normal",&Profiles::normal)
        .def("packed",&Profiles::export_data)
        .def_property_readonly("nnz",&Profiles::count);
}
