// Real and imaginary scattering coefficients are accumulated separately.
// This preserves both anomalous single-reflection and Friedel-pair intensities.
struct Amp {
    double a=0,b=0,c=0,d=0;
    inline void add(double x,double y,double re,double im) {
        a+=x*re; b+=y*re; c+=x*im; d+=y*im;
    }
    inline double product(const Amp &v, bool powder) const {
        if (powder) return a*v.a+b*v.b+c*v.c+d*v.d;
        return (a-d)*(v.a-v.d)+(b+c)*(v.b+v.c);
    }
};
struct Image {
    int site;
    array<double,9> r;
    array<double,3> t;
    // U* already transformed from the CIF convention into this image.
    array<double,6> ustar;
    bool aniso;
};
struct Term {int column; array<double,5> coeff;};
class Factors {
    int n, k, max_index=0;
    bool powder;
    vector<array<int,3>> h;
    vector<double> dw, base, f, fpp;
    vector<Image> moving;
    vector<vector<Term>> terms;
    vector<Amp> fixed;
    struct Work {
        vector<cd> phases;
        explicit Work(int m):phases(3*(2*m+1)){}
    };
    // The unavoidable transcendental calls now scale with atoms, not hkl x atoms.
    // Periodic reseeding prevents a long recurrence from accumulating round-off.
    static void powers(cd *w, double x, int m) {
        x=std::remainder(x,1.)*tau;
        const cd z(std::cos(x),std::sin(x));
        w[0]={1.,0.};
        for(int j=1;j<=m;++j) {
            const cd prev=w[j-1];
            w[j]=(j%64==0) ? cd(std::cos(j*x),std::sin(j*x)) :
                    cd(prev.real()*z.real()-prev.imag()*z.imag(),
                       prev.real()*z.imag()+prev.imag()*z.real());
            w[-j]=std::conj(w[j]);
        }
    }
    void accumulate(const Image &op, const double* delta, Amp *F, Amp *J, Work &w) const {
        const int i=op.site;
        double v[5]; std::copy_n(&base[5*i],5,v);
        if(delta) for(const auto &p:terms[i])
            for(int j=0;j<5;++j) v[j]+=p.coeff[j]*delta[p.column];
        require(v[3]>=-1e-12 && v[3]<=1.+1e-12 && v[4]>=-1e-12,"invalid occupancy or Uiso");
        const int pitch=2*max_index+1;
        cd *x=w.phases.data()+max_index,*y=x+pitch,*z=y+pitch;
        for(int a=0;a<3;++a) {
            const double *r=&op.r[a*3];
            powers(x+a*pitch,r[0]*v[0]+r[1]*v[1]+r[2]*v[2]+op.t[a],max_index);
        }
        const double *real=&f[size_t(i)*n], imag=fpp[i];
        const double du=v[4]-base[5*i+4];
        for(int j=0;j<n;++j) {
            auto [u,vv,l]=h[j];
            const cd xx=x[u], yy=y[vv], zz=z[l];
            const double xy_r=xx.real()*yy.real()-xx.imag()*yy.imag();
            const double xy_i=xx.real()*yy.imag()+xx.imag()*yy.real();
            const double ar=xy_r*zz.real()-xy_i*zz.imag();
            const double ai=xy_i*zz.real()+xy_r*zz.imag();
            double tf=1.;
            if(op.aniso) {
                const auto &a=op.ustar;
                const double hu=u,kv=vv,wl=l;
                tf=std::exp(-2*pi*pi*(hu*hu*a[0]+kv*kv*a[1]+wl*wl*a[2]+
                                      2*(hu*kv*a[3]+hu*wl*a[4]+kv*wl*a[5])));
            } else if(du!=0. || imag!=0.) {
                tf=std::exp(dw[j]*(imag!=0. ? v[4] : du));
            }
            const double re=real[j]*tf, im=imag*tf;
            F[j].add(ar*v[3],ai*v[3],re,im);
            if(!J) continue;
            // Directional derivatives along independent, symmetry-compatible parameters.
            const double hn=u*op.r[0]+vv*op.r[3]+l*op.r[6];
            const double kn=u*op.r[1]+vv*op.r[4]+l*op.r[7];
            const double ln=u*op.r[2]+vv*op.r[5]+l*op.r[8];
            for(const auto &p:terms[i]) {
                const auto &e=p.coeff;
                const double phi=tau*v[3]*(hn*e[0]+kn*e[1]+ln*e[2]);
                const double amp=e[3]+v[3]*dw[j]*e[4];
                J[size_t(p.column)*n+j].add(amp*ar-phi*ai,amp*ai+phi*ar,re,im);
            }
        }
    }
public:
    // xyz, occupancy, Uiso are chemical ASU values. A special site occurs once per
    // distinct image. Each orbit row is [site, R(9), t(3), transformed U*(6), flag].
    Factors(const I &hkl,const D &s2,const D &atoms,const D &orbits,
            const D &f0,const D &anom,const D &directions,bool average,bool cache):powder(average) {
        check(hkl,{-1,3}); check(atoms,{-1,5});
        require(hkl.shape(0)>0 && hkl.shape(0)<100000000 && atoms.shape(0)>0 &&
                atoms.shape(0)<1000000,"empty or oversized crystal");
        n=int(hkl.shape(0)); const int m=int(atoms.shape(0));
        check(s2,{n}); check(orbits,{-1,20}); check(f0,{m,n}); check(anom,{m}); check(directions,{m,5,-1});
        require(directions.shape(2)<100000,"too many directions");
        k=int(directions.shape(2));
        base.assign(atoms.data(),atoms.data()+5*m); terms.resize(m);
        f.assign(f0.data(),f0.data()+size_t(m)*n); fpp.assign(anom.data(),anom.data()+m);
        fixed.resize(n); h.resize(n); dw.resize(n);
        for(int j=0;j<n;++j) {
            require(s2.data()[j]>=0,"invalid reciprocal length");
            dw[j]=-biso*s2.data()[j];
            for(int a=0;a<3;++a) {
                const int q=hkl.data()[3*j+a];
                require(q>=-100000 && q<=100000,"hkl index out of range");
                max_index=std::max(max_index,std::abs(q)); h[j][a]=q;
            }
        }
        for(int i=0;i<m;++i) for(int a=0;a<k;++a) {
            Term p{a,{}}; bool moving_site=false;
            for(int c=0;c<5;++c) {
                p.coeff[c]=directions.data()[(size_t(i)*5+c)*k+a];
                moving_site|=(p.coeff[c]!=0.);
            }
            if(moving_site) terms[i].push_back(p);
        }
        vector<bool> prepared(m,false);
        Work w(max_index);
        for(py::ssize_t j=0;j<orbits.shape(0);++j) {
            auto a=orbits.data()+20*j;
            require(a[0]>=0 && a[0]<m && std::floor(a[0])==a[0],"bad site index");
            const int i=int(a[0]);
            Image op; op.site=i;
            std::copy_n(a+1,9,op.r.begin()); std::copy_n(a+10,3,op.t.begin());
            std::copy_n(a+13,6,op.ustar.begin()); op.aniso=a[19]!=0.;
            if(!prepared[i] && !op.aniso && fpp[i]==0.) {
                for(int r=0;r<n;++r) f[size_t(i)*n+r]*=std::exp(dw[r]*base[i*5+4]);
                prepared[i]=true;
            }
            if(!op.aniso || base[i*5+4]==0.) {
                if(op.aniso) for(const auto &t:terms[i])
                    require(!t.coeff[4],"cannot vary Uiso of an anisotropic site");
            } else throw std::invalid_argument("simultaneous isotropic and anisotropic ADP");
            if(cache && terms[i].empty()) accumulate(op,nullptr,fixed.data(),nullptr,w);
            else moving.push_back(op);
        }
    }
    D solve(const D &initial,const D &limits,const D &gram,const D &cross,
            double yy,double tol,int steps) const {
        require(k>0 && k<=8 && n<=256 && yy>0 && tol>0 && steps>0,"invalid small solve");
        check(initial,{-1,k});check(limits,{2,k});check(gram,{n,n});check(cross,{n});
        require(initial.shape(0)<100000000,"too many candidates");
        const int count=int(initial.shape(0)); D out({count,k+2});
        const auto *in=initial.data(),*lo=limits.data(),*hi=lo+k,*G=gram.data(),*b=cross.data();
        auto result=out.mutable_data();
        for(int i=0;i<count*k;i++)
            require(in[i]>=lo[i%k] && in[i]<=hi[i%k] && hi[i%k]>lo[i%k],"invalid initial value or bounds");
        py::gil_scoped_release unlock;
        #pragma omp parallel num_threads(cpu_count) if(count>2)
        {
            Work w(max_index);
            vector<Amp> a(n),jac(n*k);
            vector<double> fj((k+1)*n),weighted(n);
            double mm[100];
            #pragma omp for schedule(static)
            for(int q=0;q<count;++q) {
                SmallLM lm;
                lm.init(in+size_t(q)*k,k);
                int it=0;
                for(;it<steps && lm.status==0;++it) {
                    std::copy(fixed.begin(),fixed.end(),a.begin());
                    std::fill(jac.begin(),jac.end(),Amp{});
                    try {
                        for(const auto &op:moving) accumulate(op,lm.trial,a.data(),jac.data(),w);
                    } catch(const std::invalid_argument&) {lm.status=-1;break;}
                    for(int t=0;t<n;++t) {
                        fj[t]=a[t].product(a[t],powder);
                        for(int p=0;p<k;++p) fj[(p+1)*n+t]=2.*jac[p*n+t].product(a[t],powder);
                    }
                    for(int i=0;i<=k;++i) {
                        std::fill(weighted.begin(),weighted.end(),0.);
                        double dot=0.;
                        for(int u=0;u<n;++u) {
                            double x=fj[i*n+u]; dot+=x*b[u];
                            for(int t=0;t<n;++t) weighted[t]+=x*G[u*n+t];
                        }
                        mm[i*10+k+1]=dot;
                        for(int j=0;j<=i;++j) {
                            double v=0.;
                            for(int t=0;t<n;++t) v+=weighted[t]*fj[j*n+t];
                            mm[i*10+j]=mm[j*10+i]=v;
                        }
                    }
                    lm.step(mm,lo,hi,k,yy,tol);
                }
                auto row=result+size_t(q)*(k+2);
                std::copy_n(lm.x,k,row);row[k]=lm.status;row[k+1]=it;
            }
        }
        return out;
    }
    // Parallelize candidates, not atoms. Every worker uses a private phase table
    // and preserves a fixed summation order, independent of OpenMP scheduling.
    D batch(const D &deltas) const {
        check(deltas,{-1,k});
        require(deltas.shape(0)>0 && deltas.shape(0)<100000000,"bad candidate count");
        const int count=int(deltas.shape(0)); D intens({count,n});
        const auto *input=deltas.data(); auto *out=intens.mutable_data();
        int invalid=0;
        {
            py::gil_scoped_release unlock;
            #pragma omp parallel num_threads(cpu_count) if(count>1 && double(n)*count*std::max<size_t>(1,moving.size())>50000) reduction(max:invalid)
            {
                Work w(max_index); vector<Amp> val(n);
                #pragma omp for schedule(static)
                for(int i=0;i<count;++i) {
                    std::copy(fixed.begin(),fixed.end(),val.begin());
                    try {
                        for(const auto &s:moving)
                            accumulate(s,input+size_t(i)*k,val.data(),nullptr,w);
                    } catch(const std::invalid_argument&) {invalid=1;continue;}
                    for(int j=0;j<n;++j) out[size_t(i)*n+j]=val[j].product(val[j],powder);
                }
            }
        }
        require(!invalid,"candidate outside occupancy or Uiso bounds");
        return intens;
    }
    py::tuple evaluate(const D &delta, bool derivative) const {
        check(delta,{k});
        D intens(n),jac({derivative?k:0,n});
        {
            py::gil_scoped_release unlock;
            Work w(max_index);
            vector<Amp> val(fixed),dv(derivative ? size_t(n)*k : 0);
            for(const auto &s:moving) accumulate(s,delta.data(),val.data(),dv.empty()?nullptr:dv.data(),w);
            for(int j=0;j<n;++j) intens.mutable_data()[j]=val[j].product(val[j],powder);
            if(derivative) for(int p=0;p<k;++p) for(int j=0;j<n;++j) {
                const auto offset=size_t(p)*n+j;
                jac.mutable_data()[offset]=2*val[j].product(dv[offset],powder);
            }
        }
        return py::make_tuple(intens,jac);
    }
};
static void register_factors(py::module_ &m) {
    py::class_<Factors>(m,"Factors")
        .def(py::init<const I&,const D&,const D&,const D&,const D&,const D&,const D&,bool,bool>())
        .def("solve",&Factors::solve)
        .def("batch",&Factors::batch)
        .def("evaluate",&Factors::evaluate,py::arg("delta"),py::arg("derivative")=false);
}
