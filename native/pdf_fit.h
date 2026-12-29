// Persistent real FFT plan. Parallelism is across derivative rows or
// candidates, not nested inside short transforms.
#define POCKETFFT_NO_MULTITHREADING
#include "vendor/pocketfft_hdronly.h"
class PDFBand {
    int n,first,count,pad,low,high;
    bool sine;
    vector<double> taper, response;
    std::unique_ptr<pocketfft::detail::pocketfft_r<double>> fourier;
    std::unique_ptr<pocketfft::detail::T_dst1<double>> dst;
public:
    PDFBand(int n_,int first_,int count_,int pad_,int low_,int high_,const D &window,const D &amplitude)
        :n(n_),first(first_),count(count_),pad(pad_),low(low_),high(high_),sine(window.size()>0){
        require(n>=2 && n<=2000000 && first>=0 && count>0 &&
            first<=n-count && low>=0 && high>=low && pad>=0 && pad<=8388608,"invalid PDF band");
        if(amplitude.size()) {
            require(sine,"a Q response requires a sine transform");
            check(amplitude,{n});
            response.assign(amplitude.data(),amplitude.data()+n);
        }
        if(sine) {
            require(low<high && high<=n && pad==0,"invalid sine window");
            check(window,{n});
            taper.assign(window.data(),window.data()+n);
            dst=std::make_unique<pocketfft::detail::T_dst1<double>>(n);
        }else if(pad){
            require(pad>=n-first && high>0 && high<=pad/2+1 && low==0,"invalid FFT window");
            fourier=std::make_unique<pocketfft::detail::pocketfft_r<double>>(pad);
        }
    }
    void filter(double *in,double *out,double *work)const {
        if(sine) {
            for(int i=0;i<n;i++) in[i]*=taper[i];
            dst->exec(in,1.,false,1,false);
            std::fill_n(in,low,0.);
            std::fill(in+high,in+n,0.);
            if(!response.empty()){
                #pragma omp simd
                for(int i=low;i<high;i++)in[i]*=response[i];
            }
            dst->exec(in,1./(2.*(n+1)),false,1,false);
            std::copy_n(in+first,count,out);
        }else if(pad) {
            std::copy_n(in+first,n-first,work);
            std::fill(work+n-first,work+pad,0.);
            fourier->exec(work,1.,true);
            // Packed real FFT: DC, Re(1), Im(1), ... , Nyquist.
            std::fill(work+std::min(pad,2*high-1),work+pad,0.);
            fourier->exec(work,1./pad,false);
            std::copy_n(work,count,out);
        }else std::copy_n(in+first,count,out);
    }

    D envelope(const D &base,const D &p,double dr,const D &y,const D &w)const {
        check(base,{n});check(p,{-1,2});
        const bool score=y.size()>0;
        check(y,{score?count:0});check(w,{y.size()});
        require(dr>0 && p.shape(0)>0 && p.shape(0)<50000000 &&
            (score||double(count)*p.shape(0)<=5.e7),"invalid envelope batch");
        for(int i=0;i<p.size();i++)require(p.data()[i]>=0.,"invalid envelope parameter");
        double norm=0.;
        for(int i=0;i<y.size();i++){
            require(w.data()[i]>=0.,"negative weight");
            norm+=w.data()[i]*y.data()[i]*y.data()[i];
        }
        require(!score||norm>0.,"unidentified PDF amplitude");
        const int batch=int(p.shape(0));
        D ret({batch,score?2:count});
        const int workers=std::max(1,std::min({batch,cpu_count,32000000/(n+count+pad)}));
        double *out=ret.mutable_data();
        const double *fixed=base.data(),*params=p.data(),*obs=y.data(),*wt=w.data();
        {
            py::gil_scoped_release unlock;
            #pragma omp parallel num_threads(workers) if(workers>1)
            {
                vector<double> row(n),curve(count),work(pad);
                #pragma omp for schedule(static)
                for(int b=0;b<batch;b++){
                    const double q=params[2*b],d=params[2*b+1];
                    for(int i=0;i<n;i++){
                        const double r=(i+1.)*dr,t=d>0.?r/d:0.;
                        row[i]=t>=1.?0.:fixed[i]*std::exp(-.5*q*q*r*r)*(1.+.5*t)*(1.-t)*(1.-t);
                    }
                    double *a=score?curve.data():out+size_t(b)*count;
                    filter(row.data(),a,work.data());
                    if(score) {
                        double xy=0.,xx=0.;
                        #pragma omp simd reduction(+:xy,xx)
                        for(int i=0;i<count;i++){
                            double v=wt[i]*a[i];
                            xy+=v*obs[i];xx+=v*a[i];
                        }
                        double amp=xx>0.?std::max(0.,xy/xx):0.;
                        out[b*2]=100.*std::sqrt(std::max(0.,1.-amp*xy/norm));
                        out[b*2+1]=amp;
                    }
                }
            }
        }
        return ret;
    }

    py::tuple fit(const D &records,const D &meta0,const D &axes,const D &base,
               const D &initial,const D &lower,const D &upper,const D &observed,const D &weight,
               double dr,int iterations,double tol)const {
        check(base,{-1});check(observed,{count});check(weight,{count});
        require(base.size()>0 && base.size()<=PAIR_K && dr>0. && std::isfinite(dr),"invalid PDF fit");
        const int k=int(base.size()),q=k+1,width=1+4*q;
        check(records,{-1,width});check(meta0,{q,PAIR_WIDTH});check(axes,{k,3});
        check(initial,{k});check(lower,{k});check(upper,{k});
        require(records.shape(0)>0 && records.shape(0)<10000000,"invalid pair count");
        double norm=0.;
        const int m=int(records.shape(0));
        const double *obs=observed.data(),*w=weight.data(),*v0=base.data(),*pair=records.data();
        for(int i=0;i<count;i++){
            require(w[i]>=0.,"negative weight");
            norm+=w[i]*obs[i]*obs[i];
        }
        ProfileSteps lm(k,initial.data(),lower.data(),upper.data(),norm,norm,iterations,tol);
        D normal({q,q+1}),curve(count),parameters(k);
        const int size=q*n;
        const int workers=std::max(1,std::min({cpu_count,std::max(q,m/48),32000000/(size+2*n+pad)}));
        auto *accepted=normal.mutable_data(),*calc=curve.mutable_data();
        const double *ref=meta0.data(),*movement=axes.data();
        {
            py::gil_scoped_release unlock;
            vector<double> partial(size_t(workers)*size),scratch(size_t(workers)*(pad+2*n));
            vector<double> pred(size_t(q)*count),weighted(size_t(q)*count);
            vector<int> ii,jj;
            for(int i=0;i<q;i++)for(int j=i;j<=q;j++){
                ii.push_back(i);jj.push_back(j);
            }
            double P[(PAIR_K+1)*(PAIR_K+2)],delta[PAIR_K],meta[(PAIR_K+1)*PAIR_WIDTH];
            const int np=int(ii.size());
            bool more;
            do {
                for(int j=0;j<k;j++)delta[j]=lm.trial[j]-v0[j];
                for(int j=0;j<q;j++)pair_meta(j,k,ref,movement,delta,meta);
                int bad=0;
                // Each worker owns its real-space density and derivatives.
                // Reduction order is fixed for a given thread count.
                std::fill(partial.begin(),partial.end(),0.);
                #pragma omp parallel num_threads(workers) if(workers>1) reduction(max:bad)
                {
                    int thread=0;
#ifdef _OPENMP
                    thread=omp_get_thread_num();
#endif
                    double *y=partial.data()+thread*size;
                    double *d1=scratch.data()+thread*(pad+2*n),*d2=d1+n;
                    #pragma omp for schedule(static)
                    for(int j=0;j<m;j++){
                        Shell z;
                        if(!setup_pair(z,pair+size_t(j)*width,meta,delta,k,n,dr)){
                            bad=1;continue;
                        }
                        if(z.first>=z.end)continue;
                        for(int i=z.first;i<z.end;i++){
                            const double t=((i+1.)*dr-z.center)*z.inv;
                            const double a=z.area*std::exp(-.5*t*t);
                            y[i]+=a;
                            d1[i]=a*t*z.inv;
                            d2[i]=a*(t*t-1.);
                        }
                        for(int a=0;a<k;a++){
                            const double dc=z.dc[a],dl=z.dl[a];
                            if(dc==0. && dl==0.)continue;
                            double *dest=y+(a+1)*n;
                            for(int i=z.first;i<z.end;i++)dest[i]+=dc*d1[i]+dl*d2[i];
                        }
                    }
                    #pragma omp for schedule(static)
                    for(int i=0;i<n;i++){
                        for(int u=1;u<workers;u++)for(int a=0;a<q;a++)
                            partial[a*n+i]+=partial[u*size+a*n+i];
                        finish_pair(i,n,k,dr,meta,partial.data());
                    }
                    #pragma omp for schedule(static)
                    for(int row=0;row<q;++row) {
                        double *dest=pred.data()+row*count;
                        filter(partial.data()+row*n,dest,d1);
                        for(int j=0;j<count;j++) weighted[row*count+j]=dest[j]*w[j];
                    }
                    #pragma omp for schedule(static)
                    for(int a=0;a<np;++a) {
                        int i=ii[a],j=jj[a];
                        const double *p=weighted.data()+i*count,*r=j==q?obs:pred.data()+j*count;
                        double product=0.;
                        #pragma omp simd reduction(+:product)
                        for(int l=0;l<count;l++)product+=p[l]*r[l];
                        P[i*(q+1)+j]=product;
                        if(j!=q)P[j*(q+1)+i]=product;
                    }
                }
                more=lm.advance(bad?nullptr:P,q+1);
                if(lm.fresh) {
                    std::copy_n(P,q*(q+1),accepted);
                    std::copy_n(pred.data(),count,calc);
                }
            }while(more);
        }
        std::copy_n(lm.x,k,parameters.mutable_data());
        return py::make_tuple(parameters,normal,curve,lm.status,lm.evaluations);
    }
};
static void register_band(py::module_ &m) {
    py::class_<PDFBand>(m,"PDFBand")
        .def(py::init<int,int,int,int,int,int,const D &,const D &>())
        .def("envelope",&PDFBand::envelope)
        .def("fit",&PDFBand::fit);
}

