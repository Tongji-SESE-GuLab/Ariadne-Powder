#include "../src/powdercore/index_kernel.h"

template<int dim>
static void index_range(int tasks,int block,const D& seeds,const I& rows,int small,const D& obs,
        const D& tolerance,const D& limits,double *best) {
    const int nb=int(seeds.shape(0)),nr=int(rows.shape(0)),no=int(obs.size());
    auto *s=seeds.data(), *o=obs.data(),*t=tolerance.data(),*l=limits.data();
    auto *p=rows.data();
    int blocks=1+(tasks-1)/block;
    #pragma omp parallel for num_threads(cpu_count) if(tasks>20000) schedule(static)
    for(int b=0;b<blocks;b++) {
        double *out=best+size_t(b)*(dim+1);
        std::fill_n(out,dim+1,0.);
        for(int i=b*block;i<std::min(tasks,b*block+block);++i) {
            double v[4]={};
            double score=metric_hypothesis<dim>(i,s,nb,p,nr,small,o,t,no,l,v);
            if(score>out[0]) {
                out[0]=score;
                std::copy_n(v,dim,out+1);
            }
        }
    }
}
static D index_metrics(const D &seeds,const I &rows,int small,const D &obs,const D &tol,const D &limits,
                       int block) {
    check(seeds,{-1,-1});const int dim=int(seeds.shape(1));
    check(rows,{-1,dim});check(obs,{-1});check(tol,{obs.size()});check(limits,{6});
    require(dim>0 && dim<=4 && small>0 && small<=rows.shape(0) && seeds.shape(0)>0 &&
            block>0 && block<=8192 && obs.size()>=dim && obs.size()<=32,"invalid indexing dimensions");
    int tasks=int(seeds.shape(0));
    for(int i=0;i<dim;++i) {
        require(tasks<2000000000/small,"index search too large");
        tasks*=small;
    }
    D out({1+(tasks-1)/block,dim+1});
    auto *b=out.mutable_data();
    py::gil_scoped_release unlock;
    switch(dim) {
        case 1:index_range<1>(tasks,block,seeds,rows,small,obs,tol,limits,b);break;
        case 2:index_range<2>(tasks,block,seeds,rows,small,obs,tol,limits,b);break;
        case 3:index_range<3>(tasks,block,seeds,rows,small,obs,tol,limits,b);break;
        case 4:index_range<4>(tasks,block,seeds,rows,small,obs,tol,limits,b);break;
    }
    return out;
}
