// Joint host/device reflection kernel. Coordinates and their tangent vectors
// are already mapped onto the distinct physical images of the asymmetric unit.
#ifdef __CUDACC__
#define PC_BRAGG __device__ __forceinline__
#else
#define PC_BRAGG inline
#endif
PC_BRAGG void bragg_one(int hindex,int n,int no,int k,
      const int *h,const double *mult,const double *table,const int *site,
      const double *state,const double *direction,const double *cell,
      const double *inst,double *peaks,double *a,double *shape) {
    const double radian=.017453292519943295769;
    const double tau=6.2831853071795864769;
    const int j=hindex;
    double u=h[j],v=h[n+j],w=h[2*n+j];
    const double products[]={u*u,v*v,w*w,u*v,u*w,v*w};
    double s2=0.;
    for(int t=0;t<6;t++) s2+=cell[t]*products[t];
    // Coefficients are pre-scaled by 1/4. Last column holds 1/V or dlogV.
    const double theta=asin(inst[0]*sqrt(s2));
    const double pos=2*(theta-inst[9]*cos(theta))/radian+inst[1],p=pos*radian;
    const double st=sin(.5*p),ct=cos(.5*p),t=st/ct,sec=1./ct;
    const double pol=1.-inst[8]*sin(p)*sin(p);
    const double lp=mult[j]*cell[6]*pol/(2.*st*st*ct);
    const double dlp=radian*(.5*t-1./t-inst[8]*sin(2.*p)/pol);
    const double sig=inst[2]*t*t+inst[3]*t+inst[4];
    const double gam=inst[5]*sec+inst[6]*t+inst[7];
    const double dsg=.5*radian*(2.*inst[2]*t+inst[3])*(1.+t*t);
    const double dga=.5*radian*(inst[5]*sec*t+inst[6]*(1.+t*t));
    peaks[j]=pos;peaks[n+j]=sig;peaks[2*n+j]=gam;
    const double thermal=-2.*tau*tau;
    double real=0.,imag=0.,xr=0.,xi=0.,sq_r=0.,sq_i=0.,sq_x=0.,sq_y=0.;
    // Each ASU site occurs in contiguous orbit order. Expensive form factors
    // are evaluated once per site, even if its orbit has many images.
    double rpart[16]={},ipart[16]={},xpart[16]={},ypart[16]={};
    int prev=-1;
    double f=0.,g=0.,df=0.,dg=0.;
    for(int i=0;i<no;i++) {
        const double *x=state+5*i;
        const int s=site[i];
        if(prev!=s) {
            const double *co=table+10*s;
            f=co[8];df=0.;
            for(int t0=0;t0<4;t0++) {
                const double term=co[t0]*exp(-co[t0+4]*s2);
                f+=term; df-=co[t0+4]*term;
            }
            const double atten=exp(thermal*s2*x[4]);
            f*=atten;g=co[9]*atten;
            df=df*atten+thermal*x[4]*f;dg=thermal*x[4]*g;
            prev=s;
        }
        const double phase=tau*(u*x[0]+v*x[1]+w*x[2]);
        const double c=cos(phase),sine=sin(phase),re=x[3]*c,im=x[3]*sine;
        real+=re*f;imag+=im*f;xr+=re*g;xi+=im*g;
        sq_r+=re*df;sq_i+=im*df;sq_x+=re*dg;sq_y+=im*dg;
        for(int z=0;z<k;z++) {
            const double *d=direction+(z*no+i)*5;
            if(d[0]==0. && d[1]==0. && d[2]==0. && d[3]==0. && d[4]==0.) continue;
            const double da=d[3]+x[3]*thermal*s2*d[4];
            const double dp=x[3]*tau*(u*d[0]+v*d[1]+w*d[2]);
            const double rr=c*da-sine*dp,ii=sine*da+c*dp;
            rpart[z]+=rr*f;ipart[z]+=ii*f;xpart[z]+=rr*g;ypart[z]+=ii*g;
        }
    }
    const double intensity=real*real+imag*imag+xr*xr+xi*xi;
    const double dint=2.*(real*sq_r+imag*sq_i+xr*sq_x+xi*sq_y);
    a[j]=lp*intensity;
    for(int z=0;z<k;z++) {
        const double *metric=cell+(z+1)*7;
        const double *di=inst+(z+1)*10;
        double ds2=0.;
        for(int t1=0;t1<6;t1++) ds2+=metric[t1]*products[t1];
        const double dp=di[1]+(1.+inst[9]*sin(theta))*tan(theta)*ds2/(s2*radian)-2.*di[9]*cos(theta)/radian;
        const double df2=dint*ds2+2.*(rpart[z]*real+ipart[z]*imag+xpart[z]*xr+ypart[z]*xi);
        a[(z+1)*n+j]=lp*(df2+intensity*(dlp*dp-metric[6]));
        shape[3*z*n+j]=dp;
        shape[(3*z+1)*n+j]=dsg*dp+di[2]*t*t+di[3]*t+di[4];
        shape[(3*z+2)*n+j]=dga*dp+di[5]*sec+di[6]*t+di[7];
    }
}
#undef PC_BRAGG
