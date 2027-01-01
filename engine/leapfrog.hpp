// Time-domain counterpart to airway.hpp. Staggered pressure and flow levels.
// The wall velocity and the reactive radiation branch share the flow time grid.
#pragma once
#include "airway.hpp"

namespace vox {
struct Outlet {
    double qb=0.,ql=0.,a,b,d,e,f;
    void configure(const Cell &last, Rad rad) {
        double r=1./(1./rad.R+dt*.5/rad.L);
        double v=last.L/dt,t=.5*(r+last.R);
        a=(v-t)/(v+t);b=1./(v+t);d=r;
        e=dt*r/rad.L;f=1.-e;
    }
    inline double tick(double p) {
        double old=qb;
        qb=a*qb+b*(p+d*ql);
        ql=f*ql+.5*e*(old+qb);
        return qb;
    }
};
struct Dynamics {
    // Structure of arrays keeps the inner loops vectorizable.
    alignas(64) double p[NP]={},q[NP+1]={},v[NP]={},x[NP]={},rhs[NP];
    double alpha[NP],beta[NP],stepP[NP],wallarea[NP],k[NP],va[NP],vb[NP],g;
    Outlet rad[3];
    double neck[64]={},cheek[64]={},skin=0.;
    int pos=0;
    bool radiate_walls=true;
    void configure(const Anatomy &a) {
        for(int i=0;i<NP;i++){
            if(i!=0&&i!=sg) {
                Series z=a.link(i);
                double d=z.L/dt+.5*z.R;
                beta[i]=1./d;
                alpha[i]=(z.L/dt-.5*z.R)/d;
            }
            const Cell &c=a.c[i];
            stepP[i]=dt/c.Ca;
            wallarea[i]=c.W;
            double m=c.wall.m/dt;double b=.5*c.wall.b;
            k[i]=c.wall.k;
            va[i]=(m-b)/(m+b);vb[i]=1./(m+b);
        }
        g=.5*a.gLeak/(1.+.5*a.gLeak*(stepP[0]+stepP[sg]));
        for(int i=0;i<3;i++)rad[i].configure(a.c[Anatomy::end[i]],a.rad[i]);
    }
    // Apply spatially distributed pressure dipoles at vocal-tract junctions.
    inline double tick(double input, const double *sources=nullptr, int seal=0, double contact=0.) {
        q[0]=input;
        // Special links are evaluated separately; cells on each chain remain contiguous.
        for(int i=1;i<N;i++) q[i]=alpha[i]*q[i]+beta[i]*(p[i-1]-p[i]);
        if(sources)for(int i=1;i<N;i++)q[i]+=beta[i]*sources[i];
        // Optional deliberate oral closures. The occlusion is a dissipative
        // boundary on a single flow link; the air to either side remains live.
        if(seal>0&&seal<N)q[seal]*=1.-contact;
        for(int i : {lf,rf}){
            q[i]=alpha[i]*q[i]+beta[i]*(p[fp]-p[i]);
            for(int j=i+1;j<i+F;j++)q[j]=alpha[j]*q[j]+beta[j]*(p[j-1]-p[j]);
        }
        for(int i : {ln,rn}){
            q[i]=alpha[i]*q[i]+beta[i]*(p[np]-p[i]);
            for(int j=i+1;j<i+B;j++)q[j]=alpha[j]*q[j]+beta[j]*(p[j-1]-p[j]);
        }
        auto tap=[this](int i,int par){q[i]=alpha[i]*q[i]+beta[i]*(p[par]-p[i]);};
        tap(val,vp);tap(lm,ln+8);tap(rm,rn+8);tap(sp,ln+4);
        tap(sl,slp);tap(bc,bcp);
        q[sg]=-input;
        for(int i=sg+1;i<br;i++)q[i]=alpha[i]*q[i]+beta[i]*(p[i-1]-p[i]);
        q[br]=alpha[br]*q[br]+beta[br]*(p[bl-1]-p[br]);
        for(int i=br+1;i<NP;i++)q[i]=alpha[i]*q[i]+beta[i]*(p[i-1]-p[i]);
        double m=rad[0].tick(p[N-1]),nl=rad[1].tick(p[ln+B-1]),nr=rad[2].tick(p[rn+B-1]);
        if(seal==N){
            m*=1.-contact;rad[0].qb=m;rad[0].ql*=1.-contact;
        }
        for(int i=0;i<NP;i++){
            v[i]=va[i]*v[i]+vb[i]*(p[i]-k[i]*x[i]);
            x[i]+=dt*v[i];
            rhs[i]=q[i]-q[i+1]-wallarea[i]*v[i];
        }
        rhs[fp]-=q[lf]+q[rf];rhs[np]-=q[ln]+q[rn];rhs[vp]-=q[val];
        rhs[ln+8]-=q[lm];rhs[rn+8]-=q[rm];rhs[ln+4]-=q[sp];
        // Cancel the contiguous-array next-link term at each physical terminal.
        rhs[N-1]+=q[lf]-m;rhs[rf-1]+=q[rf];rhs[ln-1]+=q[ln];
        rhs[rn-1]+=q[rn]-nl;rhs[val-1]+=q[val]-nr;
        rhs[val]+=q[lm];rhs[lm]+=q[rm];rhs[rm]+=q[sp];
        rhs[sp]+=q[sl];rhs[sl]+=q[bc];rhs[bc]+=q[sg];
        rhs[slp]-=q[sl];rhs[bcp]-=q[bc];
        rhs[bl-1]-=q[br];rhs[br-1]+=q[br];
        double diff=p[0]-p[sg],l0=p[br-1],r0=p[NP-1];
        for(int i=0;i<NP;i++)p[i]+=stepP[i]*rhs[i];
        double leak=g*(diff+p[0]-p[sg]);
        p[0]-=stepP[0]*leak;p[sg]+=stepP[sg]*leak;
        double kl=.5*stepP[br-1]*lungL,kr=.5*stepP[NP-1]*lungR;
        p[br-1]=(p[br-1]-kl*l0)/(1.+kl);
        p[NP-1]=(p[NP-1]-kr*r0)/(1.+kr);
        // Integrate local wall-normal velocity over the neck and cheek
        // surfaces. They already exchange energy with the air column above.
        // Propagate their radiation to the same microphone as mouth and nose.
        if(radiate_walls) {
            double a=0.,b=0.;
            for(int i=0;i<np;i++)a+=wallarea[i]*v[i];
            for(int i=np;i<N;i++)b+=wallarea[i]*v[i];
            pos=(pos+1)&63;neck[pos]=a;cheek[pos]=b;
            skin=neckGain*neck[(pos-neckDelay)&63]+cheekGain*cheek[(pos-cheekDelay)&63];
        }
        return m+nl+nr+skin;
    }
};
} // namespace vox
