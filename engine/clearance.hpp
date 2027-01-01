#pragma once
#include "eddies.hpp"
#ifndef VOX_CLEARANCE
#define VOX_CLEARANCE .10
#endif
namespace vox {
// Reserve a part of the pressure-driven glottal flow that the coherent
// oscillator channel does not deliver. A volume buffer keeps this slow
// component from duplicating individual glottal pulses.
struct Clearance {
    double rate=VOX_CLEARANCE,tau=.0024;
    double a{},b{},d{};
    double feed{},rejected{},sent{};
    static inline double fade(double q,double lo,double hi) {
        const double z=clamp((q-lo)/(hi-lo),0.,1.);
        return z*z*(3.-2.*z);
    }
    inline double volume_m3() const {return tau*(a+b+d);}
    inline double step(const double* c,double raw,double coherent,double steady,
                       double abduction,double inspiration,int mode) {
        feed=rejected=sent=0.;
        // A pressure-driven fricative requires a narrow, unsealed anterior
        // constriction, a free outlet and a present oral excitation.
        if (!(mode&3) && c[3]<.004 && c[1]>90. && c[37]<.22 && c[35]>.13 && abduction<.94) {
            double slit=c[4+26];
            for (int i=27;i<=30;i++)slit=std::min(slit,c[4+i]);
            double turbulence=0.;
            for (int k=0;k<S;k++) if (sites[k].pos>=23)
                turbulence+=sq(c[4+DIM+k]);
            double q=fade(slit,.05,.10)*(1.-fade(slit,.24,.46));
            q*=fade(c[35],.13,.33)*(1.-fade(c[37],.07,.22));
            q*=fade(c[1],90.,260.)*(1.-fade(c[3],.00010,.004));
            q*=fade(turbulence,3.e-14,2.e-12)*(1.-fade(abduction,.45,.94));
            q*=1.-fade(steady,1.5e-6,18.e-6);
            feed=rate*q*std::max(0.,raw-coherent-std::max(0.,steady));
        }
        // Backward Euler in sequence. dt*(feed - sent - rejected) equals
        // the change in volume in the three serial reservoirs.
        if(feed==0. && a+b+d<1.e-18) {
            rejected=volume_m3()/dt;
            a=b=d=0.;
            return 0.;
        }
        const double k=dt/(tau+dt);
        a+=k*(feed-a);
        b+=k*(a-b);
        d+=k*(b-d);
        const double permit=fade(c[1],0.,90.)*(1.-fade(inspiration,0.,.3));
        sent=d*permit;
        rejected=d-sent;
        return sent;
    }
};
} // namespace vox
