#pragma once
#include "leapfrog.hpp"
#define VOX_SHEAR_SHARE 0.14
#define VOX_INHALE_LIMIT 0.2
#include "partition.hpp"
#include "inhalation.hpp"

namespace vox {
// Intercept a small part of the jet's irreversible kinetic drop. The same
// joules must be deducted from heat in any combined ledger. Do not add
// this supply a second time to the work done by the lungs.
#ifndef VOX_SCATTER
#define VOX_SCATTER .032
#endif
#ifndef VOX_STORE_MS
#define VOX_STORE_MS 3.8
#endif
#ifndef VOX_BUDGET
#define VOX_BUDGET 1
#endif
#ifndef VOX_DWELL_MS
#define VOX_DWELL_MS .18
#endif
#ifndef VOX_RESP_RESERVE
#define VOX_RESP_RESERVE .09
#endif
constexpr int portLogSize=14;
struct Budget {
    Partition partition{};
    double pool=0.,in=0.,out=0.,loss=0.,gain=1.,available=0.;
    double preMean=0.,heardMean=0.,workMean=0.;
    double demand=0.,opening=0.;
    // For given present state and anatomy, the next flow is affine in the
    // instantaneous dipole pressure. The midpoint port work is A*g²+B*g.
    // There are no forcing sites at q[1] or q[sg+1]. The glottal Norton
    // source and the implicit parallel conductance share both end nodes.
    static inline void coefficients(const Dynamics &d,double drive,
                                    const double *force,double &A,double &B) {
        const double k=d.stepP[0]+d.stepP[sg];
        auto flow=[&d](int i) {return d.alpha[i]*d.q[i]+d.beta[i]*(d.p[i-1]-d.p[i]);};
        auto wall=[&d](int i) {
            return d.wallarea[i]*(d.va[i]*d.v[i]+d.vb[i]*(d.p[i]-d.k[i]*d.x[i]));
        };
        const double change=d.stepP[0]*(drive-flow(1)-wall(0))
                           -d.stepP[sg]*(-drive-flow(sg+1)-wall(sg));
        const double coeff=zref*(1.-k*d.g);
        A=coeff*.5*k*sq(force[0]);
        B=coeff*(d.p[0]-d.p[sg]+.5*change)*force[0];
        for(int i=1;i<N;i++){
            const double f=force[i];
            A+=.5*zref*sq(f)*d.beta[i];
            B+=.5*zref*f*(d.q[i]+flow(i));
        }
    }
    inline void step(const Dynamics &d, double coherent, double breath,
                     double rawFlow, double kinetic, double respiratoryDrop,
                     double* force,bool noisy,double lung=0.) {
        constexpr double tau=VOX_STORE_MS*.001;
        constexpr double fraction=VOX_SCATTER;
        constexpr double a=dt/(.002+dt);
        preMean+=a*(std::max(0.,rawFlow)-preMean);
        heardMean+=a*(std::max(0.,coherent)-heardMean);
        double represented=clamp(heardMean/(preMean+1.e-12),0.,1.);
        available=partition.step(kinetic,rawFlow,coherent,breath,represented,preMean,heardMean,lung)+respiratoryDrop;
        loss=pool/(tau+dt);
        in=fraction*available+inhalation_extra_w(lung,breath,respiratoryDrop,fraction);
        double capacity=std::max(0.,pool/dt-loss+in);
        double A=0.,B=0.;
        gain=1.;
        if(noisy) {
            coefficients(d,coherent+breath,force,A,B);
            // A smooth decline near exhaustion allows air to decay during
            // brief closure. An exact passive projection handles the tail.
            if constexpr(VOX_BUDGET!=0) {
                const double full=std::max(0.,A+B);
                workMean+=a*(full-workMean);
                const double mild=.04*workMean;
                gain=capacity<=0.?0.:std::sqrt(capacity/(capacity+mild+1.e-30));
                if constexpr(VOX_DWELL_MS>0.) {
                    // Turbulence is sustained over a finite eddy lifetime.
                    // Use a pressure-work envelope to reduce excitation
                    // *before* the last integration step spends the store.
                    constexpr double residence=VOX_DWELL_MS*.001;
                    constexpr double memory=dt/(.00034+dt);
                    demand+=memory*(A+std::abs(B)-demand);
                    // A smooth respiratory flow does not alternate with
                    // closure every glottal cycle. The same hard energy bound
                    // is used, with a shorter buffer against fluctuations.
                    const double mixed=heardMean/(heardMean+std::abs(breath)+1.e-12);
                    const double buffer=VOX_RESP_RESERVE+(1.-VOX_RESP_RESERVE)*mixed;
                    const double shed=lung>0.?clamp(partition.share/.015,0.,1.):0.;
                    const double seconds=std::max(residence*buffer,0.38*.001*shed);
                    const double reserve=(demand+1.e-20)*(seconds/dt);
                    const double r=capacity/reserve;
                    const double target=r/(std::sqrt(1.+r*r));
                    // Smooth return after closure; a power-limited fall
                    // is faster. This is internal to the pressure port.
                    const double up=dt/(.00041+dt);
                    const double down=dt/(.000055+dt);
                    opening+=(target>opening?up:down)*(target-opening);
                    gain=opening;
                }
                if(gain*(A*gain+B)>capacity){
                    const double disc=std::sqrt(B*B+4.*A*capacity);
                    // Choose the nonnegative root without cancellation.
                    gain=B>=0. ? 2.*capacity/(B+disc) : (disc-B)/(2.*A);
                    gain=clamp(gain,0.,1.);
                }
                if constexpr(VOX_DWELL_MS>0.)opening=gain;
                for(int i=0;i<N;i++)force[i]*=gain;
            }
        } else if constexpr(VOX_DWELL_MS>0.){
            demand*=1.-dt/(.00034+dt);opening*=1.-dt/(.00041+dt);
        }
        out=gain*(A*gain+B);
        pool=std::max(0.,(pool-dt*loss)+dt*(in-out));
    }
};
} // namespace vox
