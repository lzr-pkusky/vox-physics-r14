#pragma once
// Feed free shear layers from the *existing* positive glottal kinetic drop.
// A vanishing coherent waveform need not imply zero non-periodic flux. The
// input is limited by both the cycle-average unrepresented flow and a causal
// instantaneous reserve. The separate breath supply continues to pay for its
// own turbulence. No pressure source is created if every jet control is off.
#ifndef VOX_SHEAR_SHARE
#define VOX_SHEAR_SHARE 0.
#endif
namespace vox {
struct Partition {
    double share{}, discretionary_w{};
    inline double step(double kin, double raw, double coherent, double breathing,
                       double represented, double pre, double advected, double lung) {
        constexpr double mix=VOX_SHEAR_SHARE;
        static_assert(mix>=0. && mix<=1.);
        if constexpr (mix>0.) {
            double remaining=0.;
            if(lung>0. && raw>0. && kin>0.) {
                const double positive=std::max(0.,breathing);
                const double mean=std::max(0.,pre-advected-positive)/(pre+1.e-12);
                const double instant=std::max(0.,raw-coherent-positive)/(raw+1.e-12);
                const double unused=std::min({1.-represented,mean,instant});
                // The strongest effect is in intervals where a pressure-driven
                // glottal jet is present while coherent participation fades.
                const double f=clamp(1.-represented/.050,0.,1.);
                remaining=mix*unused*f*f*(3.-2.*f);
            }
            share=remaining;
            discretionary_w=remaining*kin;
        }
        return represented*kin+discretionary_w;
    }
};
} // namespace vox
