#pragma once
#include "eddies.hpp"
namespace vox {
// Temporally correlated perturbations of the transglottal load. Unit-variance
// Ornstein-Uhlenbeck processes are integrated at the tissue time step. These
// are small mechanical perturbations, never additive output noise.
struct OU {
    double y=0.,a,b;
    explicit OU(double tau) {
        a=std::exp(-2.*dt/tau);
        b=std::sqrt(1.-a*a);
    }
    double tick(Random &r) { y=a*y+b*r.sample(); return y; }
};
struct LaryngealNoise {
    Random rng;
    OU pressure{.0013},stiffness{.0034},leak{.0055};
    explicit LaryngealNoise(uint64_t seed):rng{seed^0x9E3779B97F4A7C15ull}{}
    double pressure_fluctuation(){return pressure.tick(rng);}
    double tension_fluctuation(){return stiffness.tick(rng);}
    double area_fluctuation(){return leak.tick(rng);}
};
} // namespace vox
