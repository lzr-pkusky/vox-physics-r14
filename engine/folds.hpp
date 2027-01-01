#pragma once
// Bilateral pressure-excited body/cover glottis. SI units throughout.
// CHIMERA's airway/network.rs supplies the port model (MIT, Jameson Hodge,
// 2026, see vendor/chimera/LICENSE). The phase-controlled area source in
// sources/glottis.rs is replaced here by twelve tissue state variables.
//
// Physical references:
//   Steinecke & Herzel, JASA 97 (1995), doi:10.1121/1.412061.
//   Story & Titze, JASA 97 (1995), doi:10.1121/1.412234.
//   Alzamendi et al., JASA 151 (2022), doi:10.1121/10.0009169.
//   Bilateral triangular body/cover geometry, PMC11748384, Appendix A.
// This is a reduced-order model. The constants below are effective modal
// parameters for a singing voice, not measurements of the referenced singer.

#include <algorithm>
#include <cmath>

namespace vox {
struct Folds {
    struct Side {
        // Lateral displacement from the resting surface, outward positive.
        double lower_m{}, upper_m{}, body_m{};
        double lower_mps{}, upper_mps{}, body_mps{};
    };
    Side left{}, right{};
    double area_m2{}, posterior_area_m2{}, flow_m3s{}, pressure_pa{};
    double lower_contact{}, upper_contact{}; // fractions of the fold length
    double length_m{.012}, tension{1.0};

    // Calibration at unit tension, in Hz. These are frequencies measured
    // from self-oscillation; this function never returns an audio sample.
    static double reference_hz(double adduction) noexcept {
        constexpr double r[]={
            126.038388,126.661417,127.363096,128.123893,128.931346,129.781854,
            130.693696,131.632702,132.578785,133.533065,134.496362,135.469132,
            136.451629,137.443922,138.445998,139.457637,140.478549,141.508317,
            142.546396,143.592137,144.644755,145.703396,146.767061,147.834641,
            148.904880,149.976462,151.047883,152.117535,153.183701,154.244500,
            155.297957,156.341974,157.374332,158.392418,159.393958,160.376185,
            161.336166,162.271416,163.178340,164.053852,164.894474
        };
        const double j=40.*std::clamp(adduction,0.,1.);
        const int i=std::min(39,int(j));
        const double x=j-i, d=r[i+1]-r[i];
        const double l=i>0 ? .5*(r[i+1]-r[i-1]) : 1.5*d-.5*(r[2]-r[1]);
        const double u=i<39 ? .5*(r[i+2]-r[i]) : 1.5*d-.5*(r[39]-r[38]);
        return r[i]+x*(l+x*(3.*d-2.*l-u+x*(l+u-2.*d)));
    }

    // dt in seconds, target pitch in Hz, nonnegative lung pressure in Pa,
    // adduction in [0,1], and supraglottal back pressure in Pa.
    // Returns the forward volume velocity U in m^3/s. No derivative here.
    double step(double dt, double f0_hz, double drive_pa,
                double adduction, double feedback_pa) noexcept {
        if (!(dt>0.0 && dt<=.001) || !std::isfinite(f0_hz) ||
            !std::isfinite(drive_pa) || !std::isfinite(adduction) ||
            !std::isfinite(feedback_pa)) {
            *this=Folds{};
            return 0.;
        }
        const double f=std::clamp(f0_hz,85.,950.);
        const double a=std::clamp(adduction,0.,1.);
        const double p=std::clamp(drive_pa,0.,2200.);
        const int n=std::max(1,int(std::ceil(dt*96000.-1.e-8)));
        const double h=dt/n;
        if(!initialized_) { pitch_=f; add_=a; initialized_=true; }
        for(int i=0;i<n;++i) {
            // Short control smoothing removes jumps without resetting tissue
            // states on consonants or during pitch transitions.
            pitch_+=(f-pitch_)*(h/(.00036+h));
            add_+=(a-add_)*(h/(.0012+h));
            lung_+=(p-lung_)*(h/(.0012+h));
            if(lung_<1.e-7) lung_=0.;
            const double back=std::clamp(feedback_pa,-.5*lung_,lung_);
            pressure_pa=lung_-back;
            // Small correction to the O(h^2) midpoint dispersion relative
            // to the calibration step at 96 kHz. The target only affects
            // stiffness, damping, effective mass and geometry.
            const double ref=reference_hz(add_);
            const double b=pitch_*h, c=ref/96000.;
            const double q=pitch_/ref*(1.-6.88*(b*b-c*c));
            advance(h,q);
        }
        return flow_m3s;
    }

private:
    // For a straight edge g(s) = g + b*s, 0 <= s <= 1, integrate the
    // open slit and the compressed part of the edge exactly. b is positive.
    struct Edge {
        double contact, width, indent, cube;
        Edge(double g,double b) noexcept {
            contact=std::clamp(-g/b,0.,1.);
            width=(1.-contact)*(g+.5*b*(1.+contact));
            const double d0=-g, d1=d0-b*contact;
            indent=.5*contact*(d0+d1);
            cube=.5*indent*(d0*d0+d1*d1);
        }
    };
    struct Accel { double lo,up,body; };
    struct Surfaces {
        double gap_low,gap_up,tilt,stiff,damp,inv_mass,inv_s2,force;
        double contact_force(const Edge& edge,double v,double k) const noexcept {
            // Series contact springs share the penetration. The contact
            // damper cannot pull separated edges together.
            const double elastic=2.55*k*stiff*(edge.indent+1.4e6*inv_s2*edge.cube);
            return .5*std::max(0.,elastic-.035*damp*edge.contact*v);
        }
        Accel acceleration(const Side& x,double asym,double lo,double up) const noexcept {
            const double dl=x.lower_m-x.body_m, du=x.upper_m-x.body_m;
            const double kn=stiff*asym, c=1.6e5*inv_s2;
            const double fl=80.*kn*dl*(1.+c*dl*dl)+.0092*damp*(x.lower_mps-x.body_mps);
            const double fu=8.*kn*du*(1.+c*du*du)+.0145*damp*(x.upper_mps-x.body_mps);
            const double fb=590.*kn*x.body_m*(1.+c*x.body_m*x.body_m)+.126*damp*x.body_mps;
            const double fc=24.5*kn*(x.lower_m-x.upper_m);
            // Equal/opposite internal forces; only the cover sees air or contact.
            return {(lo-fl-fc)*(inv_mass/125.e-6),
                    (up-fu+fc)*(inv_mass/25.e-6),
                    (fl+fu-fb)*(inv_mass/340.e-6)};
        }
        void evaluate(const Side& l,const Side& r,Accel& al,Accel& ar,
                      Edge& low,Edge& up) const noexcept {
            low=Edge(gap_low+l.lower_m+r.lower_m,tilt);
            up=Edge(gap_up+l.upper_m+r.upper_m,tilt);
            // Quasi-steady pressure to the narrowest point, free jet above
            // it. The inferior bevel remains partly exposed during contact.
            const double ratio=low.width>0. ? std::min(1.,up.width/low.width) : 0.;
            const double aero=force*((1.-low.contact)*(1.-ratio*ratio)+.68*low.contact);
            const double fl=aero+contact_force(low,l.lower_mps+r.lower_mps,80.);
            const double fu=contact_force(up,l.upper_mps+r.upper_mps,8.);
            al=acceleration(l,1.005,fl,fu);
            ar=acceleration(r,.995,fl,fu);
        }
    };

    // CHIMERA-style implicit port: solve M dU/dt + R U + K U |U| = dp.
    // dU/dt is discretized via momentum. During opening preserve flow and
    // during closing preserve momentum, so changing area adds no kinetic energy.
    struct Port {
        double momentum{}, u{};
        double solve(double h,double dp,double area,double width,
                     double depth,double column_inertance) noexcept {
            if(area<1.e-12) { u=momentum=0.; return 0.; }
            constexpr double rho=1.14, mu=1.86e-5; // warm humid air
            const double inv=1./area;
            const double mass=rho*depth*inv+column_inertance;
            const double resistance=12.*mu*depth*width*width*inv*inv*inv;
            const double loss=.55*rho*inv*inv;
            const double b=mass/h+resistance;
            const double c=dp+std::min(momentum,mass*u)/h;
            u=(2.*c)/(b+std::sqrt(b*b+4.*loss*c));
            // An unloaded branch can otherwise stall at the smallest
            // subnormal value indefinitely (notably the posterior leak).
            if(dp==0. && u<1.e-15) u=0.;
            momentum=mass*u;
            return u;
        }
    };
    Port membrane_{}, posterior_{};
    bool initialized_{};
    double pitch_{},add_{},lung_{};

    static Side move(const Side& x,const Side& v,const Accel& a,double h) noexcept {
        return {x.lower_m+h*v.lower_mps,x.upper_m+h*v.upper_mps,x.body_m+h*v.body_mps,
                x.lower_mps+h*a.lo,x.upper_mps+h*a.up,x.body_mps+h*a.body};
    }
    void advance(double h,double q) noexcept {
        tension=q;
        // Effective modal scaling. CT-like tension raises stiffness and
        // reduces participating mass. Adduction and lung drive coordinate
        // resting width and modal excursion, with fixed geometry below onset.
        // Dimensionless width scale S, pressure ratio p, tension ratio q.
        // K/K0=p/S, R/R0=K/(K0*q), M/M0=K/(K0*q^2), so above the
        // pressure floor the unforced elastic eigenfrequencies scale as q.
        // This law is an empirical muscle coordination model. The actual
        // displacement and cycle times are never prescribed or reset.
        const double p=std::max(lung_,330.)/900.;
        const double scale=.84*std::sqrt(p/q);
        const double k=p/scale, r=k/q;
        length_m=.012+.0015*(q-1.)/(q+1.5);
        const double tilt=(.34-.16*add_)*.001*scale;
        const double gap=(.95+add_*(-2.05+.6*add_))*.001*scale-.5*tilt;
        // Inferior exposed area L*T stays constant while the edge stretches
        // and thins. Port depth below varies inversely with fold length.
        const Surfaces model{gap+.028e-3*scale,gap,tilt,k,r,q/r,
                             1./(scale*scale),pressure_pa*.012*.00275};
        // Explicit midpoint. The greatest allowed substep is 10.42 us.
        Accel al{},ar{};
        Edge low(0.,1.), up(0.,1.);
        model.evaluate(left,right,al,ar,low,up);
        const Side lm=move(left,left,al,.5*h), rm=move(right,right,ar,.5*h);
        model.evaluate(lm,rm,al,ar,low,up);
        left=move(left,lm,al,h);
        right=move(right,rm,ar,h);
        lower_contact=low.contact;
        upper_contact=up.contact;
        // Smooth vena contracta at the crossover of the two cover edges.
        const double w=low.width,v=up.width;
        const double throat=.5*(w+v-std::sqrt((w-v)*(w-v)+.24*.24*w*v));
        const double a=length_m*std::max(0.,throat);
        const double leak=1.-add_;
        posterior_area_m2=(.04+1.25*leak*leak*leak)*1.e-6;
        area_m2=a+posterior_area_m2;
        // Unresolved inertive air column below the tract plus the glottal
        // slit. Posterior cartilaginous leakage passes a separate narrow port.
        flow_m3s=membrane_.solve(h,pressure_pa,a,length_m,.00152*.012/length_m,2070.)
                +posterior_.solve(h,pressure_pa,posterior_area_m2,.002,.002,2070.);
    }
};
} // namespace vox
