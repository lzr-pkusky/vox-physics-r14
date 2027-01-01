#pragma once
#ifndef VOX_REMAP
#define VOX_REMAP 1
#endif
// Breathier register of the bilateral body/cover glottis. SI units throughout.
// Original slit update is retained for controlled comparisons. The posterior part
// of each cover edge gradually changes contact, the slit resistance, and the
// area through which the separated jet travels. No acoustic post-filter.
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

#include "folds.hpp"
#include "thin_edge.hpp"
#include <algorithm>
#include <cmath>

namespace vox {
struct SoftFolds {
    // Set by the port before each tissue step. Defaults preserve isolated
    // fold experiments and tension calibration exactly.
    double inspiration{}; // Extra posterior and anterior opening during inhalation.
    double abduction{};  // [0,1], resting separation and reduced pressure gradient
    double tract_loss{}; // nonnegative load relative to the bare jet coefficient
    // The flow pressure budget counts the intrinsic jet and viscous loss,
    // work on tissue and the rate of change of stored air-column energy.
    // The load-dependent resistance accounts for external work separately.
    double input_w{}, internal_w{};
    double jet_dissipation_w() const noexcept {return membrane_.jet_w+posterior_.jet_w;}
    // Independent controls; default values leave the original solver intact.
    double thin{}; // 0 = full medial thickness, 1 = thin vibrating edge
    bool bound_mass{};
    ThinEdge edge{};
    using Side = Folds::Side;
    Side left{}, right{};
    double area_m2{}, posterior_area_m2{}, flow_m3s{}, pressure_pa{};
    double lower_contact{}, upper_contact{}; // fractions of the fold length
    double length_m{.012}, tension{1.0};

    // Fit to unit-tension self-oscillations at 21 adduction levels x 17
    // softness levels. The response surface is in Hz only. Neither oscillation
    // phase nor amplitude is tabulated. See tests/softfolds_calibrate.py.
    static double reference_hz(double adduction, double softness=0.) noexcept {
        const double a=std::clamp(adduction,0.,1.);
        const double s=std::clamp(softness,0.,1.);
        const double base=Folds::reference_hz(a);
        if(s==0.) return base;
        constexpr double c[9][5]={
            {-14.00347142, 1.956846783, -0.1393068152, 0.1471267142, -0.2392702199},
            {-8.188593996, 0.1487885015, -0.1854192958, 2.370354205, -1.41071787},
            {-0.8092581133, 2.802654851, -4.197505994, -0.270251937, 2.0988144},
            {-1.15721034, 4.926160174, 2.784244508, -11.28197983, 6.015157726},
            {3.498740852, -10.61851117, 5.509860613, 6.450620783, -5.161170247},
            {0.6151656638, -5.932621131, -9.759882957, 15.89029844, -6.221192432},
            {-2.838520907, 14.489015, 1.945966847, -13.16673207, 5.056671257},
            {-0.1311397881, 2.404184737, 6.847303042, -7.119653446, 1.892196454},
            {1.258640354, -6.762135341, -4.005318806, 6.739332083, -1.380154594}
        };
        const double x=2.*a-1., y=2.*s-1.;
        double value=0.;
        for(int i=8;i>=0;--i) {
            const double* r=c[i];
            const double row=(((r[4]*y+r[3])*y+r[2])*y+r[1])*y+r[0];
            value=value*x+row;
        }
        return base+s*value;
    }

    // dt in seconds, target pitch in Hz, nonnegative lung pressure in Pa,
    // adduction in [0,1], and supraglottal back pressure in Pa.
    // Softness in [0,1] tilts the anterior-posterior opening and reduces
    // complete closure. Returns the forward volume velocity U in m^3/s.
    double step(double dt, double f0_hz, double drive_pa,
                double adduction, double feedback_pa, double softness=0.) noexcept {
        if (!(dt>0.0 && dt<=.001) || !std::isfinite(f0_hz) ||
            !std::isfinite(drive_pa) || !std::isfinite(adduction) ||
            !std::isfinite(feedback_pa) || !std::isfinite(softness) || !std::isfinite(thin)) {
            *this=SoftFolds{};
            return 0.;
        }
        const double f=std::clamp(f0_hz,85.,950.);
        const double a=std::clamp(adduction,0.,1.);
        const double p=std::clamp(drive_pa,0.,2200.);
        const double s=std::clamp(softness,0.,1.);
        const int n=std::max(1,int(std::ceil(dt*96000.-1.e-8)));
        const double h=dt/n;
        const double thin_target=std::clamp(thin,0.,1.);
        if(!initialized_) { edge.fraction=thin_target; pitch_=f; add_=a; soft_=s; initialized_=true; }
        for(int i=0;i<n;++i) {
            // Short control smoothing removes jumps without resetting tissue
            // states on consonants or during pitch transitions.
            pitch_+=(f-pitch_)*(h/(.00036+h));
            add_+=(a-add_)*(h/(.0012+h));
            soft_+=(s-soft_)*(h/(.0025+h));
            lung_+=(p-lung_)*(h/(.0012+h));
            if(lung_<1.e-7) lung_=0.;
            const double back=std::clamp(feedback_pa,-.5*lung_,lung_);
            pressure_pa=lung_-back;
            // Small correction to the O(h^2) midpoint dispersion relative
            // to the calibration step at 96 kHz. The target only affects
            // stiffness, damping, effective mass and geometry.
            edge.follow(thin_target,h);
            const double ref=ThinEdge::reference(add_,soft_,edge.fraction,reference_hz(add_,soft_));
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
        double gap_low,gap_up,tilt,stiff,damp,inv_mass,inv_s2,force,height;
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
            if(height==1.)
                return {(lo-fl-fc)*(inv_mass/125.e-6),
                        (up-fu+fc)*(inv_mass/25.e-6),
                        (fl+fu-fb)*(inv_mass/340.e-6)};
            // A thinner edge transfers less restoring force through the
            // body and more through the longitudinal ligament restraint.
            // The inter-layer force remains equal and opposite. A shorter
            // vertical shear path increases the relative coupling by 1/H.
            const double ll=80.*kn*x.lower_m*(1.+c*x.lower_m*x.lower_m)+.0092*damp*x.lower_mps;
            const double lu=8.*kn*x.upper_m*(1.+c*x.upper_m*x.upper_m)+.0145*damp*x.upper_mps;
            const double shear=fc/height;
            return {(lo-height*fl-(1.-height)*ll-shear)*(inv_mass/125.e-6),
                    (up-height*fu-(1.-height)*lu+shear)*(inv_mass/25.e-6),
                    (height*(fl+fu)-fb)*(inv_mass/(340.e-6*height))};
        }
        double evaluate(const Side& l,const Side& r,Accel& al,Accel& ar,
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
            return aero;
        }
    };

    // CHIMERA-style implicit port: solve M dU/dt + R U + K U |U| = dp.
    // dU/dt is discretized via momentum. During opening preserve flow and
    // during closing preserve momentum, so changing area adds no kinetic energy.
    struct Port {
        double momentum{}, u{}, bare_w{},jet_w{};
        double solve(double h,double dp,double area,double width,
                     double depth,double column_inertance,double load) noexcept {
            if(area<1.e-12) { u=momentum=bare_w=0.; jet_w=0.; return 0.; }
            constexpr double rho=1.14, mu=1.86e-5; // warm humid air
            const double inv=1./area;
            const double mass=rho*depth*inv+column_inertance;
            const double resistance=12.*mu*depth*width*width*inv*inv*inv;
            // The added impedance is the slow counterpressure presented by
            // a highly resistive tract. The baseline 0.55 term is intrinsic.
            const double loss=.55*rho*inv*inv*(1.+load);
            const double b=mass/h+resistance;
            // Change of coordinates at an open moving slit: maintain the
            // energy variable sqrt(M)*U. Thus handed^2/(2*M_new) equals
            // M_old*U_old^2/2 before pressure and resistance act. Closure
            // still dissipates the remainder. This reduced transport does
            // not calculate mechanical work by a fully resolved fluid wall.
            const double handed=VOX_REMAP ? std::sqrt(momentum*u*mass) : std::min(momentum,mass*u);
            const double c=dp+handed/h;
            u=(2.*c)/(b+std::sqrt(b*b+4.*loss*c));
            // An unloaded branch can otherwise stall at the smallest
            // subnormal value indefinitely (notably the posterior leak).
            if(dp==0. && u<1.e-15) u=0.;
            momentum=mass*u;
            bare_w=(resistance+.55*rho*inv*inv*u)*(u*u);
            jet_w=.55*rho*inv*inv*u*u*u;
            return u;
        }
    };
    Port membrane_{}, posterior_{};
    double stored_air_j{};
    bool initialized_{};
    double pitch_{},add_{},lung_{},soft_{};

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
        double scale=.84*std::sqrt(p/q);
        double k=p/scale, r=k/q;
        length_m=.012+.0015*(q-1.)/(q+1.5);
        edge.scale(length_m,q,bound_mass,scale,k,r);
        // A full soft gesture separates the edges by a further 0.155 mm
        // anteriorly and 0.805 mm posteriorly, before the modal scale.
        // Increasing the posterior opening produces partial closure even
        // while the more anterior part of the fold remains in contact.
        // In a voiceless gesture the edges separate. At full abduction
        // the resting gap increases from 0.84 S to 1.56 S mm along the slit.
        const double b=abduction;
        const double tilt=((1.-b)*(.34-.16*add_+.65*soft_)+b*.72)*.001*scale
                          +.004*inspiration;
        const double gap=((1.-b)*(.95+add_*(-2.05+.6*add_)+.48*soft_)+b*1.20)*.001*scale
                         -.5*tilt+.0034*inspiration;
        // Inferior exposed area L*T stays constant while the edge stretches
        // and thins. Port depth below varies inversely with fold length.
        // Slightly more inferior opening preserves pressure-driven onset
        // with a wider gap. The recruited thin edge has a larger effective
        // damping ratio. Neither correction injects periodic motion.
        const double bevel=(.028e-3+.080e-3*soft_)*scale;
        // With the wider opening the alternating pressure gradient wanes.
        // A dissipative release permits ring-down without resetting state.
        const Surfaces model{gap+bevel,gap,tilt,k,r*(1.+.12*soft_+2.5*b),q/r,
                             1./(scale*scale),pressure_pa*.012*.00275*(1.-b)*(1.-b)*edge.exposure,
                             edge.height};
        // Explicit midpoint. The greatest allowed substep is 10.42 us.
        Accel al{},ar{};
        Edge low(0.,1.), up(0.,1.);
        model.evaluate(left,right,al,ar,low,up);
        const Side lm=move(left,left,al,.5*h), rm=move(right,right,ar,.5*h);
        const double tissue_w=model.evaluate(lm,rm,al,ar,low,up)*(lm.lower_mps+rm.lower_mps);
        left=move(left,lm,al,h);
        right=move(right,rm,ar,h);
        lower_contact=low.contact;
        upper_contact=up.contact;
        // Smooth vena contracta at the crossover of the two cover edges.
        const double w=low.width,v=up.width;
        // The separation plane varies more along the wider posterior slit.
        const double mix=.24+.12*soft_;
        const double throat=.5*(w+v-std::sqrt((w-v)*(w-v)+mix*mix*w*v));
        const double a=length_m*std::max(0.,throat);
        const double leak=1.-add_+.075*soft_;
        posterior_area_m2=(.04+1.25*leak*leak*leak)*1.e-6;
        area_m2=a+posterior_area_m2;
        // Unresolved inertive air column below the tract plus the glottal
        // slit. Posterior cartilaginous leakage passes a separate narrow port.
        // Parallel strips of aperture g(s) have Poiseuille conductance
        // proportional to integral(g^3). For the non-contact length lambda,
        // open mean m, taper b, the third/first moment is m^2+(b*lambda/2)^2.
        // Blend from the original uniform slit to the equivalent width. The
        // inertance and jet term continue to use the contracted throat area.
        double width=length_m;
        if (soft_>0. && a>1.e-12) {
            const double lambda=1.-(w<v ? low.contact : up.contact);
            const double m=std::min(w,v)/std::max(1.e-9,lambda);
            const double half=.5*tilt*lambda;
            const double effective=length_m*std::min(w,v)/std::sqrt(m*m+half*half);
            width+=soft_*(effective-length_m);
        }
        flow_m3s=membrane_.solve(h,pressure_pa,a,width,.00152*.012/length_m*edge.height,2070.,tract_loss)
                +posterior_.solve(h,pressure_pa,posterior_area_m2,.002,.002,2070.,tract_loss);
        const double air_j=.5*(membrane_.u*membrane_.momentum+posterior_.u*posterior_.momentum);
        input_w=pressure_pa*flow_m3s;
        internal_w=membrane_.bare_w+posterior_.bare_w+tissue_w+(air_j-stored_air_j)/h;
        stored_air_j=air_j;
    }
};
} // namespace vox
