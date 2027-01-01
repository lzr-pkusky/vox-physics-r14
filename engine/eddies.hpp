#pragma once
#include "airway.hpp"
namespace vox {
// Position 0 = aspiration flow. Other jets are pressure dipoles in the mouth.
// The forcing is a stochastic reduced-order turbulence model. The orifice
// Strouhal relation St = f*d/U sets the scale for each correlation frequency.
// Q>0 uses damped, noise-driven eddy modes for narrow sibilant jets. These
// modes remain inside the airway: they cannot emerge without radiation.
struct Jet {
    int pos;
    double low,high;
    int stages;
    double quality=0.;
};
constexpr Jet sites[]={
  {0,   60,   350, 4},{0,  240,   950, 3},{0,   600,  2750, 3},{0,  1400, 6200, 3},
  {14, 310,  1800, 3},{21, 950,  3100, 3},{23, 1550,  4400, 3},{29, 2100, 7900, 4},
  {17,   0,   830, 2,1.8},{20,0, 1220, 2,2.55},{24,0,2190, 2,2.35},{22,0,2410, 2,1.90},
  {26,   0,  2890, 2,1.65},{24,0, 3480, 2,2.20},{28,0,4210, 2,3.70},{29,0,4670, 2,6.6},
  {26,   0,  5210, 2,3.85},{29,0, 5710, 2,3.15},{27,0,6510, 2,2.65},{30,0,7730, 2,2.25},
  {29,   0,  9150, 2,2.45},{31,0,10650, 2,2.30},{30,0,11920,2,2.05},{31,0,13900,2,2.45}
};
constexpr int S=sizeof(sites)/sizeof(sites[0]);
constexpr int D=4+DIM+S+1;
constexpr double far=rho/(4*pi*.30);
inline double ratio(double fc) {return 1.-std::exp(-2*pi*fc/fs);}
struct Eddy {
    double lo{},hi{},hp{},lp[4]={};
    double a1{},a2{},b{},z1[2]={},z2[2]={};
    int poles{};
    void init(Jet j) {
        if(j.quality>0.){
            // Bilinear transform of damped velocity response
            // (s w0/Q)/(s² + s w0/Q + w0²).
            double t=pi*2.*j.high/fs;
            double g=.5*std::sin(t)/j.quality;
            b=g/(1.+g);a1=2.*std::cos(t)/(1.+g);a2=(g-1.)/(1.+g);
            poles=-j.stages;
        }else {
            lo=ratio(j.low);hi=ratio(j.high);poles=j.stages;
        }
    }
    inline double tick(double x) {
        if(poles<0) {
            for(int i=0;i<-poles;i++){
                double y=b*x+z1[i];
                z1[i]=a1*y+z2[i];z2[i]=a2*y-b*x;
                x=y;
            }
            return x;
        }
        hp+=lo*(x-hp);
        x-=hp;
        for(int i=0;i<poles;i++){
            lp[i]+=hi*(x-lp[i]);x=lp[i];
        }
        return x;
    }
    static double magnitude2(const Jet &j,double f){
        C z=std::polar(1.,-2.*pi*f/fs);
        if(j.quality>0.) {
            Eddy e;e.init(j);
            double v=std::norm(e.b*(1.-z*z)*inv(1.-e.a1*z-e.a2*z*z));
            return std::pow(v,j.stages);
        }
        auto lp=[&](double hz){double k=ratio(hz);return k*inv(1.-(1.-k)*z);};
        return std::norm(1.-lp(j.low))*std::pow(std::norm(lp(j.high)),j.stages);
    }
};
struct Random {
    uint64_t x=38472109194837ull;
    inline double sample(){
        x^=x<<13;x^=x>>7;x^=x<<17;
        return (double(int32_t(x>>32))*(1./2147483648.))*1.7320508075688772935;
    }
};
} // namespace vox
