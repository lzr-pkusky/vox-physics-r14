// Reduced travelling-wave approximation along the anterior-posterior fold axis.
// For a phase front advected along s, du/dt + v du/ds = 0. Four quadrature
// regions share the *pressure-excited* solution at the driving edge. Local
// flow weights are positive and normalized: no extra energy or audio source.
// The spatial lag is not a second pitch clock or a recording of the singer.
#pragma once
namespace vox {
struct Longitudinal {
    double t[4]={},w[4]={1.,0.,0.,0.};
    void set(const double *area,const double *increments) {
        double norm=1./(1.+area[0]+area[1]+area[2]);
        w[0]=norm;t[0]=0.;
        for(int i=1;i<4;i++){
            w[i]=norm*area[i-1];
            t[i]=t[i-1]+increments[i-1]*(.001*fs);
        }
    }
    template<bool Grad>
    inline C response(double radians,double *g,double *phase=nullptr)const {
        C f=w[0], z[4],dz[4];
        C step=std::polar(1.,-radians)-1.;
        for(int j=1;j<=3;j++) {
            int m=int(t[j]);
            C c=w[j]*std::polar(1.,-m*radians);
            dz[j]=c*step;
            z[j]=c+(t[j]-m)*dz[j]; f+=z[j];
        }
        if constexpr(Grad) {
            C r=std::conj(f)/(std::norm(f)+1.e-24),d=0.;
            for(int j=3;j>=1;j--){
                g[j-1]=std::real(z[j]*r)-w[j];
                d+=dz[j];g[j+2]=(t[j]-t[j-1])*std::real(d*r);
                if(phase) {
                    phase[j-1]=std::imag(z[j]*r);
                    phase[j+2]=(t[j]-t[j-1])*std::imag(d*r);
                }
            }
        }
        return f;
    }
};
struct AdvectedFlow {
    double history[512]={}; int pos=0;
    inline double step(double flow,const Longitudinal &p) {
        pos=(pos+1)&511;history[pos]=flow;
        double out=flow*p.w[0];
        for(int j=1;j<=3;j++){
            int d=int(p.t[j]);
            double a=p.t[j]-d;
            out+=p.w[j]*((1.-a)*history[(pos-d)&511]+a*history[(pos-d-1)&511]);
        }
        return out;
    }
};
} // namespace vox
