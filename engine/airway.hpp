// A reduced SI-unit port of CHIMERA's airway and UniversalThroat's side cavities.
// Upstream MIT notices in vendor/{chimera,universalthroat}/LICENSE.
// The frequency and time integrators use the *same* lumped elements and time grid.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <vector>

namespace vox {
using Real=double;
using C=std::complex<double>;
constexpr double pi=3.14159265358979323846;
constexpr double speed=350., rho=1.14, zref=rho*speed/1e-4;
constexpr int fs=192000, stride=fs/200, N=32, F=6, B=19;
constexpr double dt=1./fs;
// Primary 32 areas, length, total velum, sublingual/cheek/vallecula
// apertures and normalized glottal conductance. The inverse uses logs.
constexpr int TRACT=N+6, DIM=TRACT+6;
constexpr int lf=N, rf=lf+F, ln=rf+F, rn=ln+B, val=rn+B, lm=val+1, rm=lm+1, sp=rm+1;
constexpr int sl=sp+1,bc=sl+1,sg=bc+1,bl=sg+18,br=bl+8,NP=br+6;
constexpr int fp=5,vp=8,np=15,slp=27,bcp=22;
constexpr double lungL=1.72,lungR=2.05;  // resistive admittance, normalized by 1/Zref
// Approximate distance and participation of two radiating soft-tissue
// surfaces at a microphone 30 cm from the lips. No recorded impulse response.
constexpr int neckDelay=35, cheekDelay=12;
constexpr double neckGain=.78, cheekGain=.62;

constexpr double floorA=.025;
// Keep junction compliances large enough for the 192 kHz leapfrog grid
// even if a side port is fully open next to a severe oral constriction.
inline double area_floor(int i) {
    if(i==fp)return .32;
    if(i==vp||i==np)return .18;
    if(i==slp)return .16;
    if(i==bcp)return .12;
    return i<4?.135:i<12?.075:floorA;
}
inline double clamp(double x,double a,double b){return std::clamp(x,a,b);}
inline double sq(double x){return x*x;}
inline double safe_exp(double x){return std::exp(clamp(x,-50.,50.));}
struct Wall {double m,b,k,perim;};
constexpr Wall throat{15.,16000.,3.0e6,1.27}, mouth{17.,20000.,3.2e6,1.48},
    nasal{10.,30000.,1.0e7,2.22}, pocket{9.5,18000.,2.6e6,1.35};
constexpr Wall cartilage{6.,10000.,1.e7,1.1};
struct Cell {
    double L,R,Ca,W;  // half-section L, R, full volume compliance and wetted area
    double dR;        // dR/dln(A)
    Wall wall;
};
struct Series { double L,R; };
struct Rad { double L,R; };
inline Cell tube(double a,double dx,Wall w,double visc=1.) {
    // p is pressure / zref; u is volume velocity in m^3/s. a is in cm². dx in m.
    const double rr=std::sqrt(a);
    const double l=dx/(2*speed*a);
    // Linearized dissipation: lossy boundary layer + Poiseuille-like narrow-tube term.
    const double r1=195./rr, r2=47./a, rate=visc*(r1+r2+80.);
    return {l,l*rate,dx*a/speed,w.perim*dx*2*std::sqrt(pi)*rr*.01*zref,
            -l*(rate+visc*(.5*r1+r2)),w};
}
inline Cell oral_cell(double a,double dx) {
    Cell c=tube(a,dx,mouth);
    // A narrow tangential slit between two broad surfaces is much lossier
    // than a circular tube. Only the residual slit conducts at contact.
    // 16 mm is an effective transverse width. The finite ceiling avoids
    // an ill-conditioned zero-volume cell in the acoustic discretization.
    constexpr double contact=.024, onset=.165;
    const double cap=170.*dx/.0045;
    if(a<onset&&a>contact){
        double v=1./(a-contact),u=v-1./(onset-contact);
        double raw=.5*12.*1.86e-5*dx*sq(.016)*1.e12/zref*u*u*u;
        double r=raw/(1.+raw/cap);
        c.R+=r;
        c.dR-=3.*a*v*v*r*(1.-r/cap)/u;
    }
    return c;
}
inline Series neck(double a,double length,double damping) {
    const double l=length/(speed*a);
    return {l,l*damping};
}
inline Rad radiation(double a,double baffle) {
    // Flanagan parallel radiation impedance, with finite-head end correction.
    return {baffle*8.*.01/(3.*pi*speed*std::sqrt(pi*a)),128./(9.*pi*pi*a)};
}
} // namespace vox
#include "longitudinal.hpp"
namespace vox {
struct Anatomy {
    Longitudinal shape;
    std::array<Cell,NP> c;
    int parent[NP]={};
    Series port[NP]={};
    Rad rad[3];
    double gLeak=.115;
    static constexpr int end[3]={N-1,ln+B-1,rn+B-1};
    Anatomy() {
        for(int i=0;i<NP;i++)parent[i]=i-1;
        parent[lf]=parent[rf]=fp;
        parent[ln]=parent[rn]=np;
        parent[val]=vp;parent[lm]=ln+8;parent[rm]=rn+8;parent[sp]=ln+4;
        parent[sl]=slp;parent[bc]=bcp;
        parent[sg]=-1;parent[bl]=parent[br]=bl-1;
        // The caudal ends of the two main bronchi see separate dissipative
        // loads. Lengths and bores are effective adult priors.
        for(int i=sg;i<bl;i++)
            c[i]=tube(i<sg+3?1.46+.17*(i-sg):1.95,.106/18.,cartilage,2.0);
        for(int i=bl;i<br;i++)c[i]=tube(.83,.047/8.,cartilage,3.);
        for(int i=br;i<NP;i++)c[i]=tube(1.11,.032/6.,cartilage,3.);
        // Median taper from the six cross sections of the paired piriform
        // recesses in anatomy/branched.json. Axial depths are acoustic priors.
        // An end correction includes the part shared with the main pharynx.
        constexpr double left[F]={1.,.8589,.7356,.5729,.3562,.1067};
        constexpr double right[F]={1.,.8916,.7152,.5518,.3925,.1736};
        for(int i=0;i<F;i++){
            c[lf+i]=tube(.86*left[i],.0174/F,pocket,4.5);
            c[rf+i]=tube(.98*right[i],.0185/F,pocket,4.2);
        }
        port[lf]=neck(.86,.0062,3600.);
        port[rf]=neck(.98,.0061,3400.);
        // CHIMERA's posterior-to-anterior bore, resolved left and right. The
        // relatively narrow ostia load two maxillary spaces and a sphenoid space.
        for(int i=0;i<B;i++) {
            const double u=(i+.5)/B;
            const double a=(u<.18 ? 2.6 : u<.75 ? 2.-.6*(u-.18) : u<.9 ? 1.4 : 1.)*.9;
            c[ln+i]=tube(.47*a,.105/B,nasal,2.5);
            c[rn+i]=tube(.53*a,.109/B,nasal,2.6);
        }
        // Helmholtz necks have *no* fictitious half-tube air mass in the cavity.
        auto cavity=[this](int i,double vol,double area,double len,double damping) {
            double d=std::cbrt(vol);
            c[i]=tube(d*d,d*.01,(i==val||i==sl||i==bc)?pocket:nasal);
            c[i].L=c[i].R=c[i].dR=0.;
            port[i]=neck(area,len,damping);
        };
        cavity(val,.39,.192,.00425,5500.);
        cavity(lm,11.2,.076,.0051,1250.);
        cavity(rm,9.8,.062,.0053,1350.);
        cavity(sp,5.4,.078,.00425,1750.);
        cavity(sl,.79,.068,.005,1400.);
        cavity(bc,1.48,.059,.006,1200.);
        rad[1]=radiation(.47*.9,.8);
        rad[2]=radiation(.53*.9,.8);
    }
    void load(const double *a,double length,double velum,double sub=.068,
              double cheek=.059,double vallecula=.192,double leak=.115){
        const double dx=length*.01/N;
        for(int i=0;i<N;i++) c[i]=i<np?tube(a[i],dx,throat):oral_cell(a[i],dx);
        port[ln]=neck(.47*velum,.0085,1250.);
        port[rn]=neck(.53*velum,.0092,1330.);
        port[sl]=neck(sub,.005,1150.);
        port[bc]=neck(cheek,.006,1250.);
        port[val]=neck(vallecula,.00425,2300.);
        gLeak=leak;
        rad[0]=radiation(a[N-1],.80);
    }
    void load_log(const double *logx) {
        double a[N];for(int i=0;i<N;i++)a[i]=safe_exp(logx[i]);
        double z[6];for(int i=0;i<6;i++)z[i]=safe_exp(logx[TRACT+i]);
        shape.set(z,z+3);
        load(a,safe_exp(logx[N]),safe_exp(logx[N+1]),safe_exp(logx[N+2]),
             safe_exp(logx[N+3]),safe_exp(logx[N+4]),safe_exp(logx[N+5]));
    }
    // Links in the main oral series combine two half-inertances. Lateral taps
    // open directly on the centre pressure of their parent and own an entrance.
    inline Series link(int i) const {
        int j=parent[i];
        if(i==ln||i==rn||i==lf||i==rf||(i>=val&&i<sg))
            return {c[i].L+port[i].L,c[i].R+port[i].R};
        return {c[j].L+c[i].L,c[j].R+c[i].R};
    }
};

inline C inv(C z){return std::conj(z)*(1./std::norm(z));}
struct Wave {
    C s; double co,rad; // leapfrog frequency operators, centred between time levels
    explicit Wave(double f):s(0.,2*fs*std::sin(pi*f/fs)),co(std::cos(pi*f/fs)),rad(2.*pi*f/fs){}
    C half(const Cell &c) const {return c.L*s+c.R*co;}
    C series(Series z)const{return z.L*s+z.R*co;}
    C wall(const Cell &c) const {
        return c.W*inv(C(c.wall.b*co,c.wall.m*s.imag()-c.wall.k/s.imag()));
    }
    C shunt(const Cell &c) const {return c.Ca*s+wall(c);}
    C output(Rad z) const {return inv(C(1./(z.R*co),-1./(z.L*s.imag())));}
};
// The fixed part of the side cavities is solved once per frequency, independent
// of the candidate vocal-tract geometry. Zin excludes the moving velum port.
struct Side: Wave {
    C skin[2];
    C y_fossa{},z_val{},z_sl{},z_bc{},z_sub{},zn[2],tn[2];
    explicit Side(double f,const Anatomy &a):Wave(f) {
        skin[0]=std::polar(neckGain,-rad*neckDelay);
        skin[1]=std::polar(cheekGain,-rad*cheekDelay);
        C Y[NP-N]={},T[NP-N]={};
        for(int k=0;k<2;k++) {
            int e=Anatomy::end[k+1];
            Y[e-N]=T[e-N]=inv(half(a.c[e])+output(a.rad[k+1]));
        }
        Y[br-1-N]=lungL*co;Y[NP-1-N]=lungR*co;
        for(int i=NP-1;i>=N;i--){
            C y=Y[i-N]+shunt(a.c[i]), t=T[i-N];
            if(i==ln||i==rn){
                int k=i==ln?0:1;
                C zi=inv(y);
                zn[k]=zi+half(a.c[i]);tn[k]=t*zi;
                continue;
            }
            if(i==sg){z_sub=inv(y);continue;}
            if(i==val){z_val=inv(y);continue;}
            if(i==sl){z_sl=inv(y);continue;}
            if(i==bc){z_bc=inv(y);continue;}
            C ratio=inv(1.+series(a.link(i))*y);
            int p=a.parent[i];
            if(i==lf||i==rf)y_fossa+=y*ratio;
            else {Y[p-N]+=y*ratio;T[p-N]+=t*ratio;}
        }
    }
};
// Complex reverse differentiation of the pressure / flow ladder. The parameter
// gradient is d log(|sum of radiated volume flows / input flow|) / d log(x).
template<bool Grad>
inline C transfer(const Anatomy &a,const Side &w,double *g=nullptr,C *dipole=nullptr,
                  double *phase=nullptr) {
    C ny=0,nb=0,dny=0,dnb=0;
    for(int k=0;k<2;k++){
        C zz=w.series(a.port[k?rn:ln]), y=inv(zz+w.zn[k]), dy=zz*y*y;
        ny+=y;nb+=y*w.tn[k];dny+=dy;dnb+=dy*w.tn[k];
    }
    C sh=w.series(a.port[sl]),ch=w.series(a.port[bc]),vh=w.series(a.port[val]);
    C ys=inv(sh+w.z_sl),yc=inv(ch+w.z_bc),yv=inv(vh+w.z_val);
    // Norton source between supra- and subglottal pressure nodes.
    const double yg=a.gLeak*w.co;
    C r=inv(1.+yg*w.z_sub);
    C Z=w.output(a.rad[0]);
    C p=Z,q=1.,u=1.;
    struct Local {C pc,qr,ql,h,y,wally;};
    std::array<Local,N> tr;
    for(int i=N-1;i>=0;i--){
        const Cell &c=a.c[i];
        C h=w.half(c),yw=w.wall(c),y=c.Ca*w.s+yw;
        if(i==fp)y+=w.y_fossa;
        if(i==vp)y+=yv;
        if(i==slp)y+=ys;
        if(i==bcp)y+=yc;
        if(i==np)y+=ny;
        if(i==0)y+=yg*r;
        C pc=p+h*q;
        u+=w.skin[i>=np]*yw*pc;
        if(i==np)u+=nb*pc;
        C ql=q+y*pc;
        if constexpr(Grad) tr[i]={pc,q,ql,h,y,yw};
        p=pc+h*ql;q=ql;
    }
    if constexpr(Grad) {
        C gp=0.,gq=-inv(q),gu=inv(u);
        // The imaginary part of the complex logarithmic derivative is the
        // angular sensitivity in radians. It has no branch-cut discontinuity.
        auto put=[&](int j,C value){
            g[j]=value.real();
            if(phase)phase[j]=value.imag();
        };
        C dl=0;
        for(int i=0;i<N;i++){
            const Cell &c=a.c[i];
            const Local &o=tr[i];
            if(dipole)dipole[i]=-gp*u;
            C gh=gp*o.ql;
            gq+=gp*o.h;
            C gy=gq*o.pc;
            C skin=gu*w.skin[i>=np]*o.wally;
            C gc=gp+gq*o.y+skin;
            if(i==np) {gc+=gu*nb;put(N+1,gy*dny+gu*o.pc*dnb);}
            if(i==slp)put(N+2,gy*ys*ys*sh);
            if(i==bcp)put(N+3,gy*yc*yc*ch);
            if(i==vp)put(N+4,gy*yv*yv*vh);
            if(i==0)put(N+5,gy*yg*r*r-yg*w.z_sub*r);
            gh+=gc*o.qr;
            gp=gc;gq+=gc*o.h;
            put(i,gh*(-c.L*w.s+c.dR*w.co)+gy*(c.Ca*w.s+.5*o.wally)+.5*skin*o.pc);
            dl+=gh*o.h+gy*(c.Ca*w.s+o.wally)+skin*o.pc;
        }
        const Rad &r=a.rad[0];
        C lip=gp*Z*Z*C(1./(r.R*w.co),-.5/(r.L*w.s.imag()));
        g[N-1]-=lip.real();
        if(phase)phase[N-1]-=lip.imag();
        put(N,dl);
    }
    C h=u*inv(q)*r;
    if(dipole)return h; // jets are downstream of the fold model
    return h*a.shape.response<Grad>(w.rad,Grad ? g+TRACT : nullptr,
                                  Grad&&phase ? phase+TRACT : nullptr);
}
} // namespace vox
