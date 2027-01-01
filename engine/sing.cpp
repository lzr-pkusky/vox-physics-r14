// Standalone forward model. Receives mechanical controls at 200 Hz. No path,
// recording, spectral magnitudes, impulse responses or pitch phase are inputs.
#include "leapfrog.hpp"
#include "eddies.hpp"
#include "perturb.hpp"
#include "softfolds.hpp"
#include "eddy_budget.hpp"
#include "clearance.hpp"
#include <cfenv>
#ifndef VOX_JET_TRANSPORT
#define VOX_JET_TRANSPORT 2
#endif
#ifndef VOX_LOAD_RESPONSE
#define VOX_LOAD_RESPONSE 1
#endif
using namespace vox;

namespace {
// Voicing is scheduled by the coherent fraction already on the score.
// Release over 15 ms and restore the original vibrating configuration
// 15 ms ahead of a voiced frame. No future acoustic data are consulted.
double abduction_at(const double *frames,int count,int i) {
    double b=1.;
    for(int k=std::max(0,i-3);k<=std::min(count-1,i+6);k++){
        if(frames[k*D+3]<=1.e-5)continue;
        const double distance=k>i?k-i-3:i-k;
        b=std::min(b,clamp(distance/3.,0.,1.));
    }
    return b*b*(3.-2.*b);
}

// Cycle-scale load on the coherent source port only. An independent
// respiratory source must use its own signed pressure/flow relation.
// The 0.25 mW floor avoids an ill-defined ratio at rest.
struct FoldLoad {
    double jet1{},debt2{};
    double demand=0.,available=0.,source=0.,required=0.,coefficient=1.;
    void observe(const SoftFolds& f,double flow,double lung,double midpoint_pressure) {
        constexpr double a=dt/(.0025+dt);
        const double load_w=midpoint_pressure*flow;
        demand+=a*(load_w-demand);
        available+=a*(lung*flow-available);
        // A slow feedback on the intrinsic jet coefficient accounts for
        // tissue work as well as the work delivered to the tract. Keep
        // headroom for unmodeled loss. Use full precision at low power.
        source+=a*(f.input_w-source);
        required+=a*(f.internal_w+load_w-required);
        const double error=clamp((required-.952*source)/(source+.0003),-1.,4.);
#if VOX_LOAD_RESPONSE
        // Raise additional impedance earlier if the recent tissue and
        // column demand approaches the driving power. The normal release
        // branch is unchanged. No information about future notes is used.
        jet1+=a*(f.jet_dissipation_w()-jet1);
        debt2+=dt/(.00036+dt)*(required-.976*source-debt2);
        const double emergency=clamp(debt2/(jet1+.0003),0.,.25)*sq(1.-f.abduction);
        coefficient=clamp(coefficient*(1.+dt/.0028*error)+dt/(.0012+dt)*emergency,1.,7.);
#else
        coefficient=clamp(coefficient*(1.+dt/.0028*error),1.,7.);
#endif
        if(source<1.e-4||f.abduction>.5)coefficient+=a*(1.-coefficient);
    }
    double loss() const {
        const double excess=std::max(0.,demand/(available+.00025)-.29);
        return std::max(sq(sq(std::min(3.,8.2*excess))),coefficient-1.);
    }
};
// Bidirectional respiratory flow during an abducted gesture. The rest of
// the airway, including its signed pressure response, remains connected.
// Solve (M/h+R)U + K U|U| = P_lung - P_back + momentum/h implicitly.
// Flow is positive toward the lips. A negative drive draws air *in*.
struct RespiratoryPort {
    double u=0.,momentum=0.,jet_w=0.;
    inline double step(double drive,double back,double area) {
        if(area<1.e-11){momentum=u=0.;jet_w=0.;return 0.;}
        const double mass=1550.+rho*.0032/area;
        const double r=2.2e5+12.*1.86e-5*.0032*sq(.012)/(area*area*area);
        const double k=.64*rho/sq(area);
        const double rhs=drive-back+std::copysign(std::min(std::abs(momentum),
                                         mass*std::abs(u)),u)*fs;
        const double b=mass*fs+r;
        u=2.*rhs/(b+std::sqrt(b*b+4.*k*std::abs(rhs)));
        momentum=mass*u;
        jet_w=k*std::abs(u)*u*u;
        return u;
    }
};
constexpr int extraDim=22;
} // namespace

extern "C" int dimensions(){return D;}
namespace {
thread_local double* jetLedger=nullptr;
}
extern "C" int set_ledger(double *data) {jetLedger=data;return portLogSize;}
// mode bit 0: disable turbulent pressure sources; bit 1: silence fold flow.
// trace and source are optional diagnostic outputs, never read back.
extern "C" int port_fields(){return extraDim;}
extern "C" int synth_layered(int count,const double *frames,int mode,double coupling,
                     uint64_t seed,double micro,const double *gesture,float *out,float *source,
                     double *trace,double *extra,const double *edge) {
    if(count<1||!frames||!out||seed==0)return -1;
    for(int i=0;i<count;i++) {
        auto c=frames+i*D;
        if(edge&&(!std::isfinite(edge[i])||edge[i]<0.||edge[i]>1.))return -10;
        if(gesture){
            auto h=gesture+i*3;
            if(!std::isfinite(h[0]+h[1]+h[2])||h[0]<0.||h[0]>250.||
               h[1]<0.||h[1]>N||h[2]<0.||h[2]>1.)return -9;
        }
        for(int j=0;j<D;j++)if(!std::isfinite(c[j]))return -2;
        if(c[0]<85.||c[0]>950.||c[1]<-600.||c[1]>2200.||c[2]<0.||c[2]>1.
            ||c[3]<0.||c[3]>1.5||c[4+N]<13.||c[4+N]>18.3||
            c[5+N]<.0009||c[5+N]>1.36)return -3;
        for(int j=4;j<4+N;j++)if(c[j]<area_floor(j-4)*.99999||c[j]>13.1)return -4;
        if(c[6+N]<.00099||c[6+N]>.74||c[7+N]<.00099||c[7+N]>.66||
           c[8+N]<.022||c[8+N]>.55||c[9+N]<.015||c[9+N]>.39)return -7;
        for(int k=0;k<3;k++)
            if(c[4+TRACT+k]<0.||c[4+TRACT+k]>1.91||
               c[7+TRACT+k]<.017||c[7+TRACT+k]>.426)return -8;
        if(c[D-1]<0.||c[D-1]>1.)return -6;
        for(int j=4+DIM;j<D-1;j++)if(c[j]<0.||c[j]>.2)return -5;
    }
    Anatomy a;
    Dynamics d;
    d.radiate_walls=!(mode&4);
    SoftFolds folds;
    folds.bound_mass=edge!=nullptr;
    FoldLoad load;
    RespiratoryPort breath;
    Budget eddyStore;
    Clearance reserve;
    double gap1=0.,gap2=0.;
    AdvectedFlow long_flow;
    Eddy eddy[S];
    Random rng{seed};
    LaryngealNoise fuzz(seed);
    for(int k=0;k<S;k++)eddy[k].init(sites[k]);
    double opening=1.;
    double prev=0.,last=0.,back_lp=0.,lastflow=0.,meanflow=0.;
    double c[D],inc[D];
    bool idle=true;
    // 192 kHz pressure/flow grid; update area and loss coefficients at
    // 24 kHz with continuous 192 kHz interpolation of the port controls.
    for(int i=0;i<count;i++){
        const double *here=frames+i*D,*next=frames+std::min(i+1,count-1)*D;
        for(int j=0;j<D;j++){c[j]=here[j];inc[j]=(next[j]-here[j])/stride;}
        const bool active=!(mode&2)&&(here[1]!=0.||next[1]!=0.);
        bool noisy=false;
        for(int k=0;k<S;k++)noisy|=here[4+DIM+k]>0.||next[4+DIM+k]>0.;
        noisy=noisy&&!(mode&1);
        if(!active&&!noisy&&idle&&!gesture){
            for(int j=0;j<stride;j++) {
                out[i*stride+j]=0.;if(source)source[i*stride+j]=0.;
            }
            if(trace)std::fill_n(trace+i*10,10,0.);
            if(extra)std::fill_n(extra+i*extraDim,extraDim,0.);
            continue;
        }
        idle=false;
        double diag[10]={};
        double spent[portLogSize]={};spent[5]=1.;
        double check[extraDim]={};
        const double b0=abduction_at(frames,count,i),b1=abduction_at(frames,count,i+1);
        const double thin0=edge?edge[i]:0.,thin1=edge?edge[std::min(i+1,count-1)]:0.;
        for(int j=0;j<stride;j++) {
            int t=i*stride+j;
            if(!(j%8)){
                a.load(c+4,c[4+N],c[5+N],c[6+N],c[7+N],c[8+N],c[9+N]);d.configure(a);
            }
            // Feedback is the AC supraglottal pressure; avoid counting the
            // quasi-static loss twice. Soft saturation protects the closure.
            double y=(d.p[0]-d.p[sg])*zref;
            back_lp+=.0026*(y-back_lp);
            double b=coupling*(y-back_lp);
            double back=b/std::sqrt(1.+sq(b/65.));
            double u;
            if(!(j%2)){
                prev=last;
                const double jitter=micro*(1.+.30*c[D-1]-.22*c[2]);
                const double dp=c[1]*jitter*.013*fuzz.pressure_fluctuation();
                const double tension=c[0]*(1.+.0028*jitter*fuzz.tension_fluctuation());
                opening=clamp(1.+.027*jitter*fuzz.area_fluctuation(),.75,1.25);
                const double depth=clamp(-c[1]/136.,0.,1.);
                folds.thin=thin0+(thin1-thin0)*double(j)/stride;
                folds.inspiration=depth*depth*(3.-2.*depth);
                folds.abduction=std::max(folds.inspiration,b0+(b1-b0)*(double(j)/stride));
                folds.tract_loss=coupling>0.?load.loss():0.;
                last=(mode&2)?0.:folds.step(2*dt,tension,c[1],c[2],back+dp,c[D-1]);
                u=.5*(last+prev);
            } else u=last;
            // Fraction of the slit participating in coherent oscillation.
            a.shape.set(c+4+TRACT,c+7+TRACT);
            u=long_flow.step(u,a.shape)*c[3]*opening;
            if(source)source[t]=float((u-lastflow)*far*fs);
            lastflow=u;
            double force[N]={};
            meanflow+=.00077*(u-meanflow);
            if(noisy){
                // Turbulent excitation requires air pressure. A glottal jet
                // rides on the open phase, a dental jet is less modulated.
                double supply=clamp(c[1]<0.?-c[1]/122.:c[1]/158.,0.,1.);
                if(c[1]<0.)supply=-supply;
                double flutter=clamp((u-meanflow)/(2.e-6+meanflow),-1.,1.);
                for(int k=0;k<S;k++){
                    const double sample=rng.sample();
                    if constexpr(VOX_JET_TRANSPORT!=0){
                        if(k<4){
                            // The open phase controls production of an eddy.
                            // Its pressure develops with the finite lifetime
                            // of the site, including during rapid closure.
                            const double drive=sample*(1.+.43*flutter);
                            const double strength=c[4+DIM+k];
                            const double p=VOX_JET_TRANSPORT==1 ?
                                eddy[k].tick(drive)*strength : eddy[k].tick(drive*strength);
                            force[0]+=supply*p;
                            continue;
                        }
                    }
                    double n=eddy[k].tick(sample)*c[4+DIM+k];
                    force[sites[k].pos]+=supply*n*(1.+(k<4?.43:.055)*flutter);
                }
            }
            // Free-field monopole radiation. The time derivative is taken
            // only once, after summing oral and bilateral nostril flows.
            double old=d.rad[0].qb+d.rad[1].qb+d.rad[2].qb+d.skin;
            double steady=0.,contact=0.;
            int seal=0;
            if(gesture){
                const double *h=gesture+3*i,*k=gesture+3*std::min(i+1,count-1);
                double a=double(j)/stride;
                // Oral contact index, seal fraction, and steady abducted flow.
                // The latter is limited by the available transglottal pressure.
                double flow=(h[0]+(k[0]-h[0])*a)*1.e-6;
                if(c[1]>0.)steady=flow*std::sqrt(clamp((c[1]-y)/(c[1]+1.e-8),0.,1.2));
                seal=int(h[1]);contact=h[2]+(k[2]-h[2])*a;
            } else if(!(mode&1)) {
                // Abducted turbulent expiration has a smaller effective
                // aperture than a fully opened inspiratory glottis.
                // The unvoiced posterior route follows the slower opening
                // gesture, not each cycle of the still-ringing free edges.
                constexpr double ka=dt/(.0026+dt);
                gap1+=ka*(folds.area_m2-gap1);
                gap2+=ka*(gap1-gap2);
                double aperture=gap2*sq(folds.abduction)*
                                (.57+.43*folds.inspiration);
                steady=breath.step(c[1],y,aperture);
            }
            const double carry=gesture ? 0. : reserve.step(c,last,u,steady,
                                                    folds.abduction,folds.inspiration,mode);
            u+=carry;
            if(!gesture)eddyStore.step(d,u,steady,folds.flow_m3s,folds.jet_dissipation_w(),
                                    breath.jet_w,force,noisy,c[1]);
            if(jetLedger){
                spent[0]+=eddyStore.in;spent[1]+=eddyStore.out;spent[2]+=eddyStore.loss;
                spent[3]=eddyStore.pool;spent[4]+=eddyStore.gain;
                spent[5]=std::min(spent[5],eddyStore.gain);
                spent[6]+=(eddyStore.gain<.99);
                spent[7]+=carry;spent[8]+=eddyStore.available;
                spent[9]+=folds.jet_dissipation_w();spent[10]+=breath.jet_w;
                spent[11]+=reserve.feed;spent[12]+=reserve.rejected;
                spent[13]=reserve.volume_m3();
            }
            double v=d.tick(u+steady+force[0],noisy?force:nullptr,seal,contact);
            double midpoint=.5*(y+(d.p[0]-d.p[sg])*zref);
            load.observe(folds,u,std::max(0.,c[1]),midpoint);
            out[t]=float((v-old)*far*fs);
            if(trace) {
                diag[0]+=u;diag[1]+=sq(u);diag[2]+=folds.area_m2;
                diag[3]+=folds.lower_contact;diag[4]+=folds.upper_contact;
                diag[5]+=sq(y);diag[6]+=sq(back);diag[7]+=sq(d.rad[0].qb);
                diag[8]+=sq(d.rad[1].qb+d.rad[2].qb);diag[9]+=folds.tension;
            }
            if(extra) {
                check[0]+=u+steady;check[1]+=steady;check[2]+=folds.abduction;
                check[3]+=sq(folds.area_m2);check[4]+=folds.flow_m3s;
                check[5]+=sq(folds.flow_m3s);check[6]+=midpoint;
                check[7]+=midpoint*u;check[8]+=std::max(0.,c[1])*u;
                check[9]+=c[1]*steady;check[10]+=folds.tract_loss;
                check[11]+=folds.inspiration;
                check[12]+=folds.input_w;check[13]+=folds.internal_w;
                check[14]+=folds.edge.effective_mass_kg;
                check[15]+=folds.edge.cover_mass_kg;
                check[16]+=folds.edge.thickness_m;check[17]+=folds.edge.fraction;
                check[18]+=sq(folds.left.lower_mps);
                check[19]+=sq(folds.left.upper_mps);
                check[20]+=sq(folds.left.body_mps);
                check[21]+=sq(d.skin);
            }
            for(int k=0;k<D;k++)c[k]+=inc[k];
        }
        if(!std::isfinite(d.p[0])||std::abs(d.p[0])>1.||!std::isfinite(last))return 1+i;
        if(trace)for(int k=0;k<10;k++)trace[10*i+k]=diag[k]/stride;
        if(jetLedger)for(int k=0;k<portLogSize;k++)
            jetLedger[portLogSize*i+k]=spent[k]/(k==3||k==5||k==13?1.:stride);
        if(extra)for(int k=0;k<extraDim;k++)extra[extraDim*i+k]=check[k]/stride;
    }
    return 0;
}
extern "C" int synth(int count,const double *frames,int mode,double coupling,
                     uint64_t seed,double micro,const double *gesture,float *out,float *source,double *trace) {
    return synth_layered(count,frames,mode,coupling,seed,micro,gesture,out,source,trace,nullptr,nullptr);
}
