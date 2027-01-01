// Static power response of 24 independent jets on the R14 airway.
#include "eddies.hpp"
using namespace vox;
extern "C" void jet_response(int n,int bands,int steps,const double *edges,
       const double *x,double *out){
    Anatomy a0;
    int m=bands*steps;
    std::vector<Side> tables;
    std::vector<double> power(m*S);
    tables.reserve(m);
    for(int j=0;j<m;j++) {
        int b=j/steps;
        double df=(edges[b+1]-edges[b])/steps;
        double f=edges[b]+(j%steps+.5)*df;
        tables.emplace_back(f,a0);
        for(int k=0;k<S;k++)power[j*S+k]=Eddy::magnitude2(sites[k],f)*2.*df/fs*
                  sq(far*tables.back().s.imag());
    }
    for(int i=0;i<n;i++){
        Anatomy a;
        a.load_log(x+i*DIM);
        double g[DIM];C dip[N];
        double *r=out+i*bands*S;
        std::fill_n(r,bands*S,0.);
        for(int j=0;j<m;j++) {
            C h=transfer<true>(a,tables[j],g,dip);
            for(int k=0;k<S;k++) {
                int p=sites[k].pos;
                r[(j/steps)*S+k]+=std::norm(p==0?h:dip[p])*power[j*S+k];
            }
        }
    }
}
