// SPDX-License-Identifier: GPL-3.0-only
// Test the existing GPL host conditioner ABI against the MIT activation primitives.
#include "engine.h"
#include "ConditionerActivation.h"
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

using cpugrad::conditioner::learnedCount;
using cpugrad::conditioner::fixed;
using cpugrad::conditioner::learned;

static bool close(float a,float b,float code,std::size_t n) {
    if (std::isfinite(a) && std::isfinite(b) && std::abs(a-b) < .0015f*(1.f+std::abs(a))) return true;
    std::fprintf(stderr, "activation %g parameter %zu: %g != %g\n",code,n,a,b);
    return false;
}

int main() {
    const int widths[]{2,2,2};
    const int index[]{0}, gamma_slot[]{0}, beta_index[]{1}, beta_slot[]{1};
    const float anchor[]{0.f,0.f}, controls[]{.25f,-.5f};
    const float df[]{.4f,-.3f}, dl[]{.7f};
    const PnamHyperTarget target{0,0,2,0,0,0};
    for(float code : {0.f,.01f,-1.f,-2.f,-3.f,-4.f,-5.f,-6.f,-7.f,-8.f,-9.f,-10.f,-11.f,-12.f,-13.f,-14.f}) {
        using Hyper=std::unique_ptr<PnamHyper,decltype(&pnam_hyper_destroy)>;
        using Film=std::unique_ptr<PnamFilm,decltype(&pnam_film_destroy)>;
        Hyper h(pnam_hyper_create(2,widths,3,code,anchor,&target,1),pnam_hyper_destroy);
        Film f(pnam_film_create(2,1,index,widths,3,code,index,gamma_slot,1,beta_index,beta_slot,1),pnam_film_destroy);
        if (!h || !f) { std::fprintf(stderr,"%s\n",pnam_last_error()); return 1; }
        const int nc=learnedCount(code);
        std::vector<float> p{.3f,-.4f, .4f,-.1f,-.2f,.3f, -.7f,.5f};
        for(int i=0;i<nc;++i) p.push_back(.15f*(i+1));
        p.insert(p.end(),{.25f,-.14f,.38f,.51f,.1f,-.22f});
        if (pnam_hyper_param_count(h.get())!=p.size() || pnam_film_param_count(f.get())!=p.size()) return 2;
        // Independent expected MLP output using the standalone backend API.
        float y[2]{};
        for(int i=0;i<2;++i) {
            double pre=p[6+i];
            for(int j=0;j<2;++j) pre+=double(p[2+i*2+j])*controls[j];
            y[i]=nc?learned(float(pre),code,p.data()+8).value:fixed(float(pre),code).first;
        }
        float expected[2]{};
        for(int i=0;i<2;++i) {
            double v=p[12+nc+i];
            for(int j=0;j<2;++j) v+=double(p[8+nc+i*2+j])*y[j];
            expected[i]=float(v);
        }
        float wf[2],wl[1];
        if(pnam_hyper_forward(h.get(),p.data(),controls,wf)!=PNAM_OK ||
           !close(wf[0],p[0]+expected[0],code,0) || !close(wf[1],p[1]+expected[1],code,1)) return 3;
        if(pnam_film_forward(f.get(),p.data(),controls,wl,wf)!=PNAM_OK ||
           !close(wf[0],p[0]*(1+expected[0]),code,0) || !close(wf[1],p[1]+expected[1],code,1) || wl[0]!=wf[0]) return 4;
        std::vector<float> grads(p.size());
        for (int mode=0;mode<4;++mode) { // Hyper, then FiLM Full+Lite, Full only, Lite only
            auto objective=[&]() {
                if (mode==0) {
                    if(pnam_hyper_forward(h.get(),p.data(),controls,wf)!=PNAM_OK) return NAN;
                    return wf[0]*df[0]+wf[1]*df[1];
                }
                if(pnam_film_forward(f.get(),p.data(),controls,mode==2?nullptr:wl,mode==3?nullptr:wf)!=PNAM_OK) return NAN;
                return (mode==2?0.f:wl[0]*dl[0])+(mode==3?0.f:wf[0]*df[0]+wf[1]*df[1]);
            };
            if(!std::isfinite(objective())) return 5;
            const int rc=mode==0?pnam_hyper_backward(h.get(),df,grads.data()):
                pnam_film_backward(f.get(),mode==2?nullptr:dl,mode==3?nullptr:df,grads.data());
            if(rc!=PNAM_OK) return 6;
            for(std::size_t i=0;i<p.size();++i) {
                const float saved=p[i],step=.001f;
                p[i]=saved+step; const float plus=objective();
                p[i]=saved-step; const float minus=objective();
                p[i]=saved;
                if(!close(grads[i],(plus-minus)/(2*step),code,i)) return 7;
            }
        }
        // Validation prediction must preserve scalar arithmetic and not
        // replace the outstanding training forward/backward cache.
        const float matrix[]{.25f,-.5f,-.7f,.8f,1.f,0.f};
        std::array<float,6> hyper{}, hyper_ref{}, full{}, full_ref{};
        std::array<float,3> lite{}, lite_ref{};
        std::vector<float> after(p.size());
        for(int eigen=0;eigen<2;++eigen) {
            if(eigen && pnam_hyper_enable_eigen(h.get())!=PNAM_OK) return 8;
            for(size_t row=0;row<3;++row)
                if(pnam_hyper_forward(h.get(),p.data(),matrix+2*row,hyper_ref.data()+2*row)!=PNAM_OK) return 9;
            if(pnam_hyper_forward(h.get(),p.data(),controls,wf)!=PNAM_OK ||
               pnam_hyper_backward(h.get(),df,grads.data())!=PNAM_OK ||
               pnam_hyper_predict_rows_v1(h.get(),p.data(),p.size(),matrix,3,2,hyper.data(),hyper.size())!=PNAM_OK ||
               hyper!=hyper_ref || pnam_hyper_backward(h.get(),df,after.data())!=PNAM_OK || after!=grads) return 10;
            if(pnam_hyper_predict_rows_v1(h.get(),p.data(),p.size(),matrix,3,1,hyper.data(),hyper.size())!=PNAM_ERR_INVALID ||
               pnam_hyper_predict_rows_v1(h.get(),p.data(),p.size(),matrix,3,2,hyper.data(),hyper.size()-1)!=PNAM_ERR_INVALID) return 11;
        }
        for(size_t row=0;row<3;++row)
            if(pnam_film_forward(f.get(),p.data(),matrix+2*row,lite_ref.data()+row,full_ref.data()+2*row)!=PNAM_OK) return 12;
        if(pnam_film_forward(f.get(),p.data(),controls,wl,wf)!=PNAM_OK ||
           pnam_film_backward(f.get(),dl,df,grads.data())!=PNAM_OK ||
           pnam_film_predict_rows_v1(f.get(),p.data(),p.size(),matrix,3,2,lite.data(),lite.size(),full.data(),full.size())!=PNAM_OK ||
           full!=full_ref || lite!=lite_ref || pnam_film_backward(f.get(),dl,df,after.data())!=PNAM_OK || after!=grads) return 13;
        if(pnam_film_predict_rows_v1(f.get(),p.data(),p.size()-1,matrix,3,2,lite.data(),lite.size(),full.data(),full.size())!=PNAM_ERR_INVALID ||
           pnam_film_predict_rows_v1(f.get(),p.data(),p.size(),matrix,3,2,lite.data(),lite.size()-1,full.data(),full.size())!=PNAM_ERR_INVALID) return 14;
    }
    return 0;
}
