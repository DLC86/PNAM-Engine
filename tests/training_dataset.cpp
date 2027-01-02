// SPDX-License-Identifier: GPL-3.0-only
#include "engine.h"
#include <cmath>
#include <limits>
int main(){
    const float x[]{0,.125f,.25f,.375f,.5f,.625f,.75f,.875f,1.f,1.f};
    const float y[]{0,.125f,.25f,.375f,.5f,.625f,.75f,.875f,.5f,.5f};
    const char* row=R"({"start_samples":-9,"stop_samples":-1,"delay":2,"input_gain":0,"y_scale":0.5,
        "params":{"Knob":3,"Switch":"Mid"},"require_unclipped_raw_output":true})";
    const char* specs=R"([{"name":"Knob","min":0,"max":10},{"name":"Switch","type":"switch",
        "options":[{"name":"High","value":2},{"name":"Mid","value":1},{"name":"Low","value":0}]}])";
    auto* c=pnam_training_capture_create_v1(x,y,10,48000,2,row,specs);
    if(!c)return 1;
    struct Close{PnamTrainingCapture* c;~Close(){pnam_training_capture_destroy_v1(c);}} close{c};
    float *a,*b,*p;size_t n,k;
    if(pnam_training_capture_views_v1(c,&a,&b,&n,&p,&k)||n!=6||k!=4)return 2;
    for(size_t i=0;i<n;++i)if(a[i]!=x[i+1]||b[i]!=y[i+3]*.5f)return 3;
    if(p[0]!=-.4f||p[1]!=0||p[2]!=1||p[3]!=0)return 4;
    double expected=0.,power=0.,norm=0.;
    for(size_t i=0;i<n;++i)expected+=double(b[i]*b[i]);
    if(pnam_training_audio_power_v1(b,n,1,&power)||power!=expected)return 5;
    if(pnam_training_audio_normalization_v1(b,n,nullptr,&norm)||
        std::abs(norm-std::pow(10.,-.9)/std::sqrt(power/double(n)))>1e-14)return 6;
    double saved=norm;
    if(pnam_training_audio_normalization_v1(b,n,&saved,&norm)||saved!=norm)return 7;
    saved*=2;
    if(!pnam_training_audio_normalization_v1(b,n,&saved,&norm))return 8;
    if(pnam_training_audio_scale_v1(b,n,2.)||b[0]!=y[3]||y[3]!=.375f)return 9;
    size_t train=0,val=0;
    if(pnam_training_window_counts_v1(n,2,3,&train,&val)||train!=1||val!=2)return 10;
    auto* invalid=pnam_training_capture_create_v1(x,y,10,48000,2,R"({"delay":0.5})","[]");
    if(invalid){pnam_training_capture_destroy_v1(invalid);return 11;}
    const float quiet[]{.001f,-.001f,.001f,-.001f};
    const float loud[]{.5f,-.5f,.5f,-.5f};
    const float mute[]{0,0,0,0};
    const float* targets[]{quiet,loud,mute};
    const size_t lengths[]{4,4,4};
    const uint8_t flags[]{0,0,1};
    double energies[6]{};
    if(pnam_training_corpus_energies_v1(targets,lengths,flags,3,0,.5,30.,energies))return 12;
    const double q=double(quiet[0])*quiet[0];
    if(energies[0]!=q||energies[2]!=.25||energies[4]!=(q+.25)/2.)return 13;
    if(pnam_training_corpus_energies_v1(targets,lengths,flags,3,1,.5,30.,energies)||
       energies[0]!=0.||energies[4]!=(q+.25)/2.||energies[5]!=energies[4])return 14;
    const uint8_t no_mute[]{0,0,0};
    if(!pnam_training_corpus_energies_v1(targets,lengths,no_mute,3,0,.5,30.,energies))return 15;
    double scales[2],noise=.5;
    if(pnam_training_loss_scales_v1(loud,4,R"({"snr_weighted_loss_normalization":true})",
        0,&noise,1,scales)||scales[0]!=.1||scales[1]!=.2)return 16;
    if(pnam_training_loss_scales_v1(mute,4,R"({"rms_loss_normalization":true,"synthetic_mute_reference_rms":true})",
        1,nullptr,1,scales)||scales[0]!=1.||scales[1]!=1.)return 17;
    const double pairs[]{.125,.25,.25,.5,.5,1.};
    if(pnam_training_esr_reduce_v1(pairs,3,.5,scales)||scales[0]!=1.75||scales[1]!=3.5)return 18;
    return 0;
}
