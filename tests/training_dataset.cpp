// SPDX-License-Identifier: GPL-3.0-only
#include "engine.h"
#include <cmath>
#include <limits>
#include <filesystem>
#include <fstream>
#include <chrono>
#include <vector>
#include <string>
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
    namespace fs=std::filesystem;
    const auto temp=fs::temp_directory_path()/("pnam-audio-test-"+std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(temp/"captures_raw");
    struct Cleanup{fs::path p;~Cleanup(){std::error_code ec;fs::remove_all(p,ec);}} cleanup{temp};
    const auto wav=[](const fs::path& file,const std::vector<int>& samples){
        std::ofstream out(file,std::ios::binary);
        auto u=[&](uint32_t val,unsigned bytes){for(unsigned j=0;j<bytes;++j)out.put(char(val>>(8*j)));};
        out.write("RIFF",4);u(uint32_t(36+samples.size()*2),4);out.write("WAVEfmt ",8);u(16,4);
        u(1,2);u(1,2);u(48000,4);u(96000,4);u(2,2);u(16,2);
        out.write("data",4);u(uint32_t(samples.size()*2),4);
        for(int sample:samples)u(uint32_t(sample),2);
    };
    const auto utf8=[](const fs::path& p){auto u=p.u8string();return std::string(u.begin(),u.end());};
    std::vector<int> input(4096,0),target(4096,-3276);
    input[2048]=16384;
    wav(temp/"input.wav",input);wav(temp/"target.wav",target);
    const auto input_path=utf8(temp/"input.wav"),target_path=utf8(temp/"target.wav");
    PnamTrainingCapture* loaded=nullptr;
    if(pnam_training_capture_load_v1(input_path.c_str(),target_path.c_str(),48000,2,"{}","[]",&loaded)||!loaded)return 19;
    Close loaded_close{loaded};
    if(pnam_training_capture_views_v1(loaded,&a,&b,&n,&p,&k)||n!=4096||a[2048]!=.5f||b[0]!=float(-3276./32768.))return 20;
    int rate=0,channels=0;uint64_t total=0;
    if(pnam_training_audio_info_v1(input_path.c_str(),&rate,&channels,&total)||rate!=48000||channels!=1||total!=4096)return 21;
    wav(temp/"captures_raw"/"played.wav",input);wav(temp/"captures_raw"/"raw.wav",target);
    {std::ofstream manifest(temp/"captures_raw"/"manifest.json");
     manifest<<R"({"captures":[{"y_path":"target.wav","playback":"played.wav","raw":"raw.wav","preamble_samples":3000}]})";}
    double noise_power=0.;
    const double sample=-3276./32768.;
    if(pnam_training_pre_blip_noise_v1(target_path.c_str(),48000,&noise_power)||
        std::abs(noise_power-sample*sample)>1e-16)return 22;
    const float* vx[]{x,y,y};const float* vy[]{x,y,y};
    const size_t vl[]{10,10,10};const uint8_t excluded[]{0,1,0};
    auto* plan=pnam_validation_create_v1(vx,vy,vl,excluded,3,2,3);
    if(!plan)return 23;
    struct ClosePlan{PnamValidationPlan* p;~ClosePlan(){pnam_validation_destroy_v1(p);}} close_plan{plan};
    size_t nr=0,nw=0,first=0,count=0;
    if(pnam_validation_counts_v1(plan,&nr,&nw)||nr!=2||nw!=6)return 24;
    if(pnam_validation_group_v1(plan,10,1,&first,&count)||first!=0||count!=3)return 25;
    size_t rr[3],pos[3],sizes[3];
    if(pnam_validation_windows_v1(plan,first,count,rr,pos,sizes)||sizes[2]!=2||pos[2]!=6)return 26;
    double errors[6]{1,2,3,4,5,6};
    if(pnam_validation_submit_v1(plan,0,errors,3)||pnam_validation_submit_v1(plan,3,errors,3))return 27;
    double scores[4];size_t copied=0;
    if(pnam_validation_scores_v1(plan,0,2,scores,&copied)||copied!=2)return 28;
    double mean[2];
    if(pnam_validation_mean_v1(plan,mean)||mean[0]!=(scores[0]+scores[2])/2.)return 29;
    double sse=0.;
    if(pnam_validation_sse_v1(x,y,10,0,&sse)||std::abs(sse-.5)>1e-14)return 30;
    // Whole-split runner: one native CPU graph, partial final window,
    // original source indices, cancellation before the next group.
    const size_t ctx=6346,frame=4;
    std::vector<float> ax(ctx+5,0.f),ay(ctx+5,.25f),bx(ctx+2,0.f),by(ctx+2,.5f);
    const float* sx[]{ax.data(),ax.data(),bx.data()};
    const float* sy[]{ay.data(),ay.data(),by.data()};
    const size_t sl[]{ax.size(),ax.size(),bx.size()};
    const uint8_t se[]{0,1,0};
    std::vector<float> weights(1870,0.f);
    const float* ww[]{weights.data(),weights.data()};
    const int ch[]{3,8};const float sc[]{.02f,.02f};
    auto* pool=pnam_cpu_pool_create(1);
    if(!pool)return 31;
    struct ClosePool{PnamCpuPool* p;~ClosePool(){pnam_cpu_pool_destroy(p);}} close_pool{pool};
    struct Events {std::vector<size_t> rows,progress;bool cancel;bool bad=false;};
    auto event=[](int type,size_t idx,size_t total,const double* score,void* user)->int {
        auto& e=*static_cast<Events*>(user);
        if(type==0)return e.cancel&&!e.progress.empty()?1:0;
        if(type==1){e.rows.push_back(idx);if(total!=2||!score||score[0]!=1.||score[1]!=1.)e.bad=true;}
        if(type==2){e.progress.push_back(idx);if(total!=3)e.bad=true;}
        return 0;
    };
    for(bool cancel:{false,true}){
        ClosePlan split{pnam_validation_create_v1(sx,sy,sl,se,3,ctx,frame)};
        if(!split.p)return 32;
        Events e{{},{},cancel};
        int finished=-1;
        if(pnam_cpu_validation_run_v1(pool,split.p,1,ww,nullptr,ch,sc,0,1,0,0,nullptr,
                event,&e,&finished,mean)||e.bad)return 33;
        if(cancel){
            if(finished||e.progress!=std::vector<size_t>{1}||!e.rows.empty())return 34;
        }else if(!finished||e.rows!=std::vector<size_t>{0,2}||
                 e.progress!=std::vector<size_t>{1,2,3}||mean[0]!=1.||mean[1]!=1.)return 35;
    }
    return 0;
}
