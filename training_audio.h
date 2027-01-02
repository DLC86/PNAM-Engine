// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include "training_dataset.h"
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>

namespace pnam::training_audio {
namespace fs=std::filesystem;
using training_dataset::require;
using training_dataset::Json;
struct Unsupported : std::runtime_error { using std::runtime_error::runtime_error; };
inline fs::path path(const char* p){
    require(p&&*p,"Missing audio path");return fs::u8path(p);
}
inline uint64_t uint_bytes(const unsigned char* p,unsigned n,bool big=false){
    uint64_t x=0;
    for(unsigned i=0;i<n;++i)x=(x<<8)|p[big?i:n-1-i];
    return x;
}
inline bool tag(const unsigned char* p,const char* s){return std::memcmp(p,s,4)==0;}

// Read uncompressed WAVE directly. Keep the stream open and support bounded
// partial reads (noise measurement needs only the actual preamble/quiet range).
// Unknown codecs/container variants explicitly request the migration adapter;
// corrupt/truncated supported files report an error rather than decoding garbage.
class Wave {
    std::ifstream file;
    bool big=false,rf64=false,extensible=false,floating=false;
    unsigned bits=0,bytes=0;
    uint64_t data=0,frames=0;
    int rate_=0,channels_=0;
    void read_at(uint64_t offset,unsigned char* dst,size_t count){
        require(offset<=uint64_t(std::numeric_limits<std::streamoff>::max())&&
                count<=size_t(std::numeric_limits<std::streamsize>::max()),"WAV offset overflow");
        file.seekg(static_cast<std::streamoff>(offset));
        require(bool(file),"Cannot seek WAV file");
        file.read(reinterpret_cast<char*>(dst),static_cast<std::streamsize>(count));
        require(bool(file),"Truncated WAV file");
    }
public:
    explicit Wave(const fs::path& filename):file(filename,std::ios::binary){
        require(bool(file),"Cannot open audio file");
        file.seekg(0,std::ios::end);
        const auto end=file.tellg();
        require(end>=0,"Cannot read audio file size");
        const uint64_t size=static_cast<uint64_t>(end);
        if(size<12)throw Unsupported("Unrecognized audio container");
        unsigned char h[12];read_at(0,h,12);
        rf64=tag(h,"RF64");big=tag(h,"RIFX");
        if(!(rf64||big||tag(h,"RIFF"))||!tag(h+8,"WAVE"))throw Unsupported("Unsupported audio container");
        uint64_t limit=size,ds_data=0,ds_samples=0;
        bool have_ds=false,have_fmt=false,have_data=false;
        if(!rf64){
            const auto riff=uint_bytes(h+4,4,big);
            require(riff>=4&&riff<=size-8,"Truncated or invalid RIFF container");
            limit=riff+8;
        }
        for(uint64_t pos=12;pos<=limit&&limit-pos>=8;){
            unsigned char ch[8];read_at(pos,ch,8);
            uint64_t length=uint_bytes(ch+4,4,big),body=pos+8;
            if(rf64&&tag(ch,"ds64")){
                require(!have_ds&&length>=28&&length<=limit-body,"Invalid RF64 ds64 chunk");
                unsigned char ds[28];read_at(body,ds,28);
                const auto riff=uint_bytes(ds,8);
                ds_data=uint_bytes(ds+8,8);ds_samples=uint_bytes(ds+16,8);
                require(riff>=4&&riff<=size-8,"Truncated or invalid RF64 container");
                limit=riff+8;require(body<=limit&&length<=limit-body,"Invalid RF64 ds64 size");
                have_ds=true;
            }
            if(rf64&&length==0xffffffffu){
                if(!tag(ch,"data")||!have_ds||have_data)throw Unsupported("Unsupported RF64 chunk table");
                length=ds_data;
            }
            require(length<=limit-body,"Truncated WAV chunk");
            if(tag(ch,"fmt ")){
                require(!have_fmt&&length>=16,"Invalid WAV format chunk");
                unsigned char fmt[40]{};read_at(body,fmt,size_t(std::min<uint64_t>(length,40)));
                auto format=uint_bytes(fmt,2,big);
                channels_=int(uint_bytes(fmt+2,2,big));
                const auto rate=uint_bytes(fmt+4,4,big);
                require(rate>0&&rate<=uint64_t(INT32_MAX)&&channels_>0,"Invalid WAV sample rate or channels");
                rate_=int(rate);
                const auto align=uint_bytes(fmt+12,2,big);
                bits=unsigned(uint_bytes(fmt+14,2,big));
                if(format==0xfffe){
                    if(big||length<40||uint_bytes(fmt+16,2)<22)
                        throw Unsupported("Unsupported WAVE_FORMAT_EXTENSIBLE layout");
                    // KSDATAFORMAT_SUBTYPE_PCM / IEEE_FLOAT share this GUID suffix.
                    static constexpr unsigned char suffix[14]={0,0,0,0,0x10,0,0x80,0,0,0xaa,0,0x38,0x9b,0x71};
                    if(std::memcmp(fmt+26,suffix,14)!=0)throw Unsupported("Unsupported WAV subtype GUID");
                    format=uint_bytes(fmt+24,2);
                    const auto valid=uint_bytes(fmt+18,2);
                    if(valid!=0&&valid!=bits)throw Unsupported("Unsupported packed WAV valid-bit layout");
                    extensible=true;
                }
                floating=format==3;
                if((format!=1&&format!=3)||
                   (floating?(bits!=32&&bits!=64):(bits!=8&&bits!=16&&bits!=24&&bits!=32)))
                    throw Unsupported("Unsupported WAV codec or sample width");
                bytes=bits/8;
                if(align!=uint64_t(channels_)*bytes)throw Unsupported("Unsupported WAV block alignment");
                have_fmt=true;
            }else if(tag(ch,"data")){
                if(have_data)throw Unsupported("Multiple WAV data chunks");
                if(!have_fmt)throw Unsupported("WAV data before format");
                data=body;have_data=true;
                const uint64_t stride=uint64_t(channels_)*bytes;
                require(length%stride==0,"Incomplete WAV audio frame");
                frames=length/stride;
                if(rf64&&ds_samples&&ds_samples!=frames)throw Unsupported("Unsupported RF64 sample count");
                // Audio files have one data chunk; metadata after it is not
                // necessary to decode the same audio as SoundFile.
                break;
            }
            if(length==limit-body)break;
            pos=body+length+(length&1u);
        }
        require(have_fmt&&have_data&&(!rf64||have_ds),"Missing WAV format or audio data");
    }
    int rate()const{return rate_;}
    int channels()const{return channels_;}
    uint64_t count()const{return frames;}
    // Old wavio path reads classic integer PCM as float64; preserve it
    // exactly, including avoiding its unsigned 8-bit ambiguity.
    bool legacy_pcm()const{return !big&&!rf64&&!extensible&&!floating&&bits!=8;}
    template<class T> std::vector<T> read(uint64_t first,uint64_t count){
        require(channels_==1&&first<=frames&&count<=frames-first,"Invalid mono WAV range");
        require(count<=std::vector<T>().max_size(),"WAV is too large");
        std::vector<T> out(static_cast<size_t>(count));
        std::array<unsigned char,65536> buffer{};
        for(uint64_t done=0;done<count;){
            const size_t take=size_t(std::min<uint64_t>(count-done,buffer.size()/bytes));
            read_at(data+(first+done)*bytes,buffer.data(),take*bytes);
            for(size_t i=0;i<take;++i){
                const auto u=uint_bytes(buffer.data()+i*bytes,bytes,big);
                if(floating&&bits==32){
                    uint32_t v=uint32_t(u);float f;std::memcpy(&f,&v,4);
                    out[size_t(done)+i]=static_cast<T>(f);
                }else if(floating){
                    double f;std::memcpy(&f,&u,8);
                    out[size_t(done)+i]=static_cast<T>(f);
                }else{
                    const uint64_t half=uint64_t(1)<<(bits-1);
                    const int64_t value=bits==8?int64_t(u)-128:
                        u>=half?int64_t(u)-int64_t(half*2):int64_t(u);
                    out[size_t(done)+i]=static_cast<T>(double(value)/double(half));
                }
            }
            done+=take;
        }
        return out;
    }
};
inline std::vector<double> legacy_read(Wave& w,int rate,uint64_t start,uint64_t stop){
    require(w.rate()==rate&&w.channels()==1,"Expected mono raw recording at the project sample rate");
    require(start<stop&&stop<=w.count(),"Raw recording has no usable pre-blip silence");
    if(!w.legacy_pcm())throw Unsupported("Legacy raw recording PCM format requires compatibility decoder");
    return w.read<double>(start,stop-start);
}
inline std::pair<size_t,size_t> noise_interval(const std::vector<double>& played){
    double peak=0.;
    for(double x:played)peak=std::max(peak,std::abs(x));
    require(peak>0.,"No impulses found in the played preamble");
    size_t best=0,prev=0;
    bool found=false;
    for(size_t i=0;i<played.size();++i)if(std::abs(played[i])>.5*peak){
        if(!found){best=prev=i;found=true;}
        else if(i-prev>8)break;
        else{if(std::abs(played[i])>std::abs(played[best]))best=i;prev=i;}
    }
    require(found,"No impulses found in the played preamble");
    return {best/2,(best/4)*3+(best%4)*3/4};
}
// I0 power series converges rapidly for the fixed Kaiser beta=14.
inline double i0(double x){
    double term=1.,sum=1.;const double a=x*x/4.;
    for(unsigned k=1;k<128;++k){term*=a/(double(k)*k);sum+=term;if(term<=sum*1e-17)break;}
    return sum;
}
inline std::vector<double> fractional_delay(const std::vector<double>& audio,double shift){
    constexpr int half=256,taps=2*half+1;constexpr double beta=14.,pi=3.1415926535897932384626433832795;
    if(shift==0.)return audio;
    require(audio.size()>size_t(half),"Audio is too short to shift with a 513-tap kernel");
    std::array<double,taps> kernel{};const double norm=i0(beta);
    for(int k=0;k<taps;++k){
        const double offset=k-half-shift;
        const double sinc=offset==0.?1.:std::sin(pi*offset)/(pi*offset);
        const double pos=std::clamp(offset/(half+.5),-1.,1.);
        kernel[k]=sinc*(i0(beta*std::sqrt(1.-pos*pos))/norm);
    }
    const double sum=training_dataset::pairwise(0,kernel.size(),[&](size_t k){return kernel[k];});
    for(auto& k:kernel)k/=sum;
    std::vector<double> result(audio.size());
    const int64_t n=static_cast<int64_t>(audio.size());
    for(int64_t i=0;i<n;++i){
        double v=0.;
        for(int k=0;k<taps;++k){
            int64_t j=i+half-k;
            if(j<0)j=-j;
            else if(j>=n)j=2*(n-1)-j;
            v+=audio[size_t(j)]*kernel[k];
        }
        result[size_t(i)]=v;
    }
    return result;
}
inline fs::path filename(const Json& value){
    require(value.is_string(),"Expected a WAV filename in captures_raw");
    auto name=fs::u8path(value.get<std::string>());
    require(!name.empty()&&name.filename()==name&&name!="."&&name!="..","Expected a WAV filename in captures_raw");
    return name;
}
inline double pre_blip_noise(const fs::path& capture_path,int rate){
    require(rate>0,"Invalid noise sample rate");
    // Match the existing nearest ancestor search, resolving capture symlinks.
    const auto capture=fs::weakly_canonical(fs::absolute(capture_path));
    fs::path root=capture.parent_path(),raw_dir,manifest;
    while(!root.empty()){
        raw_dir=root/"captures_raw";manifest=raw_dir/"manifest.json";
        if(fs::is_regular_file(manifest))break;
        if(root==root.parent_path())throw std::invalid_argument("No raw recording manifest");
        root=root.parent_path();
    }
    require(!root.empty(),"No raw recording manifest");
    std::ifstream f(manifest,std::ios::binary);require(bool(f),"Cannot read raw manifest");
    const auto j=Json::parse(f);
    require(j.is_object()&&j.contains("captures")&&j["captures"].is_array(),"Expected a captures list");
    const auto relative=capture.lexically_relative(root);
    const Json* record=nullptr;
    for(const auto& r:j["captures"]){
        if(r.is_object()&&r.contains("y_path")&&r["y_path"].is_string()&&
           fs::u8path(r["y_path"].get<std::string>()).lexically_normal()==relative.lexically_normal()){
            require(!record,"Expected exactly one matching capture record");record=&r;
        }
    }
    require(record,"Expected exactly one matching capture record");
    const auto playback_name=filename(record->contains("main_playback")?record->at("main_playback"):record->at("playback"));
    const auto raw_name=filename(record->at("raw"));
    const auto preamble=training_dataset::integer(record->at("preamble_samples"));
    Wave playback(raw_dir/playback_name);
    require(preamble>0&&uint64_t(preamble)<=playback.count(),"Invalid playback preamble length");
    auto [start,stop]=noise_interval(legacy_read(playback,rate,0,uint64_t(preamble)));
    Wave raw(raw_dir/raw_name);
    auto samples=legacy_read(raw,rate,start,stop);
    const auto passes=training_dataset::get(*record,"passes");
    if(training_dataset::truth(passes)){
        require(passes.is_array(),"Invalid raw pass list");
        std::fill(samples.begin(),samples.end(),0.);
        for(const auto& take:passes){
            const auto name=filename(take.at("raw"));
            const double shift=training_dataset::number(take.at("alignment_shift"));
            const auto whole=training_dataset::integral(training_dataset::round_even(shift));
            // Avoid signed overflow for malicious offsets.
            const auto shift_index=[&](size_t x)->uint64_t{
                if(whole>=0){require(uint64_t(whole)<=x,"Raw pass has no usable aligned pre-blip silence");return x-uint64_t(whole);}
                const uint64_t magnitude=uint64_t(-(whole+1))+1;
                require(magnitude<=std::numeric_limits<uint64_t>::max()-x,"Raw pass offset overflow");
                return x+magnitude;
            };
            Wave pass(raw_dir/name);
            auto segment=legacy_read(pass,rate,shift_index(start),shift_index(stop));
            if(shift!=double(whole))segment=fractional_delay(segment,shift-double(whole));
            for(size_t i=0;i<samples.size();++i)samples[i]+=segment[i];
        }
        for(auto& x:samples)x/=double(passes.size());
    }
    const double noise=training_dataset::pairwise(0,samples.size(),[&](size_t i){return samples[i]*samples[i];})/double(samples.size());
    require(std::isfinite(noise),"Non-finite pre-blip noise power");
    return noise;
}
}
