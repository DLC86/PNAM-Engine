// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include "checkpoint_npz.h"
#include "training_state.h"
#include <atomic>
#include <chrono>
#include <cmath>
#include <random>
#include <thread>
#include <system_error>

namespace pnam::checkpoint {
namespace fs=std::filesystem;
inline void write_atomic(const char* path,const PnamCheckpointEntryV1* entries,size_t count) {
    require(path&&*path,"Missing checkpoint destination");
    const auto dst=fs::u8path(path);
    auto parent=dst.parent_path();if(parent.empty())parent=".";
    fs::create_directories(parent);
    // Exclusively reserve a sibling directory, so no other writer can choose
    // the same temporary path. A rename within this filesystem is atomic.
    static std::atomic<uint64_t> serial{0};
    std::random_device random;
    fs::path dir;
    for(int i=0;i<32;++i) {
        auto candidate=parent/(".pnam-checkpoint-"+std::to_string(random())+"-"+
                              std::to_string(serial.fetch_add(1,std::memory_order_relaxed)));
        std::error_code ec;
        if(fs::create_directory(candidate,ec)){dir=std::move(candidate);break;}
        if(ec&&ec!=std::errc::file_exists)throw fs::filesystem_error("Checkpoint temporary directory",candidate,ec);
    }
    require(!dir.empty(),"Cannot reserve checkpoint temporary directory");
    struct Cleanup {fs::path dir;~Cleanup(){std::error_code ec;fs::remove_all(dir,ec);}} cleanup{dir};
    auto temp=dir/"archive.npz";
    const auto utf8=temp.u8string();
    auto name=std::string(utf8.begin(),utf8.end());
    write_archive(name.c_str(),entries,count);
    std::error_code ec;
    for(int i=0;i<40;++i) {
        fs::rename(temp,dst,ec);
        if(!ec)return;
        if(i<39)std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    throw fs::filesystem_error("Cannot replace durable checkpoint",temp,dst,ec);
}
inline size_t find(const Reader& reader,const std::string& name) {
    for(size_t i=0;i<reader.count();++i)if(reader.entry(i).name==name)return i;
    return reader.count();
}
inline size_t required(const Reader& reader,const std::string& name) {
    auto i=find(reader,name);if(i==reader.count())throw std::invalid_argument("Missing checkpoint field: "+name);return i;
}
inline void replace_field(const char* path,const PnamCheckpointEntryV1& replacement) {
    require(replacement.name&&key_ok(replacement.name),"Invalid replacement checkpoint key");
    std::vector<Meta> fields;
    std::vector<std::vector<uint8_t>> values;
    {
        Reader reader(path);
        fields.reserve(reader.count());values.reserve(reader.count());
        for(size_t i=0;i<reader.count();++i) {
            fields.push_back(reader.entry(i));auto& m=fields.back();
            values.emplace_back(size_t(m.size));reader.read_field(i,values.back().data(),values.back().size());
        }
    } // close before Windows atomic replacement
    std::vector<PnamCheckpointEntryV1> entries;entries.reserve(fields.size()+1);
    bool replaced=false;
    for(size_t i=0;i<fields.size();++i) {
        auto& m=fields[i];
        if(m.name==replacement.name){entries.push_back(replacement);replaced=true;}
        else entries.push_back({m.name.c_str(),m.dtype.c_str(),m.shape.data(),m.shape.size(),int(m.fortran),
                                values[i].data(),values[i].size()});
    }
    if(!replaced)entries.push_back(replacement);
    write_atomic(path,entries.data(),entries.size());
}
// Checkpoint scalars and arrays are NPY primitive types. Decode byte order
// explicitly; legacy files can contain f64 or signed integer tensors.
inline uint64_t bits(const uint8_t* p,size_t n,bool big) {
    uint64_t raw=0;for(size_t i=0;i<n;++i)raw|=uint64_t(p[big?n-1-i:i])<<(8*i);return raw;
}
inline bool big_endian(const std::string& d) {
    if(d[0]=='>')return true;
    if(d[0]=='='){const uint16_t x=1;return *reinterpret_cast<const uint8_t*>(&x)==0;}
    return false;
}
inline int64_t signed_bits(uint64_t u,size_t n) {
    if(n<8 && (u&(uint64_t(1)<<(n*8-1))))u|=UINT64_MAX<<(n*8);
    int64_t result;std::memcpy(&result,&u,8);return result;
}
inline double real_value(const uint8_t* p,const std::string& d) {
    const size_t n=size_t(item_size(d));const auto u=bits(p,n,big_endian(d));
    if(d[1]=='i')return double(signed_bits(u,n));
    if(d[1]=='u')return double(u);
    require(d[1]=='f',"Expected numeric checkpoint field");
    if(n==8){double f;std::memcpy(&f,&u,8);return f;}
    if(n==4){uint32_t a=uint32_t(u);float f;std::memcpy(&f,&a,4);return f;}
    // IEEE binary16, including old manually converted tensors.
    int e=int((u>>10)&31);double m=double(u&1023);
    double f=e==31?(m?std::numeric_limits<double>::quiet_NaN():std::numeric_limits<double>::infinity()):
        (e?std::ldexp(1.+m/1024.,e-15):std::ldexp(m,-24));
    return (u&0x8000)?-f:f;
}
inline uint64_t unsigned_value(const uint8_t* p,const std::string& d) {
    require(d[1]=='i'||d[1]=='u',"Expected integer checkpoint clock");
    const size_t n=size_t(item_size(d));auto u=bits(p,n,big_endian(d));
    if(d[1]=='i')require(signed_bits(u,n)>=0,"Negative checkpoint clock");return u;
}
inline std::vector<uint8_t> field(Reader& reader,size_t index) {
    const auto& m=reader.entry(index);std::vector<uint8_t> data(size_t(m.size));
    reader.read_field(index,data.data(),data.size());return data;
}
inline uint64_t clock(Reader& reader,const std::string& name) {
    auto i=required(reader,name);const auto& m=reader.entry(i);
    require(m.shape.empty()&&(m.dtype[1]=='i'||m.dtype[1]=='u'),"Invalid checkpoint clock shape or type");
    auto data=field(reader,i);return unsigned_value(data.data(),m.dtype);
}
inline double scalar(Reader& reader,const std::string& name) {
    auto i=required(reader,name);const auto& m=reader.entry(i);
    require(m.shape.empty()&&(m.dtype[1]=='i'||m.dtype[1]=='u'||m.dtype[1]=='f'),"Invalid checkpoint scalar");
    auto data=field(reader,i);return real_value(data.data(),m.dtype);
}
inline bool score(double x){return x>=0.&&!std::isnan(x);}
inline void check_clocks(const PnamTrainingCheckpointClocksV1& c) {
    require(!(c.flags&~7u),"Invalid checkpoint flags");
    require(c.schedule_step>=c.step,"Schedule clock precedes Adam clock");
    require(score(c.best)&&score(c.lite_best),"Invalid best ESR");
}
inline PnamTrainingCheckpointClocksV1 read_clocks(Reader& r) {
    PnamTrainingCheckpointClocksV1 c{};
    c.epoch=clock(r,"epoch");c.step=clock(r,"step");c.best=scalar(r,"best");
    c.schedule_step=c.step;c.lite_best=std::numeric_limits<double>::infinity();
    if(find(r,"schedule_step")!=r.count()){c.flags|=PNAM_CKPT_SCHEDULE;c.schedule_step=clock(r,"schedule_step");}
    if(find(r,"average_count")!=r.count()){c.flags|=PNAM_CKPT_AVERAGE;c.average_count=clock(r,"average_count");}
    if(find(r,"lite_best")!=r.count()){c.flags|=PNAM_CKPT_LITE_BEST;c.lite_best=scalar(r,"lite_best");}
    check_clocks(c);return c;
}
inline std::vector<uint64_t> shape(const PnamTrainingCheckpointBlockV1& b) {
    require(b.ndim<=32&&(!b.ndim||b.shape),"Invalid checkpoint tensor shape");
    std::vector<uint64_t> s;if(b.ndim)s.assign(b.shape,b.shape+b.ndim);
    require(b.count>0&&data_size("<f4",s)==mul(b.count,4),"Checkpoint tensor size mismatch");
    return s;
}
inline void write_training(const char* path,const PnamTrainingCheckpointClocksV1& c,
    const PnamTrainingCheckpointBlockV1* blocks,size_t count,const PnamCheckpointEntryV1* meta,size_t nmeta,bool initial) {
    require(blocks&&count&&count<16000&&(!nmeta||meta)&&nmeta<65535,"Invalid training checkpoint layout");check_clocks(c);
    require(!initial||(c.epoch==0&&c.step==0&&c.schedule_step==0&&c.average_count==0),"Invalid initial checkpoint clocks");
    std::vector<PnamCheckpointEntryV1> entries;entries.reserve(count*4+nmeta+6);
    auto u=[&](const char* name,const uint64_t& v){entries.push_back({name,v<=INT64_MAX?"<i8":"<u8",nullptr,0,0,&v,8});};
    auto d=[&](const char* name,const double& v){entries.push_back({name,"<f8",nullptr,0,0,&v,8});};
    u("epoch",c.epoch);u("step",c.step);d("best",c.best);
    if(c.flags&PNAM_CKPT_LITE_BEST)d("lite_best",c.lite_best);
    if(c.flags&PNAM_CKPT_SCHEDULE)u("schedule_step",c.schedule_step);
    if(c.flags&PNAM_CKPT_AVERAGE)u("average_count",c.average_count);
    for(size_t i=0;i<nmeta;++i)entries.push_back(meta[i]);
    std::vector<std::array<std::string,4>> names(count);
    size_t max_count=0;for(size_t i=0;i<count;++i){shape(blocks[i]);max_count=std::max(max_count,blocks[i].count);}
    std::vector<float> zeros(initial?max_count:0,0.f);
    for(size_t i=0;i<count;++i){
        auto& b=blocks[i];const float* m=initial?zeros.data():b.first,*v=initial?zeros.data():b.second;
        training_state::validate_adam(b.weights,m,v,b.count);
        const bool avg=(c.flags&PNAM_CKPT_AVERAGE)&&b.average;
        require(!(c.flags&PNAM_CKPT_AVERAGE)||!c.average_count||avg,"Missing averaged checkpoint weights");
        if(avg)training_state::validate_weights(b.average,b.count);
        names[i]={"w"+std::to_string(i),"m"+std::to_string(i),"v"+std::to_string(i),"average_w"+std::to_string(i)};
        const float* p[]={b.weights,m,v,b.average};
        for(size_t j=0;j<(avg?4u:3u);++j)
            entries.push_back({names[i][j].c_str(),"<f4",b.shape,b.ndim,0,p[j],size_t(mul(b.count,4))});
    }
    write_atomic(path,entries.data(),entries.size());
}
inline std::vector<float> tensor(Reader& reader,const std::string& name,const std::vector<uint64_t>& dims,size_t count) {
    auto i=required(reader,name);const auto& m=reader.entry(i);
    require(m.shape==dims&&(m.dtype[1]=='f'||m.dtype[1]=='i'),"Native checkpoint tensor does not match the template");
    auto raw=field(reader,i);size_t n=size_t(item_size(m.dtype));std::vector<float> data(count);
    // Usual native checkpoint: byte-for-byte little-endian float32 C order.
    if(!m.fortran&&m.dtype=="<f4"&&!big_endian("=f4")){
        std::memcpy(data.data(),raw.data(),raw.size());return data;
    }
    for(size_t j=0;j<count;++j){
        size_t src=j;
        if(m.fortran){
            src=0;size_t rem=j;
            for(size_t k=dims.size();k--;) {auto digit=rem%dims[k];rem/=dims[k];size_t stride=1;
                for(size_t a=0;a<k;++a)stride*=size_t(dims[a]);src+=size_t(digit)*stride;}
        }
        data[j]=float(real_value(raw.data()+src*n,m.dtype));
    }
    return data;
}
inline void restore_training(Reader& r,const PnamTrainingCheckpointBlockV1* blocks,size_t count) {
    require(blocks&&count,"Missing training checkpoint layout");
    struct Values {std::vector<float> w,m,v,a;};std::vector<Values> values(count);
    for(size_t i=0;i<count;++i){
        const auto& b=blocks[i];auto dims=shape(b);require(b.weights&&b.first&&b.second,"Missing checkpoint destination");
        auto key=std::to_string(i);auto& x=values[i];
        x.w=tensor(r,"w"+key,dims,b.count);x.m=tensor(r,"m"+key,dims,b.count);x.v=tensor(r,"v"+key,dims,b.count);
        training_state::validate_adam(x.w.data(),x.m.data(),x.v.data(),b.count);
        if(b.average){x.a=tensor(r,"average_w"+key,dims,b.count);training_state::validate_weights(x.a.data(),b.count);}
    }
    // Do not partially mutate live model/Adam state if a later tensor fails.
    for(size_t i=0;i<count;++i){
        const auto& b=blocks[i];auto& x=values[i];
        std::copy(x.w.begin(),x.w.end(),b.weights);std::copy(x.m.begin(),x.m.end(),b.first);
        std::copy(x.v.begin(),x.v.end(),b.second);if(b.average)std::copy(x.a.begin(),x.a.end(),b.average);
    }
}
inline void inactive(Reader& r,uint64_t step,int64_t* out,size_t count) {
    auto i=find(r,"inactive_adam_steps");
    if(!count){require(i==r.count(),"Checkpoint is missing its inactive Adam layout");return;}
    require(out&&step<=INT64_MAX,"Invalid inactive Adam clock layout");
    if(i==r.count()){std::fill(out,out+count,step?int64_t(step):-1);return;}
    const auto& m=r.entry(i);require(m.shape==std::vector<uint64_t>{count}&&(m.dtype[1]=='i'||m.dtype[1]=='u'),"Invalid inactive Adam clocks");
    auto data=field(r,i);size_t n=size_t(item_size(m.dtype));std::vector<int64_t> temp(count);
    for(size_t j=0;j<count;++j){auto u=bits(data.data()+j*n,n,big_endian(m.dtype));
        if(m.dtype[1]=='u')require(u<=INT64_MAX,"Inactive Adam clock overflow");
        auto v=m.dtype[1]=='u'?int64_t(u):signed_bits(u,n);require(v>=-1&&(v<0||uint64_t(v)<=step),"Invalid inactive Adam clocks");temp[j]=v;}
    std::copy(temp.begin(),temp.end(),out);
}
inline void guard_state(Reader& r,double* typical,uint64_t* seen,size_t count) {
    require(typical&&seen&&count==2,"Invalid gradient guard layout");
    auto a=required(r,"guard_typical"),b=required(r,"guard_seen");
    const auto& am=r.entry(a);const auto& bm=r.entry(b);
    require(am.shape==std::vector<uint64_t>{count}&&bm.shape==am.shape&&
            (am.dtype[1]=='f'||am.dtype[1]=='i')&&(bm.dtype[1]=='i'||bm.dtype[1]=='u'),"Invalid gradient guard state");
    auto av=field(r,a),bv=field(r,b);std::array<double,2> x{};std::array<uint64_t,2> y{};
    for(size_t j=0;j<count;++j){
        x[j]=real_value(av.data()+j*item_size(am.dtype),am.dtype);
        y[j]=unsigned_value(bv.data()+j*item_size(bm.dtype),bm.dtype);
        require(std::isfinite(x[j])&&x[j]>=0.,"Invalid gradient guard state");
    }
    std::copy(x.begin(),x.end(),typical);std::copy(y.begin(),y.end(),seen);
}
} // namespace pnam::checkpoint
