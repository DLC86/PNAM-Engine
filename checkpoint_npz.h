// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include "engine.h"
#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

// The legacy training archive is NumPy savez (ZIP STORE + NPY), not pickle.
// Full archive/field CRC checks, no extraction to disk and no external ZIP dependency.
namespace pnam::checkpoint {
inline void require(bool ok,const char* why) { if(!ok) throw std::invalid_argument(why); }
inline uint64_t add(uint64_t a,uint64_t b) {
    require(b<=UINT64_MAX-a,"Checkpoint size overflow"); return a+b;
}
inline uint64_t mul(uint64_t a,uint64_t b) {
    require(!a || b<=UINT64_MAX/a,"Checkpoint size overflow"); return a*b;
}
inline uint32_t narrow(uint64_t n) {
    require(n<UINT32_MAX,"Checkpoint exceeds ZIP32 limit"); return uint32_t(n);
}
inline uint16_t u16(const uint8_t* p) {return uint16_t(p[0])|(uint16_t(p[1])<<8);}
inline uint32_t u32(const uint8_t* p) {return uint32_t(u16(p))|(uint32_t(u16(p+2))<<16);}
inline void put16(std::ostream& f,uint16_t v) {
    const char a[]={char(v),char(v>>8)}; f.write(a,2);
}
inline void put32(std::ostream& f,uint32_t v) {put16(f,uint16_t(v));put16(f,uint16_t(v>>16));}
inline void write(std::ostream& f,const void* p,size_t n) {
    if(n) {require(p!=nullptr,"Missing checkpoint data"); f.write(static_cast<const char*>(p),std::streamsize(n));}
    if(!f) throw std::runtime_error("Checkpoint write failed");
}
inline void read(std::istream& f,void* p,size_t n) {
    if(n) f.read(static_cast<char*>(p),std::streamsize(n));
    require(bool(f),"Truncated checkpoint");
}
inline void seek(std::istream& f,uint64_t pos) {
    f.seekg(std::streamoff(pos));require(bool(f),"Invalid checkpoint offset");
}
inline std::vector<uint8_t> bytes(std::istream& f,size_t n) {
    std::vector<uint8_t> v(n);read(f,v.data(),n);return v;
}
inline uint32_t crc(uint32_t c,const void* data,size_t n) {
    static const auto table=[] {
        std::array<uint32_t,256> t{};
        for(uint32_t i=0;i<256;++i){uint32_t x=i;for(int j=0;j<8;++j)x=(x>>1)^((x&1)?0xedb88320u:0);t[i]=x;}return t;
    }();
    const auto* p=static_cast<const uint8_t*>(data);
    for(size_t i=0;i<n;++i)c=table[(c^p[i])&255]^(c>>8);
    return c;
}
inline bool key_ok(const std::string& k) {
    if(k.empty()||k.size()>255)return false;
    return std::all_of(k.begin(),k.end(),[](unsigned char c){
        return (c>='a'&&c<='z')||(c>='A'&&c<='Z')||(c>='0'&&c<='9')||c=='_';
    });
}
inline uint64_t number(const std::string& s,size_t& pos) {
    require(pos<s.size() && s[pos]>='0' && s[pos]<='9',"Invalid NPY integer");
    uint64_t n=0;while(pos<s.size() && s[pos]>='0' && s[pos]<='9')
        n=add(mul(n,10),uint64_t(s[pos++]-'0'));
    return n;
}
inline uint64_t item_size(const std::string& d) {
    require(d.size()>=3 && (d[0]=='<'||d[0]=='>'||d[0]=='|'||d[0]=='='),"Unsupported NPY dtype");
    size_t i=2;const auto n=number(d,i);require(i==d.size(),"Invalid NPY dtype");
    switch(d[1]) {
    case 'b': require(n==1,"Invalid NPY bool");return n;
    case 'i':case 'u': require(n==1||n==2||n==4||n==8,"Unsupported NPY integer");return n;
    case 'f': require(n==2||n==4||n==8,"Unsupported NPY float");return n;
    case 'S': return n;
    case 'U': return mul(n,4);
    default: throw std::invalid_argument("Unsupported NPY dtype (no objects or structured arrays)");
    }
}
inline uint64_t data_size(const std::string& dtype,const std::vector<uint64_t>& shape) {
    require(shape.size()<=32,"Too many checkpoint dimensions");
    auto n=item_size(dtype);for(auto dim:shape)n=mul(n,dim);
    return n;
}
struct Meta {
    std::string name,dtype;
    std::vector<uint64_t> shape;
    bool fortran=false;
    uint64_t size=0,offset=0;
    uint32_t zip_size=0,zip_crc=0,local=0;
    uint32_t prefix_crc=0xffffffffu;
};
// Parse the restricted literal dictionary of an NPY header; no evaluation.
struct Parser {
    const std::string& s;size_t p=0;
    void space(){while(p<s.size()&&(s[p]==' '||s[p]=='\t'||s[p]=='\r'||s[p]=='\n'))++p;}
    bool take(char c){space();if(p<s.size()&&s[p]==c){++p;return true;}return false;}
    void expect(char c){require(take(c),"Invalid NPY header");}
    std::string quoted(){
        space();require(p<s.size()&&(s[p]=='\''||s[p]=='"'),"Invalid NPY string");
        char q=s[p++];auto a=p;while(p<s.size()&&s[p]!=q){require(s[p]!='\\',"Unsupported NPY escape");++p;}
        require(p<s.size(),"Unterminated NPY string");auto v=s.substr(a,p-a);++p;return v;
    }
    bool boolean(){space();if(s.compare(p,4,"True")==0){p+=4;return true;}
        require(s.compare(p,5,"False")==0,"Invalid NPY order");p+=5;return false;}
    std::vector<uint64_t> dims(){
        std::vector<uint64_t> a;expect('(');if(take(')'))return a;
        do{space();require(a.size()<32,"Too many checkpoint dimensions");a.push_back(number(s,p));
           if(take(')'))return a;expect(',');if(take(')'))return a;}while(true);
    }
    void parse(Meta& m) {
        expect('{');unsigned seen=0;
        while(!take('}')){
            auto key=quoted();expect(':');unsigned b=0;
            if(key=="descr"){b=1;m.dtype=quoted();}
            else if(key=="fortran_order"){b=2;m.fortran=boolean();}
            else if(key=="shape"){b=4;m.shape=dims();}
            else throw std::invalid_argument("Unknown NPY header field");
            require(!(seen&b),"Duplicate NPY field");seen|=b;
            if(take('}'))break;expect(',');
        }
        space();require(seen==7&&p==s.size(),"Incomplete NPY header");m.size=data_size(m.dtype,m.shape);
    }
};
inline std::string npy_header(const Meta& m) {
    std::string dict="{'descr': '"+m.dtype+"', 'fortran_order': "+(m.fortran?"True":"False")+", 'shape': (";
    for(size_t i=0;i<m.shape.size();++i){if(i)dict+=", ";dict+=std::to_string(m.shape[i]);}
    if(m.shape.size()==1)dict+=',';
    dict+="), }";
    const auto padded=((10+dict.size()+1+63)/64)*64-10;
    require(padded<=65535,"NPY header too large");
    dict.append(padded-dict.size()-1,' ');dict+='\n';
    std::string h="\x93NUMPY";h+=char(1);h+=char(0);h+=char(padded);h+=char(padded>>8);h+=dict;return h;
}
inline void write_archive(const char* path,const PnamCheckpointEntryV1* entries,size_t n) {
    require(path&&entries&&n&&n<65535,"Invalid checkpoint archive");
    std::vector<Meta> fields;fields.reserve(n);std::unordered_set<std::string> keys;
    // Validate the entire layout before creating the archive.
    uint64_t total=0,central=0;
    for(size_t i=0;i<n;++i){
        const auto& e=entries[i];require(e.name&&e.dtype&&e.ndim<=32&&(!e.ndim||e.shape),"Invalid checkpoint entry");
        require(e.fortran_order==0||e.fortran_order==1,"Invalid checkpoint memory order");
        Meta m;m.name=e.name;m.dtype=e.dtype;m.fortran=e.fortran_order!=0;
        require(key_ok(m.name)&&keys.insert(m.name).second,"Invalid or duplicate checkpoint key");
        if(e.ndim)m.shape.assign(e.shape,e.shape+e.ndim);
        m.size=data_size(m.dtype,m.shape);require(m.size==e.data_bytes&&(!m.size||e.data),"Checkpoint data size mismatch");
        m.zip_size=narrow(add(npy_header(m).size(),m.size));m.local=narrow(total);
        total=add(total,add(30+m.name.size()+4,m.zip_size));
        central=add(central,46+m.name.size()+4);fields.push_back(std::move(m));
    }
    narrow(add(add(total,central),22));
    std::ofstream f(std::filesystem::u8path(path),std::ios::binary|std::ios::trunc);
    if(!f)throw std::runtime_error("Cannot open checkpoint for writing");
    for(size_t i=0;i<n;++i){
        auto& m=fields[i];const auto& e=entries[i];const auto name=m.name+".npy",h=npy_header(m);
        m.zip_crc=crc(crc(0xffffffffu,h.data(),h.size()),e.data,size_t(m.size))^0xffffffffu;
        put32(f,0x04034b50);put16(f,20);put16(f,0);put16(f,0);put16(f,0);put16(f,33);
        put32(f,m.zip_crc);put32(f,m.zip_size);put32(f,m.zip_size);put16(f,uint16_t(name.size()));put16(f,0);
        write(f,name.data(),name.size());write(f,h.data(),h.size());write(f,e.data,size_t(m.size));
    }
    for(const auto& m:fields){
        const auto name=m.name+".npy";
        put32(f,0x02014b50);put16(f,20);put16(f,20);put16(f,0);put16(f,0);put16(f,0);put16(f,33);
        put32(f,m.zip_crc);put32(f,m.zip_size);put32(f,m.zip_size);put16(f,uint16_t(name.size()));
        put16(f,0);put16(f,0);put16(f,0);put16(f,0);put32(f,0);put32(f,m.local);write(f,name.data(),name.size());
    }
    put32(f,0x06054b50);put16(f,0);put16(f,0);put16(f,uint16_t(n));put16(f,uint16_t(n));
    put32(f,narrow(central));put32(f,narrow(total));put16(f,0);
    f.close();if(!f)throw std::runtime_error("Checkpoint close failed");
}
class Reader {
    std::ifstream f;
    uint64_t central_=0;
    std::vector<Meta> entries_;
    void local(Meta& m,const std::string& name){
        seek(f,m.local);auto h=bytes(f,30);
        require(u32(h.data())==0x04034b50 && u16(h.data()+6)==0 && u16(h.data()+8)==0,"Invalid checkpoint local header");
        auto nl=u16(h.data()+26),el=u16(h.data()+28);
        require(nl==name.size(),"Checkpoint local key mismatch");
        auto localname=bytes(f,nl);require(std::string(localname.begin(),localname.end())==name,"Checkpoint local key mismatch");
        // np.savez uses force_zip64 for individual members; the central
        // directory still supplies the real 32-bit sizes for normal checkpoints.
        uint64_t start=add(add(m.local,30+nl),el);
        require(add(start,m.zip_size)<=central_ && m.zip_size>=10,"Invalid checkpoint member range");
        seek(f,start);auto prefix=bytes(f,8);
        const uint8_t magic[]={0x93,'N','U','M','P','Y'};
        require(std::equal(prefix.begin(),prefix.begin()+6,magic),"Invalid NPY magic");
        int ver=prefix[6];require((ver==1||ver==2||ver==3)&&prefix[7]==0,"Unsupported NPY version");
        auto len=bytes(f,ver==1?2:4);uint32_t n=ver==1?u16(len.data()):u32(len.data());
        uint64_t head=8+len.size()+uint64_t(n);
        require(n>0&&n<=65536&&head<=m.zip_size,"Invalid NPY header length");
        auto raw=bytes(f,n);require(raw.back()=='\n',"Invalid NPY header termination");
        std::string dict(raw.begin(),raw.end());Parser{dict}.parse(m);
        require(m.size==m.zip_size-head,"NPY payload size mismatch");
        m.prefix_crc=crc(crc(crc(0xffffffffu,prefix.data(),prefix.size()),len.data(),len.size()),raw.data(),raw.size());
        m.offset=start+head;
    }
public:
    explicit Reader(const char* path) {
        require(path!=nullptr,"Missing checkpoint path");
        f.open(std::filesystem::u8path(path),std::ios::binary|std::ios::ate);
        if(!f)throw std::runtime_error("Cannot open checkpoint");
        auto end=f.tellg();require(end>=22&&uint64_t(end)<UINT32_MAX,"Invalid or oversized checkpoint");
        const auto size=uint64_t(end), tail=std::min<uint64_t>(size,65557);
        seek(f,size-tail);auto e=bytes(f,size_t(tail));size_t p=e.size()-22;
        while(u32(e.data()+p)!=0x06054b50 || p+22+u16(e.data()+p+20)!=e.size()) {
            require(p>0,"Checkpoint ZIP directory missing");--p;
        }
        const auto* z=e.data()+p;uint32_t count=u16(z+10),csize=u32(z+12);central_=u32(z+16);
        require(u16(z+4)==0&&u16(z+6)==0&&u16(z+8)==count&&count>0&&count<65535,"Unsupported ZIP directory");
        require(add(central_,csize)==size-tail+p,"Invalid ZIP directory range");
        std::unordered_set<std::string> keys;entries_.reserve(count);uint64_t cur=central_;
        for(uint32_t i=0;i<count;++i){
            require(add(cur,46)<=central_+csize,"Truncated ZIP directory");seek(f,cur);auto h=bytes(f,46);
            require(u32(h.data())==0x02014b50&&u16(h.data()+8)==0&&u16(h.data()+10)==0&&u16(h.data()+34)==0,"Unsupported checkpoint ZIP member");
            Meta m;m.zip_crc=u32(h.data()+16);m.zip_size=u32(h.data()+24);m.local=u32(h.data()+42);
            require(m.zip_size==u32(h.data()+20)&&m.zip_size!=UINT32_MAX,"Unsupported checkpoint ZIP size");
            auto nl=u16(h.data()+28),el=u16(h.data()+30),cl=u16(h.data()+32);
            cur=add(cur,46+uint64_t(nl)+el+cl);require(cur<=central_+csize&&nl>4&&nl<=259,"Invalid ZIP key");
            auto namebytes=bytes(f,nl);std::string name(namebytes.begin(),namebytes.end());
            require(name.substr(name.size()-4)==".npy","Checkpoint contains non-NPY member");
            m.name=name.substr(0,name.size()-4);require(key_ok(m.name)&&keys.insert(m.name).second,"Invalid or duplicate checkpoint key");
            local(m,name);entries_.push_back(std::move(m));
        }
        require(cur==central_+csize,"ZIP directory length mismatch");
        std::vector<std::pair<uint64_t,uint64_t>> ranges;
        for(const auto& m:entries_)ranges.emplace_back(m.local,add(m.offset,m.size));
        std::sort(ranges.begin(),ranges.end());
        for(size_t i=1;i<ranges.size();++i)require(ranges[i-1].second<=ranges[i].first,"Overlapping checkpoint entries");
    }
    size_t count()const{return entries_.size();}
    const Meta& entry(size_t i)const{require(i<entries_.size(),"Invalid checkpoint index");return entries_[i];}
    void read_field(size_t i,void* out,size_t n){
        const auto& m=entry(i);require(n==m.size&&(!n||out),"Checkpoint destination size mismatch");
        seek(f,m.offset);read(f,out,n);
        require((crc(m.prefix_crc,out,n)^0xffffffffu)==m.zip_crc,"Checkpoint CRC mismatch");
    }
};
} // namespace pnam::checkpoint
