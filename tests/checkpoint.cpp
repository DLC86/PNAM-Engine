// SPDX-License-Identifier: GPL-3.0-only
#include "engine.h"
#include <array>
#include <algorithm>
#include <iterator>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

int main() {
    const std::string path="pnam-engine-checkpoint-test.npz";
    struct Cleanup {std::string path; ~Cleanup(){std::error_code e;std::filesystem::remove(path,e);}} cleanup{path};
    const int64_t epoch=42;
    const uint64_t dims[]={2,3},zero[]={0};
    const std::array<float,6> values{.125f,-.5f,1.25f,3.75f,-7.f,11.f};
    const uint32_t text[]={0xe0,0x1f3b8};
    const PnamCheckpointEntryV1 entries[]={
        {"epoch","<i8",nullptr,0,0,&epoch,sizeof(epoch)},
        {"w0","<f4",dims,2,0,values.data(),sizeof(values)},
        {"history","<U2",nullptr,0,0,text,sizeof(text)},
        {"empty","<f8",zero,1,0,nullptr,0}
    };
    if(pnam_checkpoint_write_v1(path.c_str(),entries,4))return 1;
    auto* r=pnam_checkpoint_open_v1(path.c_str());if(!r)return 2;
    struct Close {PnamCheckpointReader* r;~Close(){pnam_checkpoint_close_v1(r);}} closer{r};
    if(pnam_checkpoint_count_v1(r)!=4)return 3;
    for(size_t i=0;i<4;++i){
        PnamCheckpointEntryV1 meta{};
        if(pnam_checkpoint_info_v1(r,i,&meta) || std::strcmp(meta.name,entries[i].name) ||
           std::strcmp(meta.dtype,entries[i].dtype) || meta.ndim!=entries[i].ndim ||
           meta.data_bytes!=entries[i].data_bytes || meta.data!=nullptr)return 4;
        for(size_t j=0;j<meta.ndim;++j)if(meta.shape[j]!=entries[i].shape[j])return 5;
        std::vector<uint8_t> data(meta.data_bytes);
        if(pnam_checkpoint_read_v1(r,i,data.data(),data.size()) ||
           (!data.empty()&&std::memcmp(data.data(),entries[i].data,data.size())))return 6;
    }
    if(pnam_checkpoint_read_v1(r,1,nullptr,0)!=PNAM_ERR_INVALID ||
       pnam_checkpoint_info_v1(r,4,nullptr)!=PNAM_ERR_INVALID)return 7;
    pnam_checkpoint_close_v1(r);closer.r=nullptr;
    auto bad=entries[1];bad.data_bytes=1;
    if(pnam_checkpoint_write_v1(path.c_str(),&bad,1)!=PNAM_ERR_INVALID)return 8;
    // The full writer layout is checked before opening/truncating the target.
    r=pnam_checkpoint_open_v1(path.c_str());if(!r)return 9;
    pnam_checkpoint_close_v1(r);
    // Deliberately change a payload byte, keeping header and directory intact.
    std::fstream f(path,std::ios::binary|std::ios::in|std::ios::out);
    std::vector<char> data((std::istreambuf_iterator<char>(f)),{});
    std::array<char,sizeof(values)> needle{};
    std::memcpy(needle.data(),values.data(),needle.size());
    auto pos=std::search(data.begin(),data.end(),needle.begin(),needle.end());
    if(pos==data.end())return 10;
    f.clear();f.seekp(pos-data.begin());f.put(char(*pos^1));f.close();
    r=pnam_checkpoint_open_v1(path.c_str());if(!r)return 11;
    closer.r=r;std::array<float,6> out{};
    if(pnam_checkpoint_read_v1(r,1,out.data(),sizeof(out))!=PNAM_ERR_INVALID)return 12;
    return 0;
}
