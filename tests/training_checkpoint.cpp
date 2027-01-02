// SPDX-License-Identifier: GPL-3.0-only
#include "engine.h"
#include <array>
#include <filesystem>
#include <limits>
#include <string>

int main() {
    const std::string path="pnam-engine-training-checkpoint-test.npz";
    struct Cleanup {std::string path; ~Cleanup(){std::error_code e;std::filesystem::remove(path,e);}} cleanup{path};
    const uint64_t shape[]={2,2},one[]={2};
    std::array<float,4> w{1,2,3,4},m{.1f,.2f,.3f,.4f},v{.01f,.04f,.09f,.16f},avg{2,4,6,8};
    PnamTrainingCheckpointBlockV1 block{shape,2,4,w.data(),m.data(),v.data(),avg.data()};
    PnamTrainingCheckpointClocksV1 clocks{12,34,37,11,.02,.03,PNAM_CKPT_SCHEDULE|PNAM_CKPT_AVERAGE|PNAM_CKPT_LITE_BEST};
    const int64_t inactive[]={-1,11};const uint64_t seen[]={3,5};const double typical[]={.1,.2};
    const PnamCheckpointEntryV1 meta[]={{"inactive_adam_steps","<i8",one,1,0,inactive,sizeof(inactive)},
        {"guard_seen","<u8",one,1,0,seen,sizeof(seen)},{"guard_typical","<f8",one,1,0,typical,sizeof(typical)}};
    if(pnam_training_checkpoint_write_v1(path.c_str(),&clocks,&block,1,meta,3,0))return 1;
    auto* r=pnam_checkpoint_open_v1(path.c_str());if(!r)return 2;
    struct Close {PnamCheckpointReader* r;~Close(){pnam_checkpoint_close_v1(r);}} closer{r};
    PnamTrainingCheckpointClocksV1 got{};
    if(pnam_training_checkpoint_clocks_v1(r,&got)||got.epoch!=12||got.step!=34||got.schedule_step!=37||
       got.average_count!=11||got.best!=.02||got.lite_best!=.03||got.flags!=clocks.flags)return 3;
    std::array<float,4> rw{},rm{},rv{},ra{};
    PnamTrainingCheckpointBlockV1 dest{shape,2,4,rw.data(),rm.data(),rv.data(),ra.data()};
    if(pnam_training_checkpoint_restore_v1(r,&dest,1)||rw!=w||rm!=m||rv!=v||ra!=avg)return 4;
    int64_t inactive_out[2]{};uint64_t seen_out[2]{};double typical_out[2]{};
    if(pnam_training_checkpoint_inactive_v1(r,got.step,inactive_out,2)||
       pnam_training_checkpoint_guard_v1(r,typical_out,seen_out,2)||
       inactive_out[0]!=-1||inactive_out[1]!=11||seen_out[1]!=5||typical_out[0]!=.1)return 5;
    pnam_checkpoint_close_v1(r);closer.r=nullptr;
    v[3]=-1;
    if(pnam_training_checkpoint_write_v1(path.c_str(),&clocks,&block,1,meta,3,0)!=PNAM_ERR_INVALID)return 6;
    r=pnam_checkpoint_open_v1(path.c_str());if(!r)return 7;closer.r=r;
    if(pnam_training_checkpoint_restore_v1(r,&dest,1)||rv[3]!=.16f)return 8;
    pnam_checkpoint_close_v1(r);closer.r=nullptr;
    const uint32_t history[]={91,93};
    const PnamCheckpointEntryV1 history_entry{"history","<U2",nullptr,0,0,history,sizeof(history)};
    if(pnam_checkpoint_replace_field_v1(path.c_str(),&history_entry))return 9;
    r=pnam_checkpoint_open_v1(path.c_str());if(!r)return 10;closer.r=r;
    if(pnam_training_checkpoint_restore_v1(r,&dest,1)||rv[3]!=.16f)return 11;
    pnam_checkpoint_close_v1(r);closer.r=nullptr;
    PnamTrainingCheckpointClocksV1 init{0,0,0,0,std::numeric_limits<double>::infinity(),
       std::numeric_limits<double>::infinity(),PNAM_CKPT_SCHEDULE|PNAM_CKPT_LITE_BEST};
    block.first=nullptr;block.second=nullptr;block.average=nullptr;dest.average=nullptr;
    if(pnam_training_checkpoint_write_v1(path.c_str(),&init,&block,1,nullptr,0,1))return 12;
    r=pnam_checkpoint_open_v1(path.c_str());if(!r)return 13;closer.r=r;
    if(pnam_training_checkpoint_restore_v1(r,&dest,1)||rw!=w||rm!=std::array<float,4>{}||rv!=std::array<float,4>{})return 14;
    return 0;
}
