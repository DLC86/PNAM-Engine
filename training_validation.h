// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include "training_dataset.h"

namespace pnam::training_validation {
using training_dataset::require;
struct Row {
    size_t source,first,count;
    const float* input;
    const float* target; // already offset by receptive field
    size_t samples;
    double power;
};
struct Window {
    size_t row,start,frames;
};
// Borrowed decoded arrays live for the duration of a split.
// Native plan retains complete and short final windows in original order.
struct Plan {
    size_t context,frames,total=0,cursor=0,completed=0;
    std::vector<Row> rows;
    std::vector<std::array<double,2>> scores;
    std::array<double,2> partial{0.,0.};
    Plan(const float* const* x,const float* const* y,const size_t* lengths,const uint8_t* exclude,
         size_t count,size_t ctx,size_t window):context(ctx),frames(window){
        require(x&&y&&lengths&&exclude&&frames,"Invalid validation layout");
        for(size_t i=0;i<count;++i){
            if(exclude[i])continue;
            require(x[i]&&y[i]&&lengths[i]>context,"Capture is too short for validation");
            const size_t n=lengths[i]-context;
            const double power=training_dataset::power(y[i]+context,n,true);
            if(power==0.)continue;
            const size_t windows=n/frames+(n%frames!=0);
            require(windows<=std::numeric_limits<size_t>::max()-total,"Validation window count overflow");
            rows.push_back({i,total,windows,x[i],y[i]+context,n,power});
            total+=windows;
        }
        scores.resize(rows.size());
    }
    size_t row_at(size_t index)const{
        require(index<total,"Invalid validation window index");
        const auto it=std::upper_bound(rows.begin(),rows.end(),index,[](size_t i,const Row& r){return i<r.first;});
        return size_t((it-rows.begin())-1);
    }
    Window window(size_t index)const{
        const size_t r=row_at(index);
        const auto& row=rows[r];
        const size_t start=(index-row.first)*frames;
        return {r,start,std::min(frames,row.samples-start)};
    }
    size_t group(size_t limit,bool per_capture)const{
        require(limit>0,"Invalid validation group size");
        if(cursor==total)return 0;
        size_t n=std::min(limit,total-cursor);
        if(per_capture){
            const auto& r=rows[row_at(cursor)];
            n=std::min(n,r.first+r.count-cursor);
        }
        return n;
    }
    void submit(size_t first,const double* errors,size_t n){
        require(first==cursor&&errors&&n&&n<=total-cursor&&n<=std::numeric_limits<size_t>::max()/2,
                "Invalid or out-of-order validation result block");
        for(size_t i=0;i<n;++i){
            partial[0]+=errors[i*2];partial[1]+=errors[i*2+1];
            ++cursor;
            const auto& r=rows[completed];
            if(cursor==r.first+r.count){
                scores[completed++]={partial[0]/r.power,partial[1]/r.power};
                partial={0.,0.};
            }
        }
    }
    void mean(double* out)const{
        require(out&&completed==rows.size()&&!rows.empty(),"Validation requires complete non-silent audio");
        double a=0.,b=0.;
        for(const auto& v:scores){a+=v[0];b+=v[1];}
        out[0]=a/double(rows.size());out[1]=b/double(rows.size());
    }
};
// The backend supplies one bounded error block. The split runner owns the
// complete scheduling, score reduction and notification order.
template<class Dispatch,class Notify>
int run(Plan& plan,size_t limit,bool per_capture,Dispatch&& dispatch,Notify&& notify,
        int* finished,double* mean){
    require(finished&&mean&&limit&&limit<=std::numeric_limits<size_t>::max()/2&&
            plan.cursor==0&&!plan.rows.empty(), "Invalid validation split runner");
    *finished=0;
    std::vector<double> errors;
    while(const size_t count=plan.group(limit,per_capture)){
        const size_t first=plan.cursor;
        if(notify(0,first,plan.total,nullptr))return 0;
        errors.resize(count*2);
        const int rc=dispatch(first,count,errors.data());
        if(rc)return rc;
        const size_t old=plan.completed;
        plan.submit(first,errors.data(),count);
        for(size_t row=old;row<plan.completed;++row)
            if(notify(1,plan.rows[row].source,plan.rows.size(),plan.scores[row].data()))return 0;
        if(notify(2,plan.cursor,plan.total,nullptr))return 0;
    }
    plan.mean(mean);
    *finished=1;
    return 0;
}
// CPU and legacy GPU predictors subtract and square in binary32; the
// evaluation-only GPU path instead subtracts/squares in binary64.
// Keep NumPy's buffered cast reduction for the former and its contiguous
// double pairwise reduction for the latter.
inline double squared_error(const float* prediction,const float* target,size_t n,bool wide){
    require(prediction&&target&&n,"Invalid validation prediction");
    if(wide)return training_dataset::pairwise(0,n,[&](size_t i){
        const double d=double(prediction[i])-double(target[i]);return d*d;
    });
    double sum=0.;
    for(size_t i=0;i<n;){
        const auto count=std::min(size_t(8192),n-i);
        sum+=training_dataset::pairwise(i,count,[&](size_t j){
            const float d=prediction[j]-target[j];const float square=d*d;return double(square);
        });i+=count;
    }
    return sum;
}
}
