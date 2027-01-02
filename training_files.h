// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include <cstddef>
#include <cstdint>

namespace pnam::training_files {
// JSON bytes supplied by a trusted serializer (the temporary Python adapter).
void write(const char* path,const char* data,size_t bytes);
void save_candidate(const char* directory,uint64_t epoch,const char* data,size_t bytes);
void publish(const char* directory,const char* destination,uint64_t full,uint64_t lite);
void prune(const char* directory,const uint64_t* retained,size_t count);
void late_train(const char* directory,uint64_t epoch,int side,double value);
} // namespace pnam::training_files
