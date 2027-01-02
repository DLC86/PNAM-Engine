// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include <atomic>
#include <chrono>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>

namespace pnam::atomic_file {
namespace fs=std::filesystem;
// Exclusively reserve a sibling directory, then rename a completely written
// file within the same filesystem. Retry transient Windows sharing failures.
template<class Writer> void replace(const fs::path& dst,const char* prefix,Writer writer) {
    if(dst.empty())throw std::invalid_argument("Missing durable file destination");
    auto parent=dst.parent_path();if(parent.empty())parent=".";
    fs::create_directories(parent);
    static std::atomic<uint64_t> serial{0};
    std::random_device random;
    fs::path dir;
    for(int i=0;i<32;++i) {
        auto candidate=parent/(std::string(prefix)+std::to_string(random())+"-"+
                              std::to_string(serial.fetch_add(1,std::memory_order_relaxed)));
        std::error_code ec;
        if(fs::create_directory(candidate,ec)){dir=std::move(candidate);break;}
        if(ec&&ec!=std::errc::file_exists)throw fs::filesystem_error("Durable file temporary directory",candidate,ec);
    }
    if(dir.empty())throw std::runtime_error("Cannot reserve durable file temporary directory");
    struct Cleanup {fs::path dir;~Cleanup(){std::error_code ec;fs::remove_all(dir,ec);}} cleanup{dir};
    auto temp=dir/"payload";
    writer(temp);
    std::error_code ec;
    for(int i=0;i<40;++i) {
        fs::rename(temp,dst,ec);
        if(!ec)return;
        if(i<39)std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    throw fs::filesystem_error("Cannot replace durable file",temp,dst,ec);
}
} // namespace pnam::atomic_file
