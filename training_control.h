// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include "engine.h"

namespace pnam::training_control {
PnamTrainingControl* create(const char* job,bool static_members);
void destroy(PnamTrainingControl* control);
PnamTrainingControlDecisionV1 decide(PnamTrainingControl* control,uint64_t member,int stage,
    bool pending,uint64_t epoch,uint64_t limit,const char* command_json,const char* holds_json);
uint64_t epoch_target(PnamTrainingControl* control,uint64_t fallback);
const char* export_request(PnamTrainingControl* control);
void export_result(PnamTrainingControl* control,bool ok,const char* error);
} // namespace pnam::training_control
