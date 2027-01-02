// SPDX-License-Identifier: GPL-3.0-only
#pragma once
struct PnamTrainingProgress;
namespace pnam::training_progress {
PnamTrainingProgress* create(const char* path,const char* initial,double origin);
void destroy(PnamTrainingProgress*);
void start(PnamTrainingProgress*);
void update(PnamTrainingProgress*,const char* changes);
const char* get(PnamTrainingProgress*,const char* key);
const char* warning(PnamTrainingProgress*);
void stop(PnamTrainingProgress*,bool flush);
}
