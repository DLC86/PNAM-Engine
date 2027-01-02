// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include <cstddef>
struct PnamTrainingModelLayout;
namespace pnam::training_model_layout {
PnamTrainingModelLayout* create(const char* template_json);
PnamTrainingModelLayout* clone(const PnamTrainingModelLayout*);
void destroy(PnamTrainingModelLayout*);
const char* info(PnamTrainingModelLayout*);
const char* export_model(PnamTrainingModelLayout*);
float* storage(PnamTrainingModelLayout*,size_t side,size_t* count);
}
