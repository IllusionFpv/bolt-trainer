// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// How a module presents itself. modules/NAME/NAME.h defines pnam::modules::NAME::Declared, and Bolt does the rest: it reads the
// options from "modules" in the job, checks them, lists them in bolt help modules and writes them in the model (modules/AGENTS.md).
#pragma once

#include <memory>
#include <span>
#include <vector>

#include "conditioner_module.h"
#include "filter_module.h"
#include "loss_module.h"

namespace pnam::modules
{
// A number in the job
struct Option
{
    const char* name;
    double low, high;        // the values accepted, both included
    double standard;         // when the job does not give it
    const char* unit;        // "" = none
    const char* about;       // a few words, for bolt help modules
};

// The name is that of the folder
struct Module
{
    const char* title;       // for the screen: "RMS level loss"
    const char* about;       // one line
    bool forStatic;          // also for static models (.nam)
    std::vector<Option> options;
    std::unique_ptr<LossModule> (*makeLoss)(std::span<const double> values);    // the values are in the order of options. Null: no loss
    bool replacesWaveform = false;    // the loss is in place of Bolt's waveform loss, not added to it: one for each job
    // In place of the hypernetwork: one for each job. An exception = it cannot do this model. Null: no conditioner
    std::unique_ptr<ConditionerModule> (*makeConditioner)(std::span<const double> values, const ConditionerSource& source) = nullptr;
    const char* architecture = nullptr;    // that its networks have in the .pnam: bolt eval calls the module when it finds it
    // After the network: one for each job, only for static models (forStatic true). model: that of the Full, with the filter or without. An
    // exception = it cannot do this model. Null: no filter
    std::unique_ptr<FilterModule> (*makeFilter)(std::span<const double> values, const nlohmann::json& model) = nullptr;
};
}
