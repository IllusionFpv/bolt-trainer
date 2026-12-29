// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// The module in place of the hypernetwork, if the job asks for one or the model needs one (modules/conditioner_module.h).
#pragma once

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "job_data.h"
#include "modules.h"

namespace pnam
{
// The one of the job, or null
inline const ModuleChoice* ConditionerChoice(const std::vector<ModuleChoice>& modules)
{
    const ModuleChoice* found = nullptr;
    for (const ModuleChoice& choice : modules)
        if (choice.module->makeConditioner)
        {
            Require(!found, "the modules " + (found ? found->name : "") + " and " + choice.name + " both take the place of the hypernetwork");
            found = &choice;
        }
    return found;
}

// The module that plays the networks of this architecture, with the options written in the model if they are there
inline std::optional<ModuleChoice> ModuleFor(const std::string& architecture, const Json& payload, bool filter)
{
    for (const ListedModule& listed : AllModules())
    {
        if (!(filter ? listed.module->makeFilter != nullptr : listed.module->makeConditioner != nullptr) || !listed.module->architecture || architecture != listed.module->architecture)
            continue;
        const Json metadata = payload.value("metadata", Json::object());
        const Json training = metadata.is_object() ? metadata.value("training", Json::object()) : Json::object();
        const Json written = training.is_object() ? training.value("modules", Json::object()) : Json::object();
        return ReadModules({ { listed.name, written.value(listed.name, Json::object()) } }, filter, "modules",
            [](const std::string& where, const std::string& what) { Require(false, where + ": " + what); }).at(0);
    }
    return {};
}
inline std::optional<ModuleChoice> ConditionerFor(const std::string& architecture, const Json& payload) { return ModuleFor(architecture, payload, false); }
inline std::optional<ModuleChoice> FilterFor(const std::string& architecture, const Json& payload) { return ModuleFor(architecture, payload, true); }

// A part of a model with more networks
inline modules::ConditionerWidth WidthOf(const Json& sub, const Json& weights)
{
    const size_t offset = sub.at("weight_offset"), count = sub.at("weight_count");
    modules::ConditionerWidth width = { sub.at("config"), Vector(count), sub.at("base_weight_count").get<size_t>() - 1 };
    Require(offset + count <= weights.size() && width.networkWeights < count, "the weights of the model do not match its networks");
    for (size_t i = 0; i < count; i++)
        width.weights[i] = (float)weights[offset + i].get<double>();
    return width;
}

inline std::shared_ptr<modules::ConditionerModule> MakeConditioner(const ModuleChoice& choice, const modules::ConditionerSource& source)
{
    std::shared_ptr<modules::ConditionerModule> made;
    try
    {
        made = choice.module->makeConditioner(choice.values, source);
    }
    catch (const std::exception& e)
    {
        Require(false, "the module " + choice.name + " cannot do this model: " + e.what());
    }
    Require(made != nullptr, "the module " + choice.name + " cannot do this model");
    Vector weights[2];
    made->Forward(Vector(source.inputs, 0.0f), weights);
    for (size_t side = 0; side < 2; side++)
        Require(weights[side].size() == (source.widths[side] ? source.widths[side]->networkWeights : 0),
            "the module " + choice.name + " gives another number of weights");
    return made;
}

// With the weights of other chunks (Best::chunk), or those of the model in the job
inline std::shared_ptr<modules::ConditionerModule> JobConditioner(const Job& job, const Vector* lite = nullptr, const Vector* full = nullptr)
{
    const Json& subs = job.payload.at("config").at("submodels");
    modules::ConditionerWidth widths[2] = { WidthOf(subs.at(0), job.payload.at("weights")), WidthOf(subs.at(1), job.payload.at("weights")) };
    if (lite)
        widths[0].weights = *lite;
    if (full)
        widths[1].weights = *full;
    return MakeConditioner(*ConditionerChoice(job.modules), { { &widths[0], &widths[1] }, job.inputs });
}

// Puts the module in the job, in place of the two branches
inline void AttachConditioner(Job& job)
{
    if (!ConditionerChoice(job.modules))
        return;
    job.conditioner = JobConditioner(job);
    for (size_t side = 0; side < 2; side++)
    {
        const modules::ConditionerWidth width = WidthOf(job.payload.at("config").at("submodels").at(side), job.payload.at("weights"));
        job.headScale[side] = width.weights[width.networkWeights];
        job.branches[side] = Branch();
    }
}
}
