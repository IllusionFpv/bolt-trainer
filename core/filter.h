// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// The module after the network, if the job asks for one or the model needs one (modules/filter_module.h). Its weights stay after those of
// the network in Branch::params[0], so Adam, the checkpoint and the best epoch do not know about it.
#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include "conditioner.h"

namespace pnam
{
// The one of the job, or null
inline const ModuleChoice* FilterChoice(const std::vector<ModuleChoice>& modules)
{
    const ModuleChoice* found = nullptr;
    for (const ModuleChoice& choice : modules)
        if (choice.module->makeFilter)
        {
            Require(!found, "the modules " + (found ? found->name : "") + " and " + choice.name + " are both a filter after the network");
            found = &choice;
        }
    return found;
}

struct FilteredNetwork
{
    std::shared_ptr<const modules::FilterModule> filter;
    Json network;      // the .nam of the network alone
    Vector weights;    // of the filter
};

// A module and the model of a width: with the filter (from a .nam or from ParaNAM Trainer), or only the network
inline FilteredNetwork MakeFilter(const ModuleChoice& choice, const Json& model, std::shared_ptr<const modules::FilterModule> made = nullptr)
{
    FilteredNetwork result = { std::move(made), {}, {} };
    try
    {
        if (!result.filter)
            result.filter = choice.module->makeFilter(choice.values, model);
        if (result.filter)
            result.weights = result.filter->Split(model, result.network);
    }
    catch (const std::exception& e)
    {
        Require(false, "the module " + choice.name + " cannot do this model: " + e.what());
    }
    Require(result.filter && result.weights.size() == result.filter->Weights() && result.network.is_object()
            && result.network.value("architecture", "") == "WaveNet",
        "the module " + choice.name + " cannot do this model");
    return result;
}

// The model of a width taken apart, if it is not a network alone
inline FilteredNetwork SplitModel(const Json& model, const Json& payload)
{
    const std::string kind = model.value("architecture", "");
    if (kind == "WaveNet")
        return { nullptr, model, {} };
    const std::optional<ModuleChoice> choice = FilterFor(kind, payload);
    Require(choice.has_value(), "the network " + kind + ": this Bolt has no module for it");
    return MakeFilter(*choice, model);
}

// Puts the module in a static job and leaves only the networks in payload. Returns the weights of the filter of [Lite, Full], for AddFilterWeights()
inline std::array<Vector, 2> AttachFilter(Job& job, Json& payload)
{
    std::array<Vector, 2> weights;
    const ModuleChoice* choice = FilterChoice(job.modules);
    for (const size_t side : { 1, 0 })
    {
        Json& model = payload.at("config").at("submodels").at(side).at("model");
        if (!choice)
        {
            const std::string kind = model.value("architecture", "WaveNet");
            Require(kind == "WaveNet", "the network " + kind + ": it takes a module after the network (bolt_modules)");
            continue;
        }
        FilteredNetwork parts = MakeFilter(*choice, model, job.filter);
        job.filter = parts.filter;
        job.filterContext = parts.filter->Context();
        model = std::move(parts.network);
        weights[side] = std::move(parts.weights);
    }
    return weights;
}

inline void AddFilterWeights(Job& job, const std::array<Vector, 2>& weights)
{
    for (size_t side = 0; side < 2; side++)
        if (!weights[side].empty())    // with a module in place of the hypernetwork the branches have no weights
            job.branches[side].params[0].insert(job.branches[side].params[0].end(), weights[side].begin(), weights[side].end());
}
}
