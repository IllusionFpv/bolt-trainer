// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// An example and a test, not a function of Bolt: Bolt's own hypernetwork as a module in its place (modules/AGENTS.md). The training must be the
// same to the last bit, apart from the epoch of the Lite, that with a module is the one of the Full. Only this test looks inside core/:
// the calculations are in Branch.
#pragma once

#include <stdexcept>

#include "hypernet.h"
#include "module.h"

namespace pnam::modules::same_hypernet
{
class SameHypernet : public ConditionerModule
{
public:
    explicit SameHypernet(const ConditionerSource& source)
    {
        for (size_t side = 0; side < 2; side++)
            if (source.widths[side])
                Read(side, *source.widths[side], source.inputs);
    }

    void Forward(std::span<const float> controls, std::vector<float> (&weights)[2]) const override
    {
        for (size_t side = 0; side < 2; side++)
            weights[side] = count[side] ? Now(side).Forward({ controls.begin(), controls.end() }) : std::vector<float>();
    }

    std::vector<std::vector<float>> Backward(std::span<const float> controls, const std::vector<float> (&gradient)[2]) const override
    {
        std::vector<std::vector<float>> all;
        for (size_t side = 0; side < 2; side++)
        {
            if (gradient[side].empty())    // not trained
            {
                for (size_t i = 0; i < count[side]; i++)
                    all.emplace_back(params[first[side] + i].values.size(), 0.0f);
                continue;
            }
            Branch branch = Now(side);
            branch.Forward({ controls.begin(), controls.end() });
            for (std::vector<float>& g : branch.Backward(gradient[side]))
                all.push_back(std::move(g));
        }
        return all;
    }

    std::vector<float> Export(size_t side, float headScale) const override
    {
        std::vector<float> weights = params[first[side]].values;
        weights.push_back(headScale);
        for (size_t i = 1; i < count[side]; i++)
            weights.insert(weights.end(), params[first[side] + i].values.begin(), params[first[side] + i].values.end());
        weights.insert(weights.end(), shape[side].anchor.begin(), shape[side].anchor.end());
        return weights;
    }

private:
    void Read(size_t side, const ConditionerWidth& width, size_t inputs)
    {
        const nlohmann::json& net = width.config.at("hypernet");
        Branch& branch = shape[side];
        const nlohmann::json& map = net.at("delta_map");
        for (const nlohmann::json& t : map.is_object() ? map.at("targets") : map)
        {
            Target target;
            target.lowRank = t.at("mode") != "full";
            target.offset = t.at("export_offset"), target.count = t.at("numel");
            if (target.lowRank)
                target.rank = t.at("rank"), target.out = t.at("out_features"), target.rest = t.at("rest_features");
            branch.targets.push_back(target);
        }
        const nlohmann::json& activation = net.at("activation");
        branch.slope = (activation.is_string() ? activation : activation.at("name")) == "ReLU" ? 0.0f : 0.01f;
        branch.widths = { inputs };
        for (const nlohmann::json& hidden : net.at("hidden_sizes"))
            branch.widths.push_back(hidden);
        branch.widths.push_back(branch.Positions());

        first[side] = params.size();
        size_t at = 0;
        auto take = [&](size_t n, bool network)
            {
                if (at + n > width.weights.size())
                    throw std::runtime_error("too few weights");
                params.push_back({ { width.weights.begin() + at, width.weights.begin() + at + n }, network });
                at += n;
            };
        take(width.networkWeights, true);
        at++;    // the head scale
        for (size_t i = 0; i + 1 < branch.widths.size(); i++)
            take(branch.widths[i] * branch.widths[i + 1], false), take(branch.widths[i + 1], false);
        branch.anchor.assign(width.weights.begin() + at, width.weights.end());
        if (branch.anchor.size() != branch.Positions())
            throw std::runtime_error("another number of weights");
        count[side] = params.size() - first[side];
    }

    Branch Now(size_t side) const
    {
        Branch branch = shape[side];
        for (size_t i = 0; i < count[side]; i++)
            branch.params.push_back(params[first[side] + i].values);
        return branch;
    }

    Branch shape[2];    // without params
    size_t first[2] = {}, count[2] = {};
};

inline const Module Declared = {
    "hypernetwork as a module", "a test: the same as Bolt's hypernetwork", false,
    { { "mark", 0, 9, 0, "", "changes nothing: a checkpoint is not good for another value" } }, nullptr, false,
    [](std::span<const double>, const ConditionerSource& source) -> std::unique_ptr<ConditionerModule> { return std::make_unique<SameHypernet>(source); }
};
}
