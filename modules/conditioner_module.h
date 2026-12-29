// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// A module in place of the hypernetwork: from the controls to the weights of the network (modules/AGENTS.md, "Another conditioner").
// It works on the processor, once for each step: no kernels. Adam, checkpoint, validation, export and bolt eval are of Bolt.
#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "json.hpp"

namespace pnam::modules
{
// A width as it is in the model: at the start of the training, when the best epoch is measured again, in bolt eval
struct ConditionerWidth
{
    nlohmann::json config;         // its "config" in the .pnam: layers, params and what the module needs
    std::vector<float> weights;    // its part of the weights of the .pnam: the network, the head scale, then those of the module
    size_t networkWeights = 0;     // how many are of the network, without the head scale
};

struct ConditionerSource
{
    const ConditionerWidth* widths[2] = {};    // Lite, Full. In a training there are both, in bolt eval maybe only one: the other is null
    size_t inputs = 0;                         // numbers that come from the controls
};

struct ConditionerParameter
{
    std::vector<float> values;
    bool network;    // it follows the learning rate of the network; false: that of the hypernetwork
};

class ConditionerModule
{
public:
    virtual ~ConditionerModule() = default;

    // What is trained, for both widths together. Bolt changes the values between a step and the next, never their number
    std::vector<ConditionerParameter> params;

    // The weights of the network at these controls, [Lite, Full], in the order of the .nam and without the head scale. Those of a width that
    // is not in the source stay empty. More threads may call it together: nothing is kept from here to Backward()
    virtual void Forward(std::span<const float> controls, std::vector<float> (&weights)[2]) const = 0;

    // From the gradient of those weights to that of params, in the same order. A width that is not trained has an empty gradient
    virtual std::vector<std::vector<float>> Backward(std::span<const float> controls, const std::vector<float> (&gradient)[2]) const = 0;

    // The opposite of the source: ConditionerWidth::weights of a width with the values of now
    virtual std::vector<float> Export(size_t width, float headScale) const = 0;
};
}
