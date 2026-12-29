// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// A module after the network: a filter with weights of its own, trained with it (modules/AGENTS.md, "A filter after the network"). Only for
// static models. Adam, checkpoint, validation, loudness and bolt eval are of Bolt.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "GpuGraph.h"
#include "json.hpp"

namespace pnam::modules
{
// Where a kernel finds what it needs, all in the arena. The input of the filter is the output of the network: Context() samples
// more than frames, and sample t of the output stands on sample t + Context() of the input
struct FilterPlaces
{
    uint32_t weights, weightsGradient;    // Weights() numbers each, the same for all the windows
    const gpugrad::GpuSpan<1>& input;
    const gpugrad::GpuSpan<1>& inputGradient;
    const gpugrad::GpuSpan<1>& output;
    const gpugrad::GpuSpan<1>& outputGradient;
    size_t frames, windows;
};

class FilterModule
{
public:
    virtual ~FilterModule() = default;

    virtual size_t Weights() const = 0;    // trained, for each of Lite and Full
    virtual size_t Context() const = 0;    // samples it looks back: the windows of the training become longer by these

    // The model of a width, as it is in the .nam, taken apart: puts in network the one before the filter, gives the weights of the filter. A
    // model that is only the network (a job of Bolt): the weights to start from
    virtual std::vector<float> Split(const nlohmann::json& model, nlohmann::json& network) const = 0;

    // The opposite
    virtual nlohmann::json Join(const nlohmann::json& network, std::span<const float> weights) const = 0;

    // Records the commands that write output. They must not keep anything of the context
    virtual void RecordForward(gpugrad::GpuTrainingContext& context, const FilterPlaces& at) const = 0;

    // Records those that write, from outputGradient, all of inputGradient and of weightsGradient (summed over the windows)
    virtual void RecordBackward(gpugrad::GpuTrainingContext& context, const FilterPlaces& at) const = 0;

    // The same on the processor, for one window, by several threads together. output and outputGradient have frames samples, input and
    // inputGradient have Context() more. Backward() writes, it does not add
    virtual void Forward(std::span<const float> weights, const float* input, float* output, size_t frames) const = 0;
    virtual void Backward(std::span<const float> weights, const float* input, const float* outputGradient, float* inputGradient,
        std::span<float> weightsGradient, size_t frames) const = 0;
};
}
