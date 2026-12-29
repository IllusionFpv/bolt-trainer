// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// An example and a test, not a function of Bolt: the smallest filter after the network (modules/AGENTS.md). It adds the output of delay samples
// before, times a weight that is trained: y[t] = x[t] + weight * x[t - delay].
#pragma once

#include <stdexcept>

#include "module.h"

namespace pnam::modules::echo
{
class Echo : public FilterModule
{
public:
    // From the model if it has the filter, otherwise from the option
    Echo(double option, const nlohmann::json& model) :
        delay(model.value("architecture", "") == Kind ? model.at("config").at("delay").get<size_t>() : (size_t)(option + 0.5)) {}

    size_t Weights() const override { return 1; }
    size_t Context() const override { return delay; }

    std::vector<float> Split(const nlohmann::json& model, nlohmann::json& network) const override
    {
        if (model.value("architecture", "") != Kind)
        {
            network = model;
            return { 0.0f };
        }
        if (model.at("config").at("delay") != delay)
            throw std::runtime_error("Lite and Full have another delay");
        network = model.at("config").at("network");
        return model.at("weights").get<std::vector<float>>();
    }

    nlohmann::json Join(const nlohmann::json& network, std::span<const float> weights) const override
    {
        return { { "version", network.at("version") }, { "architecture", Kind }, { "config", { { "network", network }, { "delay", delay } } },
            { "weights", { weights[0] } }, { "sample_rate", network.at("sample_rate") }, { "metadata", network.value("metadata", nlohmann::json::object()) } };
    }

    void RecordForward(gpugrad::GpuTrainingContext& context, const FilterPlaces& at) const override
    {
        context.Dispatch("echo", { Forwards }, Places(at, at.input, at.output), gpugrad::NumGroups(at.frames), (uint32_t)at.windows);
    }

    void RecordBackward(gpugrad::GpuTrainingContext& context, const FilterPlaces& at) const override
    {
        context.Dispatch("echo", { InputGradient }, Places(at, at.inputGradient, at.outputGradient), gpugrad::NumGroups(at.frames + delay), (uint32_t)at.windows);
        context.Dispatch("echo", { WeightGradient }, Places(at, at.input, at.outputGradient), 1, 1);
    }

    void Forward(std::span<const float> weights, const float* input, float* output, size_t frames) const override
    {
        for (size_t t = 0; t < frames; t++)
            output[t] = input[t + delay] + weights[0] * input[t];
    }

    void Backward(std::span<const float> weights, const float* input, const float* outputGradient, float* inputGradient,
        std::span<float> weightsGradient, size_t frames) const override
    {
        double sum = 0;
        for (size_t t = 0; t < frames + delay; t++)
            inputGradient[t] = (t >= delay ? outputGradient[t - delay] : 0.0f) + (t < frames ? weights[0] * outputGradient[t] : 0.0f);
        for (size_t t = 0; t < frames; t++)
            sum += (double)outputGradient[t] * input[t];
        weightsGradient[0] = (float)sum;
    }

    static constexpr const char* Kind = "EchoExample";    // its "architecture" in the .nam

private:
    enum : uint32_t { Forwards, InputGradient, WeightGradient };    // OP of the kernel

    struct Push { uint32_t x, xStride, y, yStride, weight, gradient, frames, delay, windows; };

    // x: the side of the network, y: that of the loss
    Push Places(const FilterPlaces& at, const gpugrad::GpuSpan<1>& x, const gpugrad::GpuSpan<1>& y) const
    {
        return { x.GetOffset(), x.GetWindowStride(), y.GetOffset(), y.GetWindowStride(), at.weights, at.weightsGradient, (uint32_t)at.frames,
            (uint32_t)delay, (uint32_t)at.windows };
    }

    size_t delay;
};

inline const Module Declared = {
    "echo", "a test: the output of some samples before, times a trained weight", true,
    { { "delay", 0, 8191, 100, "samples", "how far back" } },
    nullptr, false, nullptr, Echo::Kind,
    [](std::span<const double> v, const nlohmann::json& model) -> std::unique_ptr<FilterModule> { return std::make_unique<Echo>(v[0], model); }
};
}
