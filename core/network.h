// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// What a network can do wherever it runs (gpu_a2.h, cpu_a2.h), besides the training step. The windows are always a whole batch.
#pragma once

#include <cstddef>
#include <span>

#include "Activation.h"

namespace pnam
{
constexpr size_t ReceptiveField = 6346;

// Of the layers of the A2: LeakyReLU, or cpugrad's FastTanh ("Fasttanh" in the .nam)
inline cpugrad::ActivationType Activation(bool fastTanh)
{
    return fastTanh ? cpugrad::ActivationType::FastTanh : cpugrad::ActivationType::LeakyReLU;
}

class Network
{
public:
    virtual ~Network() = default;

    // inputs: batch * (frames + ReceptiveField, plus the context of a filter after the network); outputs: batch * frames
    virtual void Forward(std::span<const float> weights, const float* inputs, float* outputs) = 0;

    // The same with windows of the training data, each given by the position of its first input sample
    virtual void Predict(std::span<const float> weights, const size_t* starts, float* outputs) = 0;
};

// Where the time of a training step goes, in summed microseconds
struct StepTimes
{
    double write = 0;     // weights, zeroed gradients, positions (CPU)
    double record = 0;    // command recording (CPU), when the capture changes
    double submit = 0;    // submitting and waiting for the GPU; on the processor, the whole step
    double gpu = 0;       // of which spent running on the GPU (timestamps)
    double read = 0;      // gradients read back (CPU)
};

// The constants of a step, the same for all its windows. On the GPU they are written in the recording
struct StepKey
{
    double scale = 0, weight = 0, emph = 0, pre = 0;    // of the MSE, the MRSTFT and the pre-emphasized error; the pre-emphasis
    uint32_t shift = 0;                                 // from the input of a window to its target, in the data
    bool operator==(const StepKey&) const = default;
};
}
