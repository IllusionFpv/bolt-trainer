// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// What a module that adds a term to the loss has to do. It depends on gpugrad only, not on the rest of Bolt (modules/README.md).
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "GpuGraph.h"

namespace pnam::modules
{
// The windows of a step, all from the same capture
struct LossBatch
{
    std::span<const float* const> targets;    // the first sample of the target of each window
    size_t frames = 0;                        // samples of each one
    bool mute = false;                        // a synthetic silent capture
    double scale = 1;                         // of this capture in Bolt's MSE: for its level, its noise, the weight of a silent one
    double muteWeight = 1;                    // that weight alone, as the job gives it
    double medianPower = 0;                   // median of the mean squares of the real captures of the training (0: all silent)
};

// Where a kernel finds what it needs. Offsets count floats from the start of the arena, except the target
struct LossPlaces
{
    uint32_t table;                              // the numbers of Prepare()
    const gpugrad::GpuSpan<1>& output;           // of the network
    const gpugrad::GpuSpan<1>& outputGradient;   // where the gradient goes
    size_t frames, windows;
    // The target is not in the arena but in data[] of common.glsl: sample t of window w is
    // data[arenaWords[targetOffsets + w] + targetShift + t]
    uint32_t targetOffsets, targetShift;
};

// One window, on the processor
struct LossWindow
{
    std::span<const float> table;        // the WordsPerWindow() numbers of this window
    const float* output;                 // of the network
    const float* target;
    float* gradient;                     // where the gradient goes
    size_t frames;                       // samples of each of the three
};

class LossModule
{
public:
    virtual ~LossModule() = default;

    // The numbers the GPU needs for each window. They change at every step without recording the commands again, so whatever
    // depends on the windows goes here and not in the constants of Record()
    virtual size_t WordsPerWindow() const = 0;

    // On the CPU, before every step. table: WordsPerWindow() numbers for each window. The windows are the whole batch, also when
    // two GPUs then take half of it each
    virtual void Prepare(const LossBatch& batch, std::span<float> table) const = 0;

    // Records the commands that ADD the gradient of the term to outputGradient. Called once per capture; it must not keep anything
    // of the context
    virtual void Record(gpugrad::GpuTrainingContext& context, const LossPlaces& at) const = 0;

    // The same on the processor, for one window: adds the gradient of the term to at.gradient. Called by several threads together
    virtual void AddGradient(const LossWindow& at) const = 0;
};
}
