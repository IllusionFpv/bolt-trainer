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

    // Records the commands that ADD the gradient of the term to outputGradient, for `windows` windows. table: where the numbers
    // of Prepare() are in the arena. Called once per capture; it must not keep anything of the context
    virtual void Record(gpugrad::GpuTrainingContext& context, uint32_t table, const gpugrad::GpuSpan<1>& output,
        const gpugrad::GpuSpan<1>& outputGradient, size_t frames, size_t windows) const = 0;

    // The same on the processor, for one window: adds the gradient of the term to `gradient`. table: the WordsPerWindow() numbers of
    // this window. Called by several threads together
    virtual void AddGradient(std::span<const float> table, const float* output, float* gradient, size_t frames) const = 0;
};
}
