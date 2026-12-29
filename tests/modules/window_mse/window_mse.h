// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// An example and a test, not a function of Bolt: the MSE as a module in place of the waveform loss (modules/AGENTS.md). With scale 1 the training
// must be that of Bolt's own MSE, to the last bit. The factor of each window is in the table, so a loss that weighs the windows
// one by one only has to change Prepare().
#pragma once

#include <algorithm>

#include "module.h"

namespace pnam::modules::window_mse
{
class WindowMse : public LossModule
{
public:
    explicit WindowMse(double scale) : scale(scale) {}

    size_t WordsPerWindow() const override { return 1; }

    void Prepare(const LossBatch& batch, std::span<float> table) const override
    {
        // The derivative of the mean over the samples of the windows
        std::fill(table.begin(), table.end(), (float)(2.0 * scale * batch.scale / ((double)batch.frames * (double)batch.targets.size())));
    }

    void Record(gpugrad::GpuTrainingContext& context, const LossPlaces& at) const override
    {
        const struct
        {
            uint32_t output, outputStride, gradient, gradientStride, table, frames, targetOffsets, targetShift;
        } push = { at.output.GetOffset(), at.output.GetWindowStride(), at.outputGradient.GetOffset(), at.outputGradient.GetWindowStride(),
            at.table, (uint32_t)at.frames, at.targetOffsets, at.targetShift };
        context.Dispatch("window_mse", {}, push, gpugrad::NumGroups(at.frames), (uint32_t)at.windows);
    }

    void AddGradient(const LossWindow& at) const override
    {
        for (size_t t = 0; t < at.frames; t++)
            at.gradient[t] += (at.output[t] - at.target[t]) * at.table[0];
    }

private:
    double scale;
};

inline const Module Declared = {
    "MSE as a module", "a test: the same as Bolt's MSE", true,
    { { "scale", 0, 100, 1, "", "of the loss" } },
    [](std::span<const double> v) -> std::unique_ptr<LossModule> { return std::make_unique<WindowMse>(v[0]); },
    true
};
}
