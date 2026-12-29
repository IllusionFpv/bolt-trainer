// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// The RMS level loss of ParaNAM Trainer (dual_file_esr_level; paranam/fast_cpu_loss.py, nam/models/losses.py) by DLC86: the level of each window
// must be that of the target. For each window, with e = the difference of the two levels in dB: Huber(e / 3), so quadratic up to
// 3 dB and linear above; averaged over the windows whose target is not below the threshold, and multiplied by the weight.
#pragma once

#include <algorithm>
#include <cmath>
#include <numbers>

#include "module.h"

namespace pnam::modules::rms_level
{
class RmsLevel : public LossModule
{
public:
    // minimum: dBFS; windows with a quieter target do not count
    RmsLevel(double weight, double minimum) : weight(weight), minimum(minimum) {}

    // The level of the target in dB, and the factor of the gradient (0: this window does not count)
    size_t WordsPerWindow() const override { return 2; }

    void Prepare(const LossBatch& batch, std::span<float> table) const override
    {
        std::fill(table.begin(), table.end(), 0.0f);
        if (batch.mute)
            return;
        const double least = std::pow(10.0, minimum / 10);
        size_t counted = 0;
        for (size_t w = 0; w < batch.targets.size(); w++)
        {
            const double power = Power(batch.targets[w], batch.frames);
            if (power < least)
                continue;
            counted++;
            table[2 * w] = (float)(10 * std::log10(power + Tiny));
            table[2 * w + 1] = 1;
        }
        const float factor = (float)(weight * 20 / (3 * std::numbers::ln10 * (double)batch.frames * (double)std::max<size_t>(1, counted)));
        for (size_t w = 0; w < batch.targets.size(); w++)
            table[2 * w + 1] *= factor;
    }

    void Record(gpugrad::GpuTrainingContext& context, uint32_t table, const gpugrad::GpuSpan<1>& output,
        const gpugrad::GpuSpan<1>& outputGradient, size_t frames, size_t windows) const override
    {
        const struct
        {
            uint32_t output, outputStride, gradient, gradientStride, table, frames;
        } push = { output.GetOffset(), output.GetWindowStride(), outputGradient.GetOffset(), outputGradient.GetWindowStride(), table, (uint32_t)frames };
        context.Dispatch("rms_level", {}, push, 1, (uint32_t)windows);
    }

    void AddGradient(std::span<const float> table, const float* output, float* gradient, size_t frames) const override
    {
        const double power = Power(output, frames) + Tiny;
        const float scale = (float)(table[1] * std::clamp((10 * std::log10(power) - table[0]) / 3, -1.0, 1.0) / power);
        for (size_t t = 0; t < frames; t++)
            gradient[t] += scale * output[t];
    }

private:
    static constexpr double Tiny = 1e-14;    // -140 dBFS, as in the shader

    static double Power(const float* x, size_t count)
    {
        double sums[8] = {};    // eight at a time, for the compiler to use the vector registers
        size_t i = 0;
        for (; i + 8 <= count; i += 8)
            for (size_t k = 0; k < 8; k++)
                sums[k] += (double)x[i + k] * x[i + k];
        for (; i < count; i++)
            sums[0] += (double)x[i] * x[i];
        double total = 0;
        for (const double sum : sums)
            total += sum;
        return total / (double)count;
    }

    double weight, minimum;
};

// The defaults are ParaNAM Trainer's
inline const Module Declared = {
    "RMS level loss", "the level of each window must be that of the target", false,
    { { "weight", 0, 1, 0.01, "", "of this term in the loss" },
      { "minimum", -120, -1, -58, "dBFS", "windows with a quieter target do not count" } },
    [](std::span<const double> v) -> std::unique_ptr<LossModule> { return std::make_unique<RmsLevel>(v[0], v[1]); }
};
}
