// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// The gradient of the RMS level loss, computed by the GPU and by the processor, against the derivative of the loss, written here in
// double precision and measured by moving the output a little. Exit code 1 if they differ.
#include <cstdio>
#include <memory>
#include <random>
#include <vector>

#include "rms_level.h"

constexpr size_t Windows = 6, Frames = 2048;
constexpr double Weight = 0.25, Minimum = -58;

static double Level(const float* x, double scale, size_t moved, double by)
{
    double power = 0;
    for (size_t t = 0; t < Frames; t++)
    {
        const double v = x[t] * scale + (t == moved ? by : 0);
        power += v * v;
    }
    return 10 * std::log10(power / Frames + 1e-14);
}

// The term of one window, before the mean over the windows that count
static double Loss(const float* output, double target, size_t moved, double by)
{
    const double e = std::abs(Level(output, 1, moved, by) - target) / 3;
    return e < 1 ? e * e / 2 : e - 0.5;
}

int main()
{
    std::mt19937 rand(1);
    std::normal_distribution<float> noise;
    std::vector<float> output(Windows * Frames), target(output.size()), before(output.size()), after(output.size());
    // output and target of each window: 1 dB apart, 10 dB above, 10 dB below, target under the threshold, silent output, the same
    const float levels[Windows][2] = { { 0.1f, 0.112f }, { 0.3f, 0.095f }, { 0.01f, 0.032f }, { 0.1f, 0.0005f }, { 0, 0.1f }, { 0.1f, 0.1f } };
    for (size_t w = 0; w < Windows; w++)
        for (size_t t = 0; t < Frames; t++)
        {
            const float v = noise(rand);
            output[w * Frames + t] = levels[w][0] * v;
            target[w * Frames + t] = levels[w][1] * v;
            before[w * Frames + t] = 1e-4f * noise(rand);    // the terms before this one: they must stay
        }

    gpugrad::GpuDevice device;
    const auto context = std::make_unique<gpugrad::GpuTrainingContext>(device, Windows, 4096, 4 * output.size() + 4096);
    gpugrad::GpuSpan<1> out, gradient;
    context->GetBufferArena().GetBuffer(out, Frames);
    context->GetBufferArena().GetBuffer(gradient, Frames);
    const pnam::modules::rms_level::RmsLevel module(Weight, Minimum);
    std::vector<float> table(Windows * module.WordsPerWindow());
    const uint32_t at = context->GetBufferArena().Allocate(table.size());

    int failed = 0;
    for (const bool mute : { false, true })
    {
        std::vector<const float*> targets;
        for (size_t w = 0; w < Windows; w++)
            targets.push_back(&target[w * Frames]);
        module.Prepare({ targets, Frames, mute }, table);
        context->Upload(out, output.data());
        context->Upload(gradient, before.data());
        context->Begin();
        context->RecordUpload(at, table.data(), table.size());
        module.Record(*context, { at, out, gradient, Frames, Windows, 0, 0 });    // it does not read the target
        context->Submit();
        context->Download(gradient, after.data());

        for (size_t i = 0; i < 2 * Windows; i++)
        {
            const bool cpu = i >= Windows;
            const size_t w = i % Windows;
            if (cpu)
            {
                std::copy_n(&before[w * Frames], Frames, &after[w * Frames]);
                module.AddGradient({ std::span(table).subspan(w * module.WordsPerWindow(), module.WordsPerWindow()), &output[w * Frames], nullptr, &after[w * Frames], Frames });    // it does not read the target
            }
            const bool counts = !mute && w != 3;
            const double level = Level(&target[w * Frames], 1, 0, 0);
            double worst = 0, largest = 0;
            for (size_t t = 0; t < Frames; t += 97)
            {
                const double by = 1e-3 * levels[w][0], found = (double)after[w * Frames + t] - before[w * Frames + t];
                const double wanted = counts && by > 0 ? Weight / (Windows - 1)
                    * (Loss(&output[w * Frames], level, t, by) - Loss(&output[w * Frames], level, t, -by)) / (2 * by) : 0;
                worst = std::max(worst, std::abs(found - wanted));
                largest = std::max(largest, std::abs(wanted));
            }
            // float32: the level is right to about 1e-5 dB, and the gradient is added to numbers around 1e-4. steep: how large the
            // gradient of this window is above 3 dB
            const double steep = levels[w][0] > 0 ? Weight / (Windows - 1) * 20 / (3 * std::numbers::ln10 * Frames * levels[w][0]) : 0;
            const bool good = worst <= 1e-4 * largest + 1e-5 * steep + 1e-10 && (largest > 1e-4 * steep) == (counts && w != 4 && w != 5);
            failed += !good;
            std::printf("%s  %s, %swindow %zu: gradient up to %.3g, difference %.2g\n", good ? "ok  " : "FAIL", cpu ? "processor" : "GPU", mute ? "mute, " : "", w, largest, worst);
        }
    }
    return failed != 0;
}
