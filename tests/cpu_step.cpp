// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// The training step on the processor (core/cpu_a2.h) against the one on the GPU (core/gpu_a2.h): output and gradient of Lite and Full,
// for each kind of loss. Then the same step with another number of threads: to the last bit. Exit code 1 if they differ.
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <vector>

#include "cpu_a2.h"
#include "gpu_a2.h"
#include "modules.h"

using Values = std::vector<float>;

static double Difference(const Values& a, const Values& b)
{
    double difference = 0, whole = 0;
    for (size_t i = 0; i < a.size(); i++)
    {
        difference += ((double)a[i] - b[i]) * ((double)a[i] - b[i]);
        whole += (double)b[i] * b[i];
    }
    return std::sqrt(difference / whole);
}

// The level without the mean: an output that hardly moves would compare the biases alone
static double Level(const Values& x)
{
    double sum = 0, squares = 0;
    for (const float v : x)
        sum += v, squares += (double)v * v;
    const double mean = sum / (double)x.size();
    return std::sqrt(squares / (double)x.size() - mean * mean);
}

int main()
{
    constexpr size_t Batch = 4, Frames = 4096, Samples = 12 * Frames + pnam::ReceptiveField;
    std::mt19937 rand(5);
    std::normal_distribution<float> noise;
    Values data(2 * Samples + Frames + pnam::ReceptiveField);
    float low = 0;
    for (size_t i = 0; i < Samples; i++)
    {
        data[i] = low = 0.95f * low + 0.05f * noise(rand);
        data[Samples + i] = 0.4f * std::tanh(4 * low) + 1e-3f * noise(rand);
    }
    const size_t starts[Batch] = { 0, 3 * Frames, 7 * Frames, 11 * Frames };
    const uint32_t shift = (uint32_t)(Samples + pnam::ReceptiveField);
    const float headScale[2] = { 0.3f, 0.2f };

    gpugrad::GpuDevice device;
    int failed = 0;
    auto report = [&](const char* what, const char* network, double difference, double most)
        {
            const bool good = difference <= most;    // false for a NaN
            failed += !good;
            std::printf("%s  %-28s %s: difference %.2g\n", good ? "ok  " : "FAIL", what, network, difference);
        };

    Values weights[2];
    const struct { const char* name; pnam::StepKey key; bool convergence, module; double most; } cases[] = {
        { "MSE", { 1.3, 0, 0, 0, shift }, true, false, 1e-4 },
        { "MSE and pre-emphasis", { 1.3, 0, 0.7, 0.95, shift }, true, false, 1e-4 },
        { "MRSTFT", { 0, 0.5, 0, 0, shift }, true, false, 2e-2 },
        { "MRSTFT, log magnitude alone", { 0, 0.5, 0, 0, shift }, false, false, 2e-2 },
        { "MSE and RMS level", { 1, 0, 0, 0, shift }, true, true, 1e-4 },
        { "all", { 1.3, 0.0005, 0.7, 0.95, shift }, true, true, 1e-3 } };
    for (const auto& c : cases)
    {
        const auto module = pnam::modules::rms_level::Declared.makeLoss(std::vector<double>{ 0.1, -58 });
        std::vector<Values> tables;
        pnam::CpuNetworks cpu({ true, true }, Batch, Frames, headScale, c.convergence, data.data());
        pnam::CpuNetworks alone({ true, true }, Batch, Frames, headScale, c.convergence, data.data(), 1);
        pnam::GpuA2<3> lite(device, Batch, Frames, headScale[0]);
        pnam::GpuA2<8> full(device, Batch, Frames, headScale[1]);
        if (c.module)
        {
            std::vector<const float*> targets;
            for (const size_t start : starts)
                targets.push_back(&data[start + shift]);
            tables.emplace_back(Batch * module->WordsPerWindow());
            module->Prepare({ targets, Frames, false }, tables[0]);
            cpu.AddLoss(*module);
            alone.AddLoss(*module);
        }
        Values gradients[2], other[2], expected[2];
        auto gpu = [&](size_t side, auto& network)
            {
                if (weights[side].empty())
                    for (size_t i = 0; i < network.NumWeights(); i++)
                        weights[side].push_back((i < (side ? 8u : 3u) ? 1.0f : side ? 0.1f : 0.12f) * noise(rand));    // the first ones: the input
                network.SetSpectralConvergence(c.convergence);
                if (c.module)
                    network.AddLoss(*module);
                network.SetData(data.data(), data.size());
                network.SetLossTables(tables);
                expected[side].resize(weights[side].size());
                gradients[side] = other[side] = expected[side];
                network.Step(weights[side], starts, shift, c.key.scale, c.key.weight, expected[side], 0, c.key.emph, c.key.pre);
                if (&c == cases)
                {
                    Values a(Batch * Frames), b(a.size());
                    network.Predict(weights[side], starts, a.data());
                    cpu.Get(side).Predict(weights[side], starts, b.data());
                    // An output much louder than the target would hide the errors of the losses
                    const double level = Level(a);
                    failed += !(level > 0.01 && level < 1);
                    std::printf("%s  %s: the output is at %.3g, the target at %.3g\n", level > 0.01 && level < 1 ? "ok  " : "FAIL", side ? "Full" : "Lite",
                        level, Level({ data.begin() + Samples, data.begin() + 2 * Samples }));
                    report("output", side ? "Full" : "Lite", Difference(b, a), 1e-5);
                }
            };
        gpu(0, lite);
        gpu(1, full);
        const Values* const both[2] = { &weights[0], &weights[1] };
        for (int again = 0; again < 2; again++)    // the second one: nothing is left of the first
            cpu.Step(both, starts, c.key, tables, gradients);
        alone.Step(both, starts, c.key, tables, other);
        for (size_t side = 0; side < 2; side++)
        {
            report(c.name, side ? "Full" : "Lite", Difference(gradients[side], expected[side]), c.most);
            if (gradients[side] != other[side])
                failed++, std::printf("FAIL  %s: another result with one thread\n", c.name);
        }
    }
    return failed != 0;
}
