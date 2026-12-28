// SPDX-FileCopyrightText: 2026 IllusionFpv
// dual_step [STEPS]: a whole step with the batch on one device against the batch split in two (same GPU opened
// twice, or two GPUs with PNAM_SECOND=1): difference of the summed gradients and it/s.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "gpu_a2.h"

template <int Channels>
static void Run(gpugrad::GpuDevice& first, gpugrad::GpuDevice& second, size_t steps, bool half)
{
    constexpr size_t Batch = 16, Frames = 8192, Windows = 983;
    constexpr size_t Samples = Windows * Frames + pnam::ReceptiveField;

    pnam::GpuA2<Channels> whole(first, Batch, Frames, 0.01f, half);
    pnam::GpuA2<Channels> a(first, Batch / 2, Frames, 0.01f, half), b(second, Batch / 2, Frames, 0.01f, half);
    a.SetSplit(Batch);
    b.SetSplit(Batch);

    std::mt19937 rand(123);
    std::normal_distribution<float> noise(0, 0.1f);
    std::vector<float> input(Samples), target(Samples), weights(whole.NumWeights());
    for (size_t i = 0; i < Samples; i++) { input[i] = noise(rand); target[i] = noise(rand); }
    for (float& w : weights) w = noise(rand);

    std::vector<float> data(input);
    data.insert(data.end(), target.begin(), target.end());
    data.resize(data.size() + Frames + pnam::ReceptiveField);
    whole.SetData(data.data(), data.size());
    a.SetData(data.data(), data.size());
    b.SetData(data.data(), data.size());

    std::uniform_int_distribution<size_t> pick(0, Windows - 1);
    std::vector<float> g(weights.size()), ga(weights.size()), gb(weights.size());
    const uint32_t shift = (uint32_t)(Samples + pnam::ReceptiveField);

    auto split = [&](const size_t* starts, double scale)
    {
        a.StepStart(weights, starts, shift, scale, 0.0005, 0, 0, 0);
        b.StepStart(weights, starts + Batch / 2, shift, scale, 0.0005, 0, 0, 0);
        float na[6], nb[6], n[6];
        a.StepNorms(na);
        b.StepNorms(nb);
        for (int i = 0; i < 6; i++) n[i] = std::sqrt(na[i] * na[i] + nb[i] * nb[i]);
        a.StepMiddle(n);
        b.StepMiddle(n);
        a.StepEnd(ga);
        b.StepEnd(gb);
    };

    double worst = 0;
    for (int step = 0; step < 6; step++)
    {
        size_t starts[Batch];
        for (size_t& s : starts) s = pick(rand) * Frames;
        weights[step] += 1e-3f;
        const double scale = step % 3 == 2 ? 1.3 : 1.0;    // also when recording again
        whole.Step(weights, starts, shift, scale, 0.0005, g);
        split(starts, scale);
        double diff = 0, ref = 0;
        for (size_t i = 0; i < g.size(); i++)
        {
            const double d = (double)ga[i] + gb[i] - g[i];
            diff += d * d;
            ref += (double)g[i] * g[i];
        }
        worst = std::max(worst, std::sqrt(diff / ref));
    }
    std::printf("%d channels%s: split gradient against whole, worst relative error %.2e\n", Channels, half ? " 16 bit" : "", worst);

    for (int two = 0; two < 2; two++)
    {
        std::chrono::steady_clock::time_point begin;
        for (size_t step = 0; step < steps + 10; step++)
        {
            if (step == 10) begin = std::chrono::steady_clock::now();
            size_t starts[Batch];
            for (size_t& s : starts) s = pick(rand) * Frames;
            weights[step % weights.size()] += 1e-4f;
            if (two) split(starts, 1.0);
            else whole.Step(weights, starts, shift, 1.0, 0.0005, g);
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        std::printf("%d channels, %s: %.1f it/s\n", Channels, two ? "split in two" : "whole", steps / seconds);
    }
}

int main(int argc, char** argv)
{
    try
    {
        const size_t steps = argc > 1 ? std::stoul(argv[1]) : 300;
        const int other = std::getenv("PNAM_SECOND") ? 1 : 0;
        gpugrad::GpuDevice first(false, false, 0), second(false, false, other);
        for (int half = 0; half < 2; half++)
        {
            Run<8>(first, second, steps, half);
            Run<3>(first, second, steps, half);
        }
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
