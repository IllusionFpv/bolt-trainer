// SPDX-License-Identifier: GPL-3.0-only
// a2_bench [PASSI]: it/s del passo intero (pesi nuovi a ogni passo, batch 16, NY 8192, MSE + 0,0005 MRSTFT), con la
// scala della loss fissa (comando GPU riusato) e diversa a ogni passo (comando registrato di nuovo, come tra catture).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "gpu_a2.h"

template <int Channels>
static void Run(gpugrad::GpuDevice& device, size_t steps)
{
    constexpr size_t Batch = 16, Frames = 8192, Windows = 983;
    constexpr size_t Samples = Windows * Frames + pnam::ReceptiveField;

    pnam::GpuA2<Channels> a2(device, Batch, Frames, 0.01f, std::getenv("PNAM_16BIT") != nullptr);

    std::mt19937 rand(123);
    std::normal_distribution<float> noise(0, 0.1f);
    std::vector<float> input(Samples), target(Samples), weights(a2.NumWeights()), gradient(a2.NumWeights());
    for (size_t i = 0; i < Samples; i++) { input[i] = noise(rand); target[i] = noise(rand); }
    for (float& w : weights) w = noise(rand);

    std::vector<size_t> starts;
    for (size_t i = 0; i < Windows; i++) starts.push_back(i * Frames);
    std::vector<float> data(input);
    data.insert(data.end(), target.begin(), target.end());
    data.resize(data.size() + Frames + pnam::ReceptiveField);
    a2.SetData(data.data(), data.size());

    std::uniform_int_distribution<size_t> pick(0, Windows - 1);
    for (int varying = 0; varying < 2; varying++)
    {
        std::chrono::steady_clock::time_point begin;
        for (size_t step = 0; step < steps + 10; step++)
        {
            if (step == 10) begin = std::chrono::steady_clock::now();
            size_t batch[Batch];
            for (size_t& b : batch) b = starts[pick(rand)];
            weights[step % weights.size()] += 1e-4f;
            a2.Step(weights, batch, (uint32_t)(Samples + pnam::ReceptiveField), varying ? 1.0 + 1e-6 * (step % 7) : 1.0, 0.0005, gradient);
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        std::printf("%d canali, scala %s: %.1f it/s\n", Channels, varying ? "variabile" : "fissa", steps / seconds);
    }
}

int main(int argc, char** argv)
{
    try
    {
        const size_t steps = argc > 1 ? std::stoul(argv[1]) : 500;
        gpugrad::GpuDevice device;
        Run<8>(device, steps);
        Run<3>(device, steps);
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "errore: %s\n", e.what());
        return 1;
    }
}
