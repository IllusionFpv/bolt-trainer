// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// The training step on the processor (core/cpu_a2.h) against the one on the GPU (core/gpu_a2.h): output and gradient of Lite and Full,
// for each kind of loss. cpu_step [SEED]. Then the same step with another number of threads: to the last bit. Exit code 1 if they differ.
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <numbers>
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

// The MRSTFT written out in double
static double Loss(const std::vector<double>& output, const float* target, bool convergence, double floor)
{
    double loss = 0;
    const size_t samples = output.size();
    for (const auto& [size, hop, window] : { std::array<size_t, 3>{ 2048, 240, 1200 }, { 1024, 120, 600 }, { 512, 50, 240 } })
    {
        AudioDsp::RealFFT<double> fft(size);
        AudioDsp::AlignedVector<double> time(size);
        AudioDsp::AlignedVector<std::complex<double>> bins(size / 2 + 1);
        double log = 0, difference = 0, whole = 0;
        const size_t frames = samples / hop + 1;
        const double least = floor > -300 ? std::pow((double)window / 4 * std::pow(10.0, floor / 20), 2) : 0;
        for (size_t f = 0; f < frames; f++)
        {
            std::vector<double> levels[2];
            for (const bool isTarget : { false, true })
            {
                for (size_t i = 0; i < window; i++)
                {
                    // reflected at both ends
                    long long at = std::abs((long long)(f * hop + (size - window) / 2 + i) - (long long)size / 2);
                    at = at < (long long)samples ? at : 2 * ((long long)samples - 1) - at;
                    // Rounded as in cpugrad: in the frequencies almost silent even this shows
                    const float hann = 0.5f * (1.0f - std::cos(2.0f * std::numbers::pi_v<float> * (float)i / (float)window));
                    time[(size - window) / 2 + i] = (isTarget ? (double)target[at] : output[at]) * hann;
                }
                fft.Forward({ time.data(), size }, { bins.data(), bins.size() });
                for (const auto& x : bins)
                    levels[isTarget].push_back(std::sqrt(std::max(std::norm(x), 1e-8)));
            }
            for (size_t k = 0; k < bins.size(); k++)
            {
                const double d = levels[0][k] - levels[1][k];
                log += std::abs(std::log((levels[0][k] * levels[0][k] + least) / (levels[1][k] * levels[1][k] + least))) / 2;
                difference += d * d;
                whole += levels[1][k] * levels[1][k];
            }
        }
        loss += log / (double)(frames * bins.size()) + (convergence ? std::sqrt(difference / whole) : 0);
    }
    return loss / 3;
}

int main(int argc, char** argv)
{
    constexpr size_t Batch = 4, Frames = 4096, Samples = 12 * Frames + pnam::ReceptiveField;
    std::mt19937 rand(argc > 1 ? std::atoi(argv[1]) : 5);
    std::normal_distribution<float> noise;
    Values data(2 * Samples + Frames + pnam::ReceptiveField);
    float low = 0;
    for (size_t i = 0; i < Samples; i++)
    {
        low = 0.95f * low + 0.05f * noise(rand);
        data[i] = low + 0.1f * noise(rand);
        data[Samples + i] = 0.4f * std::tanh(4 * low) + 1e-3f * noise(rand);
    }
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

    // The spectral loss of the processor against its derivative, moving the output a little in random directions. The GPU is not a
    // good enough reference for it: in the frequencies almost silent the log magnitude divides by nearly nothing, and the rounding of a
    // 32-bit FFT can move the gradient by tens of percent
    const struct { const char* name; bool convergence; double floor; } spectra[] = { { "MRSTFT, its derivative", true, -300 },
        { "log magnitude, its derivative", false, -300 }, { "with a floor, its derivative", true, -60 }, { "floor alone, its derivative", false, -30 } };
    for (const auto& [name, convergence, floor] : spectra)
    {
        const float* target = &data[Samples + pnam::ReceptiveField];
        Values output(Frames), gradient(Frames);
        for (size_t i = 0; i < Frames; i++)
            output[i] = 0.7f * target[i] + 0.02f * noise(rand);
        pnam::CpuMrStft stft(Frames, floor);
        double norms[pnam::CpuMrStft::Norms];
        stft.Forward(output.data(), target, norms);
        for (double& n : norms)
            n = std::sqrt(n);
        stft.Backward(convergence ? norms : nullptr, 1, 1, gradient.data());
        double worst = 0, length = 0;
        for (const float g : gradient)
            length += (double)g * g;
        for (int direction = 0; direction < 6; direction++)
        {
            constexpr double Step = 1e-9;    // so small that it does not cross the corners of the loss
            std::vector<double> up(output.begin(), output.end()), down(up);
            double expected = 0;
            for (size_t i = 0; i < Frames; i++)
            {
                const double v = noise(rand);
                up[i] += Step * v, down[i] -= Step * v;
                expected += v * gradient[i];
            }
            const double found = (Loss(up, target, convergence, floor) - Loss(down, target, convergence, floor)) / (2 * Step);
            worst = std::max(worst, std::abs(found - expected) / std::sqrt(length));
        }
        report(name, "processor", worst, 5e-3);    // usually 1e-6; more if a bin is almost silent
    }

    Values weights[2];
    const struct { const char* name; pnam::StepKey key; bool convergence, module; double most, floor = -300; bool fastTanh = false; } cases[] = {
        { "MSE", { 1.3, 0, 0, 0, shift }, true, false, 1e-4 },
        { "MSE and pre-emphasis", { 1.3, 0, 0.7, 0.95, shift }, true, false, 1e-4 },
        { "MRSTFT", { 0, 0.5, 0, 0, shift }, true, false, 2e-2 },
        { "MRSTFT, log magnitude alone", { 0, 0.5, 0, 0, shift }, false, false, 2e-2 },
        { "MRSTFT with a floor", { 0, 0.5, 0, 0, shift }, true, false, 1e-3, -60 },
        { "MSE and RMS level", { 1, 0, 0, 0, shift }, true, true, 1e-4 },
        { "all, Fasttanh", { 1.3, 0.0005, 0.7, 0.95, shift }, true, true, 1e-3, -300, true },
        { "all", { 1.3, 0.0005, 0.7, 0.95, shift }, true, true, 1e-3 } };
    for (const auto& c : cases)
    {
        // On the MRSTFT alone the GPU can be far off in some windows (see above): the best of several batches. A wrong formula would be
        // wrong in all of them
        const bool spectral = c.key.scale == 0;
        double best[2] = { INFINITY, INFINITY };
        for (size_t batch = 0; batch < (spectral ? 5u : 1u); batch++)
        {
            const size_t starts[Batch] = { batch * Frames, (3 + batch) * Frames, (7 + batch) * Frames, (batch ? 5 + batch : 11) * Frames };
            const auto module = pnam::modules::rms_level::Declared.makeLoss(std::vector<double>{ 0.1, -58 });
            std::vector<Values> tables;
            pnam::CpuNetworks cpu({ true, true }, Batch, Frames, headScale, c.convergence, data.data());
            pnam::CpuNetworks alone({ true, true }, Batch, Frames, headScale, c.convergence, data.data(), 1);
            cpu.SetSpectralFloor(c.floor);
            alone.SetSpectralFloor(c.floor);
            cpu.SetFastTanh(c.fastTanh);
            alone.SetFastTanh(c.fastTanh);
            pnam::GpuA2<3> lite(device, Batch, Frames, headScale[0], false, nullptr, c.fastTanh);
            pnam::GpuA2<8> full(device, Batch, Frames, headScale[1], false, nullptr, c.fastTanh);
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
                    network.SetSpectralFloor(c.floor);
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
                best[side] = std::min(best[side], Difference(gradients[side], expected[side]));
                if (gradients[side] != other[side])
                    failed++, std::printf("FAIL  %s: another result with one thread\n", c.name);
            }
        }
        for (size_t side = 0; side < 2; side++)
            report(c.name, side ? "Full" : "Lite", best[side], c.most);
    }
    return failed != 0;
}
