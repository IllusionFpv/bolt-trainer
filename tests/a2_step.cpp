// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// a2_step CHANNELS BATCH FRAMES DIR: reads DIR/{weights,inputs,doutput}.f32 (float32 little endian), writes
// DIR/{outputs,gradient}.f32. Used by compare_engine.py.
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpu_a2.h"

static std::vector<float> Read(const std::filesystem::path& path, size_t count)
{
    std::ifstream file(path, std::ios::binary);
    std::vector<float> values(count);
    if (!file.read((char*)values.data(), (std::streamsize)(count * sizeof(float))))
        throw std::runtime_error("cannot read: " + path.string());
    return values;
}

static void Write(const std::filesystem::path& path, const std::vector<float>& values)
{
    std::ofstream(path, std::ios::binary).write((const char*)values.data(), (std::streamsize)(values.size() * sizeof(float)));
}

template <int Channels>
static void Run(gpugrad::GpuDevice& device, size_t batch, size_t frames, const std::filesystem::path& dir)
{
    pnam::GpuA2<Channels> a2(device, batch, frames, 0.01f, std::getenv("PNAM_16BIT") != nullptr);

    const auto weights = Read(dir / "weights.f32", a2.NumWeights());
    const auto inputs = Read(dir / "inputs.f32", batch * (frames + pnam::ReceptiveField));
    const auto dOutput = Read(dir / "doutput.f32", batch * frames);
    std::vector<float> outputs(batch * frames), gradient(a2.NumWeights());

    // Twice: the second one checks that the step repeats (weights reloaded, gradients zeroed)
    for (int i = 0; i < 2; i++)
    {
        a2.Forward(weights, inputs.data(), outputs.data());
        a2.Backward(dOutput.data(), gradient);
    }

    Write(dir / "outputs.f32", outputs);
    Write(dir / "gradient.f32", gradient);

    // The same with the whole step (a single submission), only MSE towards a random target in DIR/target.f32 (as large as
    // the input batch: each window is frames + ReceptiveField long and the target is its last frames samples)
    const auto target = Read(dir / "target.f32", inputs.size());
    std::vector<size_t> starts;
    for (size_t i = 0; i < batch; i++)
        starts.push_back(i * (frames + pnam::ReceptiveField));
    std::vector<float> data(inputs);
    data.insert(data.end(), target.begin(), target.end());
    a2.SetData(data.data(), data.size());
    const uint32_t shift = (uint32_t)(inputs.size() + pnam::ReceptiveField);
    for (int i = 0; i < 3; i++)  // the second and third reuse the recorded command
        a2.Step(weights, starts.data(), shift, 1.0, 0.0, gradient);
    Write(dir / "step_gradient.f32", gradient);

    // MRSTFT alone: DIR/pred.f32 (batch * frames) against the same targets
    const auto pred = Read(dir / "pred.f32", batch * frames);
    std::vector<float> spectral(batch * frames);
    a2.SpectralGradient(pred.data(), starts.data(), shift, spectral.data());
    Write(dir / "spectral.f32", spectral);
    std::printf("%s: %zu weights\n", device.GetName().c_str(), a2.NumWeights());
}

int main(int argc, char** argv)
{
    if (argc != 5)
    {
        std::fprintf(stderr, "usage: a2_step CHANNELS BATCH FRAMES DIR\n");
        return 2;
    }

    try
    {
        gpugrad::GpuDevice device;
        const int channels = std::atoi(argv[1]);
        const size_t batch = std::stoul(argv[2]), frames = std::stoul(argv[3]);

        if (channels == 3)
            Run<3>(device, batch, frames, argv[4]);
        else if (channels == 8)
            Run<8>(device, batch, frames, argv[4]);
        else
            throw std::runtime_error("channels: 3 or 8");
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
