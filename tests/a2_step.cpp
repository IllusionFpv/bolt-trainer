// SPDX-License-Identifier: GPL-3.0-only
// a2_step CANALI BATCH FRAMES DIR: legge DIR/{weights,inputs,doutput}.f32 (float32 little endian), scrive
// DIR/{outputs,gradient}.f32. Serve a compare_engine.py.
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
        throw std::runtime_error("non letto: " + path.string());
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

    // Due volte: la seconda controlla che il passo si ripeta (pesi ricaricati, gradienti azzerati)
    for (int i = 0; i < 2; i++)
    {
        a2.Forward(weights, inputs.data(), outputs.data());
        a2.Backward(dOutput.data(), gradient);
    }

    Write(dir / "outputs.f32", outputs);
    Write(dir / "gradient.f32", gradient);

    // Lo stesso col passo intero (un solo invio), solo MSE verso un bersaglio casuale di DIR/target.f32 (quanto il batch
    // di ingressi: ogni finestra è lunga frames + ReceptiveField e il bersaglio sono i suoi ultimi frames campioni)
    const auto target = Read(dir / "target.f32", inputs.size());
    std::vector<size_t> starts;
    for (size_t i = 0; i < batch; i++)
        starts.push_back(i * (frames + pnam::ReceptiveField));
    std::vector<float> data(inputs);
    data.insert(data.end(), target.begin(), target.end());
    a2.SetData(data.data(), data.size());
    const uint32_t shift = (uint32_t)(inputs.size() + pnam::ReceptiveField);
    for (int i = 0; i < 3; i++)  // la seconda e la terza riusano il comando registrato
        a2.Step(weights, starts.data(), shift, 1.0, 0.0, gradient);
    Write(dir / "step_gradient.f32", gradient);

    // La sola MRSTFT: DIR/pred.f32 (batch * frames) contro gli stessi bersagli
    const auto pred = Read(dir / "pred.f32", batch * frames);
    std::vector<float> spectral(batch * frames);
    a2.SpectralGradient(pred.data(), starts.data(), shift, spectral.data());
    Write(dir / "spectral.f32", spectral);
    std::printf("%s: %zu pesi\n", device.GetName().c_str(), a2.NumWeights());
}

int main(int argc, char** argv)
{
    if (argc != 5)
    {
        std::fprintf(stderr, "uso: a2_step CANALI BATCH FRAMES DIR\n");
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
            throw std::runtime_error("canali: 3 o 8");
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "errore: %s\n", e.what());
        return 1;
    }
}
