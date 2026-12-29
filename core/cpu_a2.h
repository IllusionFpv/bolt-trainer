// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-FileCopyrightText: 2026 DLC86 and PNAM-Engine contributors
// SPDX-License-Identifier: GPL-3.0-only
// The training step on the processor: the same loss and gradient as gpu_a2.h, with the network of cpugrad's CPU backend. Each
// window of the batch has its own copy of the network, and the threads take the windows as they come. The gradients are then
// summed in the order of the windows, so the result does not depend on the threads. tests/cpu_step.cpp compares it with the GPU.
// How the gradients of cpugrad's blocks go back in the order of the weights comes from PNAM-Engine (engine.cpp, CpuKernel, GPL-3.0-only)
// by DLC86: https://github.com/DLC86/PNAM-Engine
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(_M_X64)
#include <intrin.h>
#elif defined(__x86_64__)
#include <cpuid.h>
#endif

#include "MrStft.h"
#include "Platform.h"
#include "WorkerPool.h"

#include "a2.h"
#include "filter_module.h"
#include "loss_module.h"
#include "network.h"

namespace pnam
{
inline std::string CpuName()
{
    alignas(4) char name[64] = {};
#if defined(_M_X64)
    for (int i = 0; i < 3; i++)
        __cpuid((int*)name + 4 * i, (int)(0x80000002u + i));
#elif defined(__x86_64__)
    unsigned int words[12] = {};
    for (unsigned int i = 0; i < 3; i++)
        if (!__get_cpuid(0x80000002 + i, &words[4 * i], &words[4 * i + 1], &words[4 * i + 2], &words[4 * i + 3]))
            return "processor";
    std::copy_n((const char*)words, 48, name);
#elif defined(__APPLE__)
    size_t size = sizeof(name) - 1;
    sysctlbyname("machdep.cpu.brand_string", name, &size, nullptr, 0);
#endif
    std::string text = name;
    text.erase(0, text.find_first_not_of(' '));
    text.erase(text.find_last_not_of(' ') + 1);
    return text.empty() ? "processor" : text;
}

// One thread for each physical core; BOLT_THREADS decides otherwise
inline size_t CpuThreads()
{
    if (const char* wanted = std::getenv("BOLT_THREADS"); wanted && std::atoi(wanted) > 0)
        return (size_t)std::min(std::atoi(wanted), 256);
    return std::clamp<size_t>(ThreadAffinityManager::GetPhysicalCores().size(), 1, std::max(1u, std::thread::hardware_concurrency()));
}

// The MRSTFT of a window: spectral convergence, whose norms are those of the whole batch, and log magnitude
class CpuMrStft
{
public:
    static constexpr size_t Norms = 6;    // for each resolution, of the difference and of the target

    // floor: dBFS, below it the log magnitude fades out (-300: never)
    explicit CpuMrStft(size_t frames, double floor = -300) : samples(frames)
    {
        for (const StftWindowConfig& c : MrStftDefaultResolutions)
        {
            Resolution r{ std::make_unique<StftFrameProcessor<float>>(c.FftSize, c.HopSize, c.WindowSize) };
            r.stft->SetNumSamples(frames);
            r.output.resize(r.stft->GetOutputFrames() * r.stft->GetFreqBins());
            r.target.resize(r.output.size());
            if (floor > -300)    // the power of a sine at that level, as in cpugrad and ParaNAM Trainer
                r.floor = (float)std::pow((double)c.WindowSize * 0.25 * std::pow(10.0, floor / 20), 2);
            pad = std::max(pad, r.stft->GetPadSize());
            resolutions.push_back(std::move(r));
        }
        if (frames <= pad)
            throw std::runtime_error("the MRSTFT needs windows of more than " + std::to_string(pad) + " samples");
        time.resize(2 * pad);
        spectrum.resize(pad + 1);
        padded.resize(samples + 2 * pad);
    }

    // Keeps the spectra. squares: the squared norms of this window
    void Forward(const float* output, const float* target, double (&squares)[Norms])
    {
        for (const bool isTarget : { false, true })
        {
            const float* signal = isTarget ? target : output;
            for (size_t i = 0; i < padded.size(); i++)
                padded[i] = signal[Reflect(i)];
            for (Resolution& r : resolutions)
            {
                const size_t bins = r.stft->GetFreqBins();
                r.stft->ClearFftInput(time.data());
                for (size_t f = 0; f < r.stft->GetOutputFrames(); f++)
                {
                    r.stft->ForwardFrame(padded.data() + Start(r, f), time.data(), spectrum.data());
                    for (size_t k = 0; k < bins; k++)
                        if (const std::complex<float> x(spectrum[k]); isTarget)
                            r.target[f * bins + k] = Magnitude(x);
                        else
                            r.output[f * bins + k] = x;
                }
            }
        }
        for (size_t i = 0; i < resolutions.size(); i++)
        {
            const Resolution& r = resolutions[i];
            double difference = 0, whole = 0;
            for (size_t k = 0; k < r.output.size(); k++)
            {
                const double d = Magnitude(r.output[k]) - r.target[k];
                difference += d * d;
                whole += (double)r.target[k] * r.target[k];
            }
            squares[2 * i] = difference;
            squares[2 * i + 1] = whole;
        }
    }

    // Adds the gradient to that of the output, after Forward(). norms: of the batch, or null without spectral convergence
    void Backward(const double* norms, double weight, size_t batch, float* gradient)
    {
        std::fill(padded.begin(), padded.end(), 0.0f);
        for (size_t i = 0; i < resolutions.size(); i++)
        {
            Resolution& r = resolutions[i];
            const size_t frames = r.stft->GetOutputFrames(), bins = r.stft->GetFreqBins();
            const double half = 0.5 * (double)r.stft->GetFftSize();    // for the scale of the inverse FFT
            const float log = (float)(half / (double)(frames * bins));
            const float convergence = norms && norms[2 * i] > 0 ? (float)(half * (double)batch / (norms[2 * i] * norms[2 * i + 1])) : 0;
            // withFloor is known to the compiler: without a floor the loop is the plain one
            const auto slopes = [&](size_t f, auto withFloor)
                {
                    for (size_t k = 0; k < bins; k++)
                    {
                        const std::complex<float> x = r.output[f * bins + k];
                        const float magnitude = Magnitude(x), difference = magnitude - r.target[f * bins + k];
                        const float sign = (float)((difference > 0) - (difference < 0));
                        float part = log * sign / magnitude;
                        if constexpr (withFloor.value)
                            part *= magnitude * magnitude / (magnitude * magnitude + r.floor);
                        const float slope = std::norm(x) >= Least ? (part + convergence * difference) / magnitude : 0;
                        spectrum[k] = StftBin(slope * x.real(), slope * x.imag());
                    }
                };
            for (size_t f = 0; f < frames; f++)
            {
                r.floor > 0 ? slopes(f, std::true_type{}) : slopes(f, std::false_type{});
                spectrum[0].real(2 * spectrum[0].real());
                spectrum[bins - 1].real(2 * spectrum[bins - 1].real());
                r.stft->BackwardFrame(padded.data() + Start(r, f), spectrum.data(), time.data(), weight / (double)(resolutions.size() * batch));
            }
        }
        for (size_t i = 0; i < padded.size(); i++)
            gradient[Reflect(i)] += padded[i];
    }

private:
    struct Resolution
    {
        std::unique_ptr<StftFrameProcessor<float>> stft;
        std::vector<std::complex<float>> output = {};
        std::vector<float> target = {};
        float floor = 0;    // a power
    };

    static constexpr float Least = 1e-8f;    // of the power

    static float Magnitude(std::complex<float> x) { return std::sqrt(std::max(std::norm(x), Least)); }

    size_t Start(const Resolution& r, size_t frame) const { return pad - r.stft->GetPadSize() + frame * r.stft->GetHopSize(); }

    // From a position of the padded signal to the sample
    size_t Reflect(size_t i) const { return i < pad ? pad - i : i < pad + samples ? i - pad : 2 * (samples - 1) + pad - i; }

    size_t samples, pad = 0;
    std::vector<Resolution> resolutions;
    std::vector<float> padded;
    AudioDsp::AlignedVector<StftSample> time;
    AudioDsp::AlignedVector<StftBin> spectrum;
};

// A copy of the network, for one window
class CpuCopy
{
public:
    virtual ~CpuCopy() = default;
    virtual const float* Forward(std::span<const float> weights, const float* input) = 0;
    // After Forward(). The gradient of the output is left in OutputGradient(), that of the weights is in the order of .nam files
    virtual float* OutputGradient() = 0;
    virtual const std::vector<float>& Backward() = 0;
};

template <int Channels>
class CpuCopyA2 final : public CpuCopy, private cpugrad::TrainingContextT<float>
{
public:
    CpuCopyA2(size_t frames, float headScale, bool fastTanh) : model(Activation(fastTanh))
    {
        model.SetHeadScale(headScale);
        model.SetTrainingContext(this);
        if (model.GetReceptiveField() != ReceptiveField)
            throw std::runtime_error("unexpected receptive field");
        arena.GetBuffer(input, frames + ReceptiveField);
        arena.GetBuffer(output, frames);
        arena.GetBuffer(dOutput, frames);
        values.resize(model.GetNumWeights());
    }

    const float* Forward(std::span<const float> weights, const float* from) override
    {
        if (weights.size() != values.size())
            throw std::runtime_error("wrong number of weights");
        std::copy(weights.begin(), weights.end(), values.begin());
        auto it = values.begin();
        model.SetWeights(it);
        std::copy_n(from, input.GetNumCols(), input.GetData());
        model.Forward(input, output);
        return output.GetData();
    }

    float* OutputGradient() override { return dOutput.GetData(); }

    const std::vector<float>& Backward() override
    {
        for (const Block& b : blocks)
            std::fill_n(b.gradient, b.count, 0.0f);
        model.Backward(input, dOutput, input);    // the gradient of the input is not computed
        // The blocks are not in the order of the weights: the model puts them back, as if they were its weights (from PNAM-Engine,
        // CpuKernel::backward in engine.cpp)
        for (const Block& b : blocks)
            std::copy_n(b.gradient, b.count, b.weights);
        auto it = values.begin();
        model.GetWeights(it);
        return values;
    }

private:
    struct Block { float* weights; float* gradient; size_t count; };

    cpugrad::BatchBufferArenaT<float>& GetBufferArena() override { return arena; }
    void AddWeightGradient(float* weights, float* gradient, size_t count, float) override { blocks.push_back({ weights, gradient, count }); }

    cpugrad::BatchBufferArenaT<float> arena;
    std::vector<Block> blocks;
    A2<Channels, cpugrad::CpuBackendT<float>> model;
    ChannelBufferDynamic<float, 1> input, output, dOutput;
    std::vector<float> values;
};

// With a module after the network
class CpuCopyFiltered final : public CpuCopy
{
public:
    // network: with filter.Context() frames more
    CpuCopyFiltered(std::unique_ptr<CpuCopy> network, const modules::FilterModule& filter, size_t frames) :
        network(std::move(network)), filter(filter), frames(frames), output(frames), dOutput(frames) {}

    const float* Forward(std::span<const float> weights, const float* input) override
    {
        const size_t own = weights.size() - filter.Weights();
        last.assign(weights.begin() + own, weights.end());
        raw = network->Forward(weights.first(own), input);
        filter.Forward(last, raw, output.data(), frames);
        return output.data();
    }

    float* OutputGradient() override { return dOutput.data(); }

    const std::vector<float>& Backward() override
    {
        std::vector<float> dLast(last.size());
        filter.Backward(last, raw, dOutput.data(), network->OutputGradient(), dLast, frames);
        gradient = network->Backward();
        gradient.insert(gradient.end(), dLast.begin(), dLast.end());
        return gradient;
    }

private:
    std::unique_ptr<CpuCopy> network;
    const modules::FilterModule& filter;
    size_t frames;
    const float* raw = nullptr;    // the output of the network
    std::vector<float> output, dOutput, last, gradient;
};

// Lite, Full or both, trained together
class CpuNetworks
{
public:
    // data: the inputs and the targets, as for GpuA2::SetData(); it must live as long as this
    CpuNetworks(const bool (&active)[2], size_t batch, size_t frames, const float (&headScale)[2], bool convergence, const float* data,
        size_t threads = CpuThreads()) :
        batch(batch), frames(frames), convergence(convergence), data(data), workers(MakeWorkers(threads)), pool(workers)
    {
        for (size_t side = 0; side < 2; side++)
            if (active[side])
                sides[side] = std::make_unique<Side>(*this, side, headScale[side]);
    }

    Network& Get(size_t side) { return *sides[side]; }
    size_t Threads() const { return workers.size(); }

    // As those of GpuA2. Before the first step
    void SetSpectralFloor(double level) { spectralFloor = level; }
    void SetWaveform(bool on) { waveform = on; }
    void SetFastTanh(bool on) { fastTanh = on; }
    void SetFilter(const modules::FilterModule* module) { filter = module; }    // it must live as long as this

    // Another term of the loss, after the waveform. The module must live as long as this
    void AddLoss(const modules::LossModule& module) { losses.push_back(&module); }

    // As GpuPair::Step(), with the numbers of the modules in the order of AddLoss()
    void Step(const std::vector<float>* const (&weights)[2], const size_t* starts, const StepKey& key,
        const std::vector<std::vector<float>>& tables, std::vector<float> (&gradients)[2])
    {
        const auto begin = std::chrono::steady_clock::now();
        std::vector<Side*> used;
        for (const size_t side : { 1, 0 })    // the longest first
            if (sides[side])
                used.push_back(sides[side].get());
        auto target = [&](size_t w) { return data + (uint32_t)((uint32_t)starts[w] + key.shift); };
        auto loss = [&](Side& side, size_t w, const float* output)
            {
                float* gradient = side.copies[w]->OutputGradient();
                waveform ? Waveform(output, target(w), key, gradient) : (void)std::fill_n(gradient, frames, 0.0f);
                for (size_t m = 0; m < losses.size(); m++)
                {
                    const size_t words = losses[m]->WordsPerWindow();
                    losses[m]->AddGradient({ std::span(tables[m]).subspan(w * words, words), output, target(w), gradient, frames });
                }
            };

        // The norms of the batch are needed before the first backward pass; without them a window is done all at once
        const bool norms = key.weight != 0 && convergence;
        Each(used.size() * batch, [&](size_t i)
            {
                Side& side = *used[i / batch];
                const size_t w = i % batch;
                const float* output = side.Run(w, *weights[side.index], data + starts[w]);
                loss(side, w, output);
                if (key.weight != 0)
                    side.Spectral(w).Forward(output, target(w), side.squares[w].values);
                if (!norms)
                    side.Finish(w, nullptr, key.weight);
            });
        if (norms)
        {
            for (Side* side : used)
                for (size_t n = 0; n < CpuMrStft::Norms; n++)
                {
                    double sum = 0;
                    for (const auto& s : side->squares)
                        sum += s.values[n];
                    side->norms[n] = std::sqrt(sum);
                }
            Each(used.size() * batch, [&](size_t i) { used[i / batch]->Finish(i % batch, used[i / batch]->norms, key.weight); });
        }
        for (Side* side : used)
        {
            std::vector<float>& gradient = gradients[side->index];
            std::fill(gradient.begin(), gradient.end(), 0.0f);
            for (const std::vector<float>* part : side->parts)
                for (size_t i = 0; i < gradient.size(); i++)
                    gradient[i] += (*part)[i];
        }
        times.submit += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count();
    }

    StepTimes times;

private:
    size_t FilterContext() const { return filter ? filter->Context() : 0; }
    const modules::FilterModule* filter = nullptr;

    struct Side final : Network
    {
        struct Squares { double values[CpuMrStft::Norms]; };

        Side(CpuNetworks& owner, size_t index, float headScale) :
            owner(owner), index(index), headScale(headScale), copies(owner.batch), spectral(owner.batch), parts(owner.batch), squares(owner.batch) {}

        // The copies are made by the thread that first needs them
        const float* Run(size_t w, std::span<const float> weights, const float* input)
        {
            if (!copies[w])
            {
                const size_t frames = owner.frames + owner.FilterContext();
                index ? (void)(copies[w] = std::make_unique<CpuCopyA2<8>>(frames, headScale, owner.fastTanh))
                      : (void)(copies[w] = std::make_unique<CpuCopyA2<3>>(frames, headScale, owner.fastTanh));
                if (owner.filter)
                    copies[w] = std::make_unique<CpuCopyFiltered>(std::move(copies[w]), *owner.filter, owner.frames);
            }
            return copies[w]->Forward(weights, input);
        }

        CpuMrStft& Spectral(size_t w)
        {
            if (!spectral[w])
                spectral[w] = std::make_unique<CpuMrStft>(owner.frames, owner.spectralFloor);
            return *spectral[w];
        }

        void Finish(size_t w, const double* batchNorms, double weight)
        {
            if (weight != 0)
                spectral[w]->Backward(batchNorms, weight, owner.batch, copies[w]->OutputGradient());
            parts[w] = &copies[w]->Backward();
        }

        void Forward(std::span<const float> weights, const float* inputs, float* outputs) override
        {
            owner.Each(owner.batch, [&](size_t w)
                { std::copy_n(Run(w, weights, inputs + w * (owner.frames + owner.FilterContext() + ReceptiveField)), owner.frames, outputs + w * owner.frames); });
        }

        void Predict(std::span<const float> weights, const size_t* starts, float* outputs) override
        {
            owner.Each(owner.batch, [&](size_t w) { std::copy_n(Run(w, weights, owner.data + starts[w]), owner.frames, outputs + w * owner.frames); });
        }

        CpuNetworks& owner;
        size_t index;
        float headScale;
        std::vector<std::unique_ptr<CpuCopy>> copies;
        std::vector<std::unique_ptr<CpuMrStft>> spectral;
        std::vector<const std::vector<float>*> parts;    // the gradient of each window
        std::vector<Squares> squares;
        double norms[CpuMrStft::Norms] = {};
    };

    // The threads are not tied to a core: the computer stays usable during a training
    struct Worker { void PinThread() const { DenormalManager::DisableDenormals(); } };

    static std::vector<std::unique_ptr<Worker>> MakeWorkers(size_t count)
    {
        std::vector<std::unique_ptr<Worker>> made(count);
        for (auto& worker : made)
            worker = std::make_unique<Worker>();
        return made;
    }

    // task(0) ... task(count - 1), on all the threads. The first error is thrown here
    template <typename Task>
    void Each(size_t count, const Task& task)
    {
        std::atomic<size_t> next = 0;
        std::atomic<bool> failed = false;
        std::exception_ptr error;
        pool.Run([&](Worker&, size_t)
            {
                try
                {
                    for (size_t i; (i = next++) < count;)
                        task(i);
                }
                catch (...)
                {
                    if (!failed.exchange(true))
                        error = std::current_exception();
                }
            });
        if (error)
            std::rethrow_exception(error);
    }

    // The gradient of the MSE, plus that of the pre-emphasized error (gpugrad/shaders/reference/waveform_loss.comp)
    void Waveform(const float* output, const float* target, const StepKey& key, float* gradient) const
    {
        const float scale = (float)(2 * key.scale / ((double)frames * (double)batch));
        for (size_t t = 0; t < frames; t++)
            gradient[t] = (output[t] - target[t]) * scale;
        if (key.emph == 0)
            return;
        const float emph = (float)(2 * key.emph / ((double)(frames - 1) * (double)batch)), pre = (float)key.pre;
        for (size_t t = 1; t < frames; t++)
        {
            const float error = ((output[t] - target[t]) - pre * (output[t - 1] - target[t - 1])) * emph;
            gradient[t] += error;
            gradient[t - 1] -= pre * error;
        }
    }

    size_t batch, frames;
    bool convergence, waveform = true, fastTanh = false;
    double spectralFloor = -300;
    const float* data;
    std::vector<const modules::LossModule*> losses;
    std::unique_ptr<Side> sides[2];
    std::vector<std::unique_ptr<Worker>> workers;
    cpugrad::WorkerPoolT<Worker> pool;
};
}
