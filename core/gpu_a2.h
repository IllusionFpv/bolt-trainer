// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// The A2 on the GPU (gpugrad) with ONE set of weights for the whole batch, written from outside at every step (by the
// hypernetwork), and the gradients read back. Weights and gradients are flat vectors in the order of .nam files.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "GpuGraph.h"
#include "GpuMrStft.h"

#include "filter_module.h"
#include "loss_module.h"
#include "a2.h"
#include "network.h"

namespace pnam
{
// Should the convolutions read their weights from uniform buffers? Same results but for rounding, only the speed changes: with
// NVIDIA's driver it is faster (RTX 3070 Laptop, Full + Lite: +16% at 16 bits, +7% at 32), on an RX 7600 it is not.
// BOLT_UNIFORM_WEIGHTS=0 or 1 decides for any card, to compare
inline bool UniformWeights(const gpugrad::GpuDevice& device)
{
    if (const char* wanted = std::getenv("BOLT_UNIFORM_WEIGHTS"); wanted && *wanted)
        return std::string_view(wanted) != "0";
    return device.GetInfo().Driver.starts_with("NVIDIA");
}

template <int Channels>
class GpuA2 final : public Network
{
    using Model = A2<Channels, gpugrad::GpuBackend>;

public:
    using Table = std::vector<float>;

    // batch windows of frames output samples (the input of each one has ReceptiveField extra samples). shared: the memory of a
    // GpuPair, together with the other network. filter: a module after the network, with its weights after the others; it must live as long as this
    GpuA2(gpugrad::GpuDevice& device, size_t batch, size_t frames, float headScale, bool half = false,
        std::shared_ptr<gpugrad::GpuTrainingContext> shared = nullptr, bool fastTanh = false,
        const modules::FilterModule* filter = nullptr) :
        batch(batch),
        frames(frames),
        count(WeightCount() + FilterWeights(filter)),
        filter(filter),
        networkFrames(frames + (filter ? filter->Context() : 0)),
        owner(shared ? shared : std::make_shared<gpugrad::GpuTrainingContext>(device, batch, ParameterFloats(filter), ArenaFloats(batch, frames, filter))),
        context(*owner),
        firstBlock(context.GetGradientBlocks().size()),
        model(Activation(fastTanh))
    {
        model.SetHeadScale(headScale);
        context.SetHalfMemory(half);    // 16-bit activations and layer gradients
        context.SetUniformWeights(UniformWeights(device));
        model.SetTrainingContext(&context);
        if (filter)
        {
            filterWeights = context.AllocateParameters(filter->Weights());
            filterGradient = context.AllocateParameters(filter->Weights());
            context.AddWeightGradient(filterWeights, filterGradient);
        }
        endBlock = context.GetGradientBlocks().size();

        if (model.GetReceptiveField() != ReceptiveField)
            throw std::runtime_error("unexpected receptive field");

        gpugrad::GpuArena& arena = context.GetBufferArena();
        arena.GetBuffer(input, networkFrames + ReceptiveField);
        arena.GetBuffer(output, frames);
        arena.GetBuffer(dOutput, frames);
        arena.GetBuffer(dInput, networkFrames + ReceptiveField);
        if (filter)
        {
            arena.GetBuffer(raw, networkFrames);
            arena.GetBuffer(dRaw, networkFrames);
        }

        offsets.resize(batch);
        offsetsTable = arena.Allocate(batch);
        mrStft = std::make_unique<gpugrad::GpuMrStftLoss>(context, frames);
        // The kernels of cpugrad as they were: one offset for each window, 32-bit audio. The plain names now want input/target pairs
        mrStft->SetReferenceOffsets(true);
        mrStft->SetHalfAudio(false);
        mrStft->EnableConvergence();

        BuildWeightMap();
    }

    size_t NumWeights() const { return count; }

    // The memory one network needs, in floats
    static size_t ParameterFloats(const modules::FilterModule* filter = nullptr) { return 2 * (WeightCount() + FilterWeights(filter)) + 4096; }

    // Like MakeA2GpuTrainer in nam-cpu-trainer, plus our own buffers and the partial gradients of the weights
    static size_t ArenaFloats(size_t batch, size_t frames, const modules::FilterModule* filter = nullptr)
    {
        const size_t windowSamples = frames + ReceptiveField + (filter ? filter->Context() : 0);
        const size_t perWindow = ((3 * 23) + 8) * Channels * (windowSamples + 16) + (filter ? 6 : 4) * (windowSamples + 16);
        return perWindow * batch + gpugrad::MaxWeightGradientFloats(batch, windowSamples, WeightCount())
            + gpugrad::GpuMrStftLoss::ArenaFloats(batch, frames, true);
    }

    // inputs: batch * (frames + ReceptiveField); outputs: batch * frames
    void Forward(std::span<const float> weights, const float* inputs, float* outputs) override
    {
        SetWeights(weights);
        context.ZeroGradients();
        context.Upload(input, inputs);
        context.SelectRecording(0);

        context.Begin();
        RecordNetwork();
        context.Submit();

        context.Download(output, outputs);
    }

    // after Forward(). outputGradient: batch * frames; gradient: NumWeights(), summed over the batch
    void Backward(const float* outputGradient, std::span<float> gradient)
    {
        context.SelectRecording(0);
        context.Upload(dOutput, outputGradient);

        context.Begin();
        RecordBackward();
        context.RecordDownloadParameters();
        context.Submit();

        ReadGradient(gradient);
    }

    // Data kept on the GPU (inputs and targets in a single block). A window is given by the position of its first input
    // sample (frames + ReceptiveField samples); the target is the frames samples starting targetShift further on, the same
    // for the whole batch. At the end there must be frames + ReceptiveField spare samples.
    void SetData(const float* values, size_t numSamples)
    {
        keys.clear();
        context.CreateData(numSamples);
        context.UploadData(0, values, numSamples);
    }

    // A whole step in a single submission: forward, mseScale * MSE + mrstftWeight * MRSTFT (as in ParaNAM: spectral
    // convergence + log magnitude over the whole batch), backward. gradient is the same as in Backward().
    // slot: a recording kept aside for each value (one per capture), redone only when the constants change
    void Step(std::span<const float> weights, const size_t* starts, uint32_t targetShift, double mseScale, double mrstftWeight,
        std::span<float> gradient, size_t slot = 0, double emphScale = 0, double pre = 0)
    {
        using Clock = std::chrono::steady_clock;
        auto micro = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); };
        const Clock::time_point start = Clock::now();

        SetWeights(weights);
        context.ZeroGradients();
        SetOffsets(starts);
        Require(total == 0, "with a split batch use StepStart, StepMiddle, StepEnd");

        // The context's slot 0 is left to Forward(), Backward() and the others
        context.SelectRecording(slot + 1);
        if (keys.size() <= slot)
            keys.resize(slot + 1);
        const Key key{ mseScale, mrstftWeight, emphScale, pre, targetShift };

        if (keys[slot] == key && context.CanResubmit())
        {
            SetHostTables();
            const Clock::time_point ready = Clock::now();
            times.write += micro(start, ready);
            times.gpu += context.Resubmit();
            times.submit += micro(ready, Clock::now());
        }
        else
        {
            const Clock::time_point ready = Clock::now();
            times.write += micro(start, ready);
            context.Begin();
            RecordStep(key);
            context.RecordDownloadParameters();
            const Clock::time_point built = Clock::now();
            times.record += micro(ready, built);
            times.gpu += context.Submit();
            times.submit += micro(built, Clock::now());

            keys[slot] = key;
        }

        const Clock::time_point done = Clock::now();
        ReadGradient(gradient);
        times.read += micro(done, Clock::now());
    }

    StepTimes times;

    // The MRSTFT with spectral convergence (as usual) or with the log magnitude alone. Before the first step
    void SetSpectralConvergence(bool on) { convergence = on; keys.clear(); }

    // Below this level (dBFS) the log magnitude fades out; -300: never. Before the first step
    void SetSpectralFloor(double level) { spectralFloor = level; keys.clear(); }

    // Without its own waveform loss: a module takes its place. Before the first step
    void SetWaveform(bool on) { waveform = on; keys.clear(); }

    // Another term of the loss, after the waveform. Before the first step; the module must live as long as this
    void AddLoss(const modules::LossModule& module)
    {
        losses.push_back({ &module, context.GetBufferArena().Allocate(batch * module.WordsPerWindow()), Table(batch * module.WordsPerWindow()) });
        keys.clear();
    }

    // The numbers of the modules for the next step, in the order of AddLoss(). first: which window of the batch is the first here
    void SetLossTables(const std::vector<Table>& tables, size_t first = 0)
    {
        for (size_t m = 0; m < losses.size(); m++)
            std::copy_n(tables[m].begin() + first * losses[m].module->WordsPerWindow(), losses[m].table.size(), losses[m].table.begin());
    }

    // The batch split across devices: this one does a part of `whole` windows in total
    void SetSplit(size_t whole) { total = whole; keys.clear(); }

    // Phase 1 (submits without waiting): forward, MSE/ESR, spectra and norms of this part
    void StepStart(std::span<const float> weights, const size_t* starts, uint32_t targetShift, double mseScale, double mrstftWeight,
        size_t slot, double emphScale, double pre)
    {
        SetWeights(weights);
        context.ZeroGradients();
        SetOffsets(starts);
        current = { slot, mrstftWeight };
        context.SelectRecording(2 * slot + 1);
        if (keys.size() <= slot)
            keys.resize(slot + 1);
        const Key key{ mseScale, mrstftWeight, emphScale, pre, targetShift };
        fresh = !(keys[slot] == key && context.CanResubmit());

        if (!fresh)
        {
            SetHostTables();
            context.ResubmitStart();
            return;
        }
        context.Begin();
        RecordForward();
        RecordWaveform(targetShift, mseScale, emphScale, pre);
        RecordLosses(targetShift);
        SetTerm(mrstftWeight);
        mrStft->RecordNorms(offsetsTable, output, targetShift, 1.0 / (double)total);
        context.SubmitStart();
        keys[slot] = key;
    }

    // Waits for phase 1 and returns the norms of this part (6 numbers: two per resolution)
    void StepNorms(float* norms)
    {
        context.Finish();
        mrStft->GetNorms(norms);
    }

    // Phase 2 (submits without waiting), with the norms of the whole batch: spectral gradient and backward pass
    void StepMiddle(const float* norms)
    {
        context.SelectRecording(2 * current.slot + 2);
        mrStft->SetNorms(norms);

        // the phase 2 recording is valid as long as the phase 1 one is
        if (!fresh && context.CanResubmit())
        {
            context.ResubmitStart();
            return;
        }
        context.Begin();
        SetTerm(current.weight);
        mrStft->RecordRest(dOutput, 1.0 / (double)total, total);
        RecordBackward();
        context.RecordDownloadParameters();
        context.SubmitStart();
    }

    void StepEnd(std::span<float> gradient)
    {
        context.Finish();
        ReadGradient(gradient);
    }

    // The output alone, for validation. outputs: batch * frames
    void Predict(std::span<const float> weights, const size_t* starts, float* outputs) override
    {
        SetWeights(weights);
        context.ZeroGradients();
        SetOffsets(starts);
        context.SelectRecording(0);
        context.Begin();
        RecordForward();
        context.Submit();
        context.Download(output, outputs);
    }

    // MRSTFT alone, to compare with ParaNAM's engine: gradient with respect to the output pred. pred and gradient:
    // batch * frames.
    void SpectralGradient(const float* pred, const size_t* starts, uint32_t targetShift, float* gradient)
    {
        SetOffsets(starts);
        context.SelectRecording(0);
        context.Upload(output, pred);
        context.Begin();
        context.RecordUpload(offsetsTable, offsets.data(), offsets.size());
        dOutput.SetZero();
        RecordSpectral(1.0, targetShift);
        context.Submit();
        context.Download(dOutput, gradient);
    }

private:
    template <int, int>
    friend class GpuPair;

    using Key = StepKey;
    std::vector<Key> keys;    // constants recorded in each slot

    // Everything the GPU does in a step, but the download of the gradients
    void RecordStep(const Key& key)
    {
        RecordForward();
        RecordWaveform(key.shift, key.scale, key.emph, key.pre);
        RecordLosses(key.shift);
        RecordSpectral(key.weight, key.shift);
        RecordBackward();
    }

    // MSE (or ESR) averaged over the whole batch
    void RecordWaveform(uint32_t targetShift, double mseScale, double emphScale, double pre)
    {
        if (!waveform)
        {
            dOutput.SetZero();
            return;
        }
        const double whole = (double)(total ? total : batch);
        struct
        {
            uint32_t offsets, outOffset, outStride, dOutOffset, dOutStride, numCols, targetShift, numActive;
            float scale;
        } mse = { offsetsTable, output.GetOffset(), output.GetWindowStride(), dOutput.GetOffset(), dOutput.GetWindowStride(), (uint32_t)frames,
            targetShift, (uint32_t)batch, (float)(2.0 * mseScale / ((double)frames * whole)) };
        if (emphScale == 0)
            context.Dispatch("mse_loss_reference", {}, mse, gpugrad::NumGroups(frames), (uint32_t)batch);
        else    // ESR: plus the pre-emphasized error, averaged over the frames - 1 samples of each window
        {
            struct
            {
                decltype(mse) base;
                float emphScale, pre;
            } esr = { mse, (float)(2.0 * emphScale / ((double)(frames - 1) * whole)), (float)pre };
            context.Dispatch("waveform_loss_reference", {}, esr, gpugrad::NumGroups(frames), (uint32_t)batch);
        }
    }

    struct Loss { const modules::LossModule* module; uint32_t at; Table table; };
    std::vector<Loss> losses;

    void RecordLosses(uint32_t targetShift)
    {
        for (const Loss& loss : losses)
        {
            context.RecordUpload(loss.at, loss.table.data(), loss.table.size());
            loss.module->Record(context, { loss.at, output, dOutput, frames, batch, offsetsTable, targetShift });
        }
    }

    // What a recording made before reads at the next submission: the windows and the numbers of the modules
    void SetHostTables()
    {
        context.SetHostWords(offsetsTable, offsets.data(), offsets.size());
        for (const Loss& loss : losses)
            context.SetHostWords(loss.at, loss.table.data(), loss.table.size());
    }

    size_t total = 0;    // 0: the batch is all here
    bool convergence = true, waveform = true;
    double spectralFloor = -300;
    struct { size_t slot = 0; double weight = 0; } current;
    bool fresh = true;

    static void Require(bool ok, const char* what)
    {
        if (!ok)
            throw std::runtime_error(what);
    }

    cpugrad::LossTerm SpectralTerm(double weight) const
    {
        cpugrad::LossTerm term = cpugrad::ParseLossSpec("mrstft:1:sc=1").front();
        term.Weight = weight;
        // Off: too small to count, but not 0. With 0 cpugrad takes another path, which needs the spectra of every window
        // computed beforehand. So it costs the same with and without
        if (!convergence)
            term.Params["sc"] = 1e-30;
        term.Params["floor"] = spectralFloor;
        return term;
    }

    void SetTerm(double weight)
    {
        mrStft->SetTerm(SpectralTerm(weight));
    }

    void SetOffsets(const size_t* starts)
    {
        for (size_t w = 0; w < batch; w++)
            offsets[w] = (uint32_t)starts[w];
    }

    // The batch inputs from the data and the forward pass
    void RecordForward()
    {
        context.RecordUpload(offsetsTable, offsets.data(), offsets.size());

        struct { uint32_t offsets, dstOffset, dstStride, numCols; } gather = { offsetsTable, input.GetOffset(), input.GetWindowStride(), (uint32_t)(networkFrames + ReceptiveField) };
        context.Dispatch("gather_windows_reference", {}, gather, gpugrad::NumGroups(networkFrames + ReceptiveField), (uint32_t)batch);

        RecordNetwork();
    }

    // From input to output
    void RecordNetwork()
    {
        gpugrad::GpuSpan<1>& out = filter ? raw : output;
        out.SetZero();
        model.Forward(input, out);
        if (filter)
            filter->RecordForward(context, Places());
    }

    // From dOutput to the gradients
    void RecordBackward()
    {
        if (filter)
            filter->RecordBackward(context, Places());
        model.Backward(input, filter ? dRaw : dOutput, dInput);
    }

    modules::FilterPlaces Places() const { return { filterWeights.offset, filterGradient.offset, raw, dRaw, output, dOutput, frames, batch }; }
    static size_t FilterWeights(const modules::FilterModule* filter) { return filter ? filter->Weights() : 0; }

    void RecordSpectral(double weight, uint32_t targetShift)
    {
        mrStft->SetTerm(SpectralTerm(weight));
        mrStft->Record(offsetsTable, 0, output, dOutput, targetShift, batch, 1.0 / (double)batch);
    }

    static size_t WeightCount()
    {
        Model probe;
        return probe.GetNumWeights();
    }

    // The order of the weights in GPU memory is not the .nam one: we write the indices as weights and look at where they
    // ended up (13 thousand, exact in float). Gradients have the same layout as the weights.
    void BuildWeightMap()
    {
        std::vector<float> indices(count);
        for (size_t i = 0; i < count; i++)
            indices[i] = (float)i;

        auto it = indices.begin();
        model.SetWeights(it);
        if (filter)
            std::copy(it, indices.end(), filterWeights.host);

        for (const gpugrad::GradientBlock& block : Blocks())
            for (size_t i = 0; i < block.weights.count; i++)
                map.push_back((size_t)block.weights.host[i]);

        if (map.size() != count)
            throw std::runtime_error("gradient blocks do not match the weights");
    }

    // Those of this network: in a shared memory there are also the other's
    std::span<const gpugrad::GradientBlock> Blocks() const
    {
        return std::span(context.GetGradientBlocks()).subspan(firstBlock, endBlock - firstBlock);
    }

    void SetWeights(std::span<const float> weights)
    {
        if (weights.size() != count)
            throw std::runtime_error("wrong number of weights");

        size_t next = 0;
        for (const gpugrad::GradientBlock& block : Blocks())
            for (size_t i = 0; i < block.weights.count; i++)
                block.weights.host[i] = weights[map[next++]];

        context.ParametersChanged();
    }

    void ReadGradient(std::span<float> gradient)
    {
        size_t next = 0;
        for (const gpugrad::GradientBlock& block : Blocks())
            for (size_t i = 0; i < block.dWeights.count; i++)
                gradient[map[next++]] = block.dWeights.host[i];
    }

    size_t batch, frames, count;
    const modules::FilterModule* filter;
    size_t networkFrames;    // of the output of the network: more than frames if the filter looks back
    gpugrad::GpuParameters filterWeights, filterGradient;
    gpugrad::GpuSpan<1> raw, dRaw;    // between the network and the filter
    Model model;
    std::shared_ptr<gpugrad::GpuTrainingContext> owner;
    gpugrad::GpuTrainingContext& context;
    size_t firstBlock, endBlock = 0;
    gpugrad::GpuSpan<1> input, output, dOutput, dInput;
    std::vector<size_t> map;
    std::unique_ptr<gpugrad::GpuMrStftLoss> mrStft;
    std::vector<uint32_t> offsets;
    uint32_t offsetsTable = 0;
};

// Two networks trained on the same windows, in a single submission: one wait instead of two. They share memory and data; the results
// are the same as with two separate ones
template <int First, int Second>
class GpuPair
{
public:
    // Does it all fit in one buffer of this device?
    static bool Fits(const gpugrad::GpuDevice& device, size_t batch, size_t frames, const modules::FilterModule* filter = nullptr)
    {
        // a block of parameters starts on 4 floats or where a uniform buffer can start
        const size_t alignment = std::max<size_t>(4, device.GetUniformOffsetAlignment() / sizeof(float));
        return (Parameters(filter) * alignment + 16 + Arena(batch, frames, filter)) * sizeof(float) <= device.GetMaxBufferBytes();
    }

    GpuPair(gpugrad::GpuDevice& device, size_t batch, size_t frames, float firstHeadScale, float secondHeadScale, bool half, bool fastTanh = false,
        const modules::FilterModule* filter = nullptr) :
        context(std::make_shared<gpugrad::GpuTrainingContext>(device, batch, Parameters(filter), Arena(batch, frames, filter))),
        first(std::make_unique<GpuA2<First>>(device, batch, frames, firstHeadScale, half, context, fastTanh, filter)),
        second(std::make_unique<GpuA2<Second>>(device, batch, frames, secondHeadScale, half, context, fastTanh, filter))
    {
    }

    void SetData(const float* values, size_t numSamples)
    {
        keys.clear();
        first->SetData(values, numSamples);
    }

    // Like GpuA2::Step(), for both
    void Step(std::span<const float> firstWeights, std::span<const float> secondWeights, const size_t* starts, const StepKey& key,
        std::span<float> firstGradient, std::span<float> secondGradient, size_t slot)
    {
        using Clock = std::chrono::steady_clock;
        auto micro = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); };
        const Clock::time_point start = Clock::now();

        first->SetWeights(firstWeights);
        second->SetWeights(secondWeights);
        context->ZeroGradients();
        first->SetOffsets(starts);
        second->SetOffsets(starts);

        // The context's slot 0 is left to Forward(), Predict() and the others
        context->SelectRecording(slot + 1);
        if (keys.size() <= slot)
            keys.resize(slot + 1);

        if (keys[slot] == key && context->CanResubmit())
        {
            first->SetHostTables();
            second->SetHostTables();
            const Clock::time_point ready = Clock::now();
            times.write += micro(start, ready);
            times.gpu += context->Resubmit();
            times.submit += micro(ready, Clock::now());
        }
        else
        {
            const Clock::time_point ready = Clock::now();
            times.write += micro(start, ready);
            context->Begin();
            first->RecordStep(key);
            second->RecordStep(key);
            context->RecordDownloadParameters();
            const Clock::time_point built = Clock::now();
            times.record += micro(ready, built);
            times.gpu += context->Submit();
            times.submit += micro(built, Clock::now());
            keys[slot] = key;
        }

        const Clock::time_point done = Clock::now();
        first->ReadGradient(firstGradient);
        second->ReadGradient(secondGradient);
        times.read += micro(done, Clock::now());
    }

    void AddLoss(const modules::LossModule& module)
    {
        first->AddLoss(module);
        second->AddLoss(module);
        keys.clear();
    }

    void SetLossTables(const std::vector<std::vector<float>>& tables)
    {
        first->SetLossTables(tables);
        second->SetLossTables(tables);
    }

    // One network alone, for the validation. Not its Step(): the recordings of the pair rely on tables that it would change
    GpuA2<First>& GetFirst() { return *first; }
    GpuA2<Second>& GetSecond() { return *second; }

    StepTimes times;

private:
    static size_t Parameters(const modules::FilterModule* filter) { return GpuA2<First>::ParameterFloats(filter) + GpuA2<Second>::ParameterFloats(filter); }
    static size_t Arena(size_t batch, size_t frames, const modules::FilterModule* filter)
    {
        return GpuA2<First>::ArenaFloats(batch, frames, filter) + GpuA2<Second>::ArenaFloats(batch, frames, filter);
    }

    std::vector<StepKey> keys;
    std::shared_ptr<gpugrad::GpuTrainingContext> context;
    std::unique_ptr<GpuA2<First>> first;
    std::unique_ptr<GpuA2<Second>> second;
};
}
