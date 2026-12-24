// SPDX-License-Identifier: GPL-3.0-only
// The A2 on the GPU (gpugrad) with ONE set of weights for the whole batch, written from outside at every step (by the
// hypernetwork), and the gradients read back. Weights and gradients are flat vectors in the order of .nam files.
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include "GpuGraph.h"
#include "GpuMrStft.h"

#include "a2.h"

namespace pnam
{
constexpr size_t ReceptiveField = 6346;

// Where the time of Step() goes, in summed microseconds
struct StepTimes
{
    double write = 0;     // weights, zeroed gradients, positions (CPU)
    double record = 0;    // command recording (CPU), when the capture changes
    double submit = 0;    // submitting and waiting for the GPU
    double gpu = 0;       // of which spent running on the GPU (timestamps)
    double read = 0;      // gradients read back (CPU)
};

template <int Channels>
class GpuA2
{
    using Model = A2<Channels, gpugrad::GpuBackend>;

public:
    // batch windows of frames output samples (the input of each one has ReceptiveField extra samples)
    GpuA2(gpugrad::GpuDevice& device, size_t batch, size_t frames, float headScale, bool half = false) :
        batch(batch),
        frames(frames),
        count(WeightCount()),
        context(device, batch, 2 * count + 4096, ArenaFloats(batch, frames + ReceptiveField))
    {
        model.SetHeadScale(headScale);
        context.SetHalfMemory(half);    // 16-bit activations and layer gradients
        model.SetTrainingContext(&context);

        if (model.GetReceptiveField() != ReceptiveField)
            throw std::runtime_error("unexpected receptive field");

        gpugrad::GpuArena& arena = context.GetBufferArena();
        arena.GetBuffer(input, frames + ReceptiveField);
        arena.GetBuffer(output, frames);
        arena.GetBuffer(dOutput, frames);
        arena.GetBuffer(dInput, frames + ReceptiveField);

        offsets.resize(batch);
        offsetsTable = arena.Allocate(batch);
        mrStft = std::make_unique<gpugrad::GpuMrStftLoss>(context, frames);
        mrStft->EnableConvergence();

        BuildWeightMap();
    }

    size_t NumWeights() const { return count; }

    // inputs: batch * (frames + ReceptiveField); outputs: batch * frames
    void Forward(std::span<const float> weights, const float* inputs, float* outputs)
    {
        SetWeights(weights);
        context.ZeroGradients();
        context.Upload(input, inputs);
        context.SelectRecording(0);

        context.Begin();
        output.SetZero();
        model.Forward(input, output);
        context.Submit();

        context.Download(output, outputs);
    }

    // after Forward(). outputGradient: batch * frames; gradient: NumWeights(), summed over the batch
    void Backward(const float* outputGradient, std::span<float> gradient)
    {
        context.SelectRecording(0);
        context.Upload(dOutput, outputGradient);

        context.Begin();
        model.Backward(input, dOutput, dInput);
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
            context.SetHostWords(offsetsTable, offsets.data(), offsets.size());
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
            RecordForward();

            RecordWaveform(targetShift, mseScale, emphScale, pre);

            RecordSpectral(mrstftWeight, targetShift);

            model.Backward(input, dOutput, dInput);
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
            context.SetHostWords(offsetsTable, offsets.data(), offsets.size());
            context.ResubmitStart();
            return;
        }
        context.Begin();
        RecordForward();
        RecordWaveform(targetShift, mseScale, emphScale, pre);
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
        model.Backward(input, dOutput, dInput);
        context.RecordDownloadParameters();
        context.SubmitStart();
    }

    void StepEnd(std::span<float> gradient)
    {
        context.Finish();
        ReadGradient(gradient);
    }

    // The output alone, for validation. outputs: batch * frames
    void Predict(std::span<const float> weights, const size_t* starts, float* outputs)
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
    struct Key
    {
        double scale = 0, weight = 0, emph = 0, pre = 0;
        uint32_t shift = 0;
        bool operator==(const Key&) const = default;
    };
    std::vector<Key> keys;    // constants recorded in each slot

    // MSE (or ESR) averaged over the whole batch
    void RecordWaveform(uint32_t targetShift, double mseScale, double emphScale, double pre)
    {
        const double whole = (double)(total ? total : batch);
        struct
        {
            uint32_t offsets, outOffset, outStride, dOutOffset, dOutStride, numCols, targetShift, numActive;
            float scale;
        } mse = { offsetsTable, output.GetOffset(), output.GetWindowStride(), dOutput.GetOffset(), dOutput.GetWindowStride(), (uint32_t)frames,
            targetShift, (uint32_t)batch, (float)(2.0 * mseScale / ((double)frames * whole)) };
        if (emphScale == 0)
            context.Dispatch("mse_loss", {}, mse, gpugrad::NumGroups(frames), (uint32_t)batch);
        else    // ESR: plus the pre-emphasized error, averaged over the frames - 1 samples of each window
        {
            struct
            {
                decltype(mse) base;
                float emphScale, pre;
            } esr = { mse, (float)(2.0 * emphScale / ((double)(frames - 1) * whole)), (float)pre };
            context.Dispatch("waveform_loss", {}, esr, gpugrad::NumGroups(frames), (uint32_t)batch);
        }
    }

    size_t total = 0;    // 0: the batch is all here
    struct { size_t slot = 0; double weight = 0; } current;
    bool fresh = true;

    static void Require(bool ok, const char* what)
    {
        if (!ok)
            throw std::runtime_error(what);
    }

    void SetTerm(double weight)
    {
        cpugrad::LossTerm term = cpugrad::ParseLossSpec("mrstft:1:sc=1").front();
        term.Weight = weight;
        mrStft->SetTerm(term);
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

        struct { uint32_t offsets, dstOffset, dstStride, numCols; } gather = { offsetsTable, input.GetOffset(), input.GetWindowStride(), (uint32_t)(frames + ReceptiveField) };
        context.Dispatch("gather_windows", {}, gather, gpugrad::NumGroups(frames + ReceptiveField), (uint32_t)batch);

        output.SetZero();
        model.Forward(input, output);
    }

    void RecordSpectral(double weight, uint32_t targetShift)
    {
        cpugrad::LossTerm term = cpugrad::ParseLossSpec("mrstft:1:sc=1").front();
        term.Weight = weight;
        mrStft->SetTerm(term);
        mrStft->Record(offsetsTable, 0, output, dOutput, targetShift, batch, 1.0 / (double)batch);
    }

    static size_t WeightCount()
    {
        Model probe;
        return probe.GetNumWeights();
    }

    // Like MakeA2GpuTrainer in nam-cpu-trainer, plus our own buffers and the partial gradients of the weights
    static size_t ArenaFloats(size_t batch, size_t windowSamples)
    {
        const size_t perWindow = ((3 * 23) + 8) * Channels * (windowSamples + 16) + 4 * (windowSamples + 16);
        return perWindow * batch + gpugrad::MaxWeightGradientFloats(batch, windowSamples, WeightCount())
            + gpugrad::GpuMrStftLoss::ArenaFloats(batch, windowSamples - ReceptiveField, true);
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

        for (const gpugrad::GradientBlock& block : context.GetGradientBlocks())
            for (size_t i = 0; i < block.weights.count; i++)
                map.push_back((size_t)block.weights.host[i]);

        if (map.size() != count)
            throw std::runtime_error("gradient blocks do not match the weights");
    }

    void SetWeights(std::span<const float> weights)
    {
        if (weights.size() != count)
            throw std::runtime_error("wrong number of weights");

        size_t next = 0;
        for (const gpugrad::GradientBlock& block : context.GetGradientBlocks())
            for (size_t i = 0; i < block.weights.count; i++)
                block.weights.host[i] = weights[map[next++]];

        context.ParametersChanged();
    }

    void ReadGradient(std::span<float> gradient)
    {
        size_t next = 0;
        for (const gpugrad::GradientBlock& block : context.GetGradientBlocks())
            for (size_t i = 0; i < block.dWeights.count; i++)
                gradient[map[next++]] = block.dWeights.host[i];
    }

    size_t batch, frames, count;
    Model model;
    gpugrad::GpuTrainingContext context;
    gpugrad::GpuSpan<1> input, output, dOutput, dInput;
    std::vector<size_t> map;
    std::unique_ptr<gpugrad::GpuMrStftLoss> mrStft;
    std::vector<uint32_t> offsets;
    uint32_t offsetsTable = 0;
};
}
