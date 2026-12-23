// SPDX-License-Identifier: GPL-3.0-only
// L'A2 sulla GPU (gpugrad) con UN set di pesi per tutto il batch, scritto da fuori a ogni passo (dall'ipernetwork) e coi
// gradienti riletti. Pesi e gradienti sono vettori piatti nell'ordine dei file .nam.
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

// Dove va il tempo di Step(), in microsecondi sommati
struct StepTimes
{
    double write = 0;     // pesi, gradienti azzerati, posizioni (CPU)
    double record = 0;    // registrazione del comando (CPU), quando cambia la cattura
    double submit = 0;    // invio e attesa della GPU
    double gpu = 0;       // di cui eseguito dalla GPU (timestamp)
    double read = 0;      // gradienti riletti (CPU)
};

template <int Channels>
class GpuA2
{
    using Model = A2<Channels, gpugrad::GpuBackend>;

public:
    // batch finestre di frames campioni d'uscita (l'ingresso di ognuna ha ReceptiveField campioni in più)
    GpuA2(gpugrad::GpuDevice& device, size_t batch, size_t frames, float headScale, bool half = false) :
        batch(batch),
        frames(frames),
        count(WeightCount()),
        context(device, batch, 2 * count + 4096, ArenaFloats(batch, frames + ReceptiveField))
    {
        model.SetHeadScale(headScale);
        context.SetHalfMemory(half);    // attivazioni e gradienti di strato a 16 bit
        model.SetTrainingContext(&context);

        if (model.GetReceptiveField() != ReceptiveField)
            throw std::runtime_error("campo ricettivo inatteso");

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

    // dopo Forward(). outputGradient: batch * frames; gradient: NumWeights(), sommato sul batch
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

    // Dati tenuti sulla GPU (ingressi e bersagli in un blocco solo). Una finestra è data dalla posizione del suo primo
    // campione d'ingresso (frames + ReceptiveField campioni); il bersaglio sono i frames campioni che cominciano
    // targetShift più avanti, uguale per tutto il batch. In fondo devono restare frames + ReceptiveField campioni liberi.
    void SetData(const float* values, size_t numSamples)
    {
        keys.clear();
        context.CreateData(numSamples);
        context.UploadData(0, values, numSamples);
    }

    // Un passo intero in un solo invio: avanti, mseScale * MSE + mrstftWeight * MRSTFT (come in ParaNAM: convergenza
    // spettrale + log-magnitudine su tutto il batch), indietro. gradient come quello di Backward().
    // slot: una registrazione tenuta da parte per ogni valore (una per cattura), rifatta solo se cambiano le costanti
    void Step(std::span<const float> weights, const size_t* starts, uint32_t targetShift, double mseScale, double mrstftWeight,
        std::span<float> gradient, size_t slot = 0, double emphScale = 0, double pre = 0)
    {
        using Clock = std::chrono::steady_clock;
        auto micro = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); };
        const Clock::time_point start = Clock::now();

        SetWeights(weights);
        context.ZeroGradients();
        SetOffsets(starts);
        Require(total == 0, "con il batch diviso si usano StepStart, StepMiddle, StepEnd");

        // Lo slot 0 del contesto resta a Forward(), Backward() e agli altri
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

    // Il batch diviso tra piu' dispositivi: questo ne fa una parte di `whole` finestre in tutto
    void SetSplit(size_t whole) { total = whole; keys.clear(); }

    // Fase 1 (invia e non aspetta): avanti, MSE/ESR, spettri e norme di questa parte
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

    // Aspetta la fase 1 e da' le norme di questa parte (6 numeri: due per risoluzione)
    void StepNorms(float* norms)
    {
        context.Finish();
        mrStft->GetNorms(norms);
    }

    // Fase 2 (invia e non aspetta), con le norme di tutto il batch: gradiente spettrale e passo indietro
    void StepMiddle(const float* norms)
    {
        context.SelectRecording(2 * current.slot + 2);
        mrStft->SetNorms(norms);

        // la registrazione della fase 2 vale finche' vale quella della fase 1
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

    // La sola uscita, per la validazione. outputs: batch * frames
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

    // Solo la MRSTFT, per il confronto col motore di ParaNAM: gradiente rispetto all'uscita di pred. pred e gradient:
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
    std::vector<Key> keys;    // costanti registrate in ogni slot

    // MSE (o ESR) mediata sul batch intero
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
        else    // ESR: in piu' l'errore con la pre-enfasi, mediato sui frames - 1 campioni di ogni finestra
        {
            struct
            {
                decltype(mse) base;
                float emphScale, pre;
            } esr = { mse, (float)(2.0 * emphScale / ((double)(frames - 1) * whole)), (float)pre };
            context.Dispatch("waveform_loss", {}, esr, gpugrad::NumGroups(frames), (uint32_t)batch);
        }
    }

    size_t total = 0;    // 0: il batch e' tutto qui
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

    // Gli ingressi del batch dai dati e il passaggio in avanti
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

    // Come MakeA2GpuTrainer di nam-cpu-trainer, più i buffer propri e i parziali dei gradienti dei pesi
    static size_t ArenaFloats(size_t batch, size_t windowSamples)
    {
        const size_t perWindow = ((3 * 23) + 8) * Channels * (windowSamples + 16) + 4 * (windowSamples + 16);
        return perWindow * batch + gpugrad::MaxWeightGradientFloats(batch, windowSamples, WeightCount())
            + gpugrad::GpuMrStftLoss::ArenaFloats(batch, windowSamples - ReceptiveField, true);
    }

    // L'ordine dei pesi nella memoria della GPU non è quello del .nam: si scrivono gli indici come pesi e si guarda
    // dove sono finiti (13 mila, esatti in float). I gradienti hanno la stessa disposizione dei pesi.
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
            throw std::runtime_error("blocchi dei gradienti diversi dai pesi");
    }

    void SetWeights(std::span<const float> weights)
    {
        if (weights.size() != count)
            throw std::runtime_error("numero di pesi sbagliato");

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
