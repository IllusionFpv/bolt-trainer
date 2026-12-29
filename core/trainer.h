// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// One training: the step (hypernetwork, GPU, Adam), the validation, the checkpoint and the best model. The epochs, the screen and
// the commands are of whoever uses it (cli/bolt.cpp).
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "bolt_job.h"
#include "cpu_a2.h"
#include "export.h"
#include "gpu_a2.h"
#include "job.h"
#include "mac_driver.h"
#include "modules.h"
#include "optimizer.h"
#include "selection.h"

namespace pnam
{
// All the captures in a single block: each input file once, then the targets
struct Data
{
    Vector values;
    std::vector<uint32_t> inputs, targets;    // start of each capture in the block

    // withTargets: false if only their ESR is measured, as that is done on the processor
    void Add(const std::vector<Capture>& captures, std::map<std::pair<std::string, size_t>, std::vector<uint32_t>>& seen, bool withTargets = true)
    {
        for (const Capture& capture : captures)
        {
            // Same file and same length: it is the same input if the samples match
            auto& candidates = seen[{ capture.inputPath.string(), capture.input.size() }];
            uint32_t at = UINT32_MAX;
            for (uint32_t c : candidates)
                if (std::equal(capture.input.begin(), capture.input.end(), values.begin() + c))
                    at = c;
            if (at == UINT32_MAX)
            {
                at = (uint32_t)values.size();
                values.insert(values.end(), capture.input.begin(), capture.input.end());
                candidates.push_back(at);
            }
            inputs.push_back(at);
            targets.push_back((uint32_t)values.size());
            if (withTargets)
                values.insert(values.end(), capture.target.begin(), capture.target.end());
        }
    }
};

struct Window
{
    size_t capture, position;
};

// There is no graphics card that can train
struct NoGpu : std::runtime_error
{
    using std::runtime_error::runtime_error;
};

inline std::unique_ptr<gpugrad::GpuDevice> OpenGpu()
{
    try
    {
        ChooseMacDriver();
        return std::make_unique<gpugrad::GpuDevice>();
    }
    catch (const std::exception& e)
    {
        throw NoGpu(std::string("no graphics card can be used: ") + e.what() + ". With --device cpu the processor trains, much slower");
    }
}

class Trainer
{
public:
    // gpus: "cpu" = the processor instead of the graphics card; "2" = batch split across two GPUs; "test" = the same GPU opened twice (a check). Without a stimulus (bolt bench) it
    // cannot write a model, and prints nothing
    Trainer(Job& job, const fs::path& stimulusPath, const std::string& gpus) :
        job(job), stimulus(stimulusPath.empty() ? Vector() : ReadWav(stimulusPath, job.sampleRate)), losses(LossModules(job)),
        gpu(gpus == "cpu" ? nullptr : OpenGpu())
    {
        const bool quiet = stimulusPath.empty();
        if (!losses.empty())
            medianPower = MedianPower(job.train);
        std::map<std::pair<std::string, size_t>, std::vector<uint32_t>> seen;
        data.Add(job.train, seen);
        data.Add(job.validation, seen);
        data.Add(job.trainCheck, seen, false);
        data.values.resize(data.values.size() + job.frames + Context());    // tail for the last windows

        if (!gpu)
        {
            if (job.half && !quiet)
                std::printf("16-bit is only for graphics cards: training at 32 bits\n");
            job.half = false;
            cpu = std::make_unique<CpuNetworks>(job.active, job.batch, job.frames, job.headScale, job.spectralConvergence, data.values.data());
            cpu->SetSpectralFloor(job.spectralFloor);
            cpu->SetWaveform(!WaveformModule(job));
            cpu->SetFastTanh(job.fastTanh);
            cpu->SetFilter(job.filter.get());
            AddLosses(*cpu);
            if (!quiet)
                std::printf("Training on the processor, %zu threads\n", cpu->Threads());
            if (!quiet && (!job.active[0] || !job.active[1]))
                std::printf("Training only %s\n", job.active[1] ? "Full" : "Lite");
            return;
        }
        gpugrad::GpuDevice& device = *gpu;

        if (!quiet)
            std::printf("Data on the GPU: %.0f MB per network\n", data.values.size() * sizeof(float) / 1e6);
        if (job.half && !quiet)
            std::printf("fp16 activations, bf16 layer gradients\n");
        if (gpus == "2" || gpus == "test")
        {
            if (job.batch % 2)
                throw std::runtime_error("with two GPUs the batch must be even");
            second = std::make_unique<gpugrad::GpuDevice>(false, false, gpus == "2" ? 1 : 0);
            if (!quiet)
                std::printf("Batch split: %s + %s\n", device.GetName().c_str(), second->GetName().c_str());
        }
        if (!quiet && (!job.active[0] || !job.active[1]))
            std::printf("Training only %s\n", job.active[1] ? "Full" : "Lite");
        // Lite and Full together, if the GPU can keep them in one buffer; otherwise, or alone, each one on its own
        if (job.active[0] && job.active[1] && !second && GpuPair<3, 8>::Fits(device, job.batch, job.frames, job.filter.get()))
        {
            both = std::make_unique<GpuPair<3, 8>>(device, job.batch, job.frames, job.headScale[0], job.headScale[1], job.half, job.fastTanh, job.filter.get());
            SetLoss(both->GetFirst());
            SetLoss(both->GetSecond());
            AddLosses(*both);
            both->SetData(data.values.data(), data.values.size());
            return;
        }
        if (job.active[0])
        {
            lite = std::make_unique<GpuA2<3>>(device, job.batch, job.frames, job.headScale[0], job.half, nullptr, job.fastTanh, job.filter.get());
            SetLoss(*lite);
            AddLosses(*lite);
            lite->SetData(data.values.data(), data.values.size());
        }
        if (job.active[1])
        {
            full = std::make_unique<GpuA2<8>>(device, job.batch, job.frames, job.headScale[1], job.half, nullptr, job.fastTanh, job.filter.get());
            SetLoss(*full);
            AddLosses(*full);
            full->SetData(data.values.data(), data.values.size());
        }
        if (second)
        {
            auto part = [&](auto& pair, gpugrad::GpuDevice& on, float headScale)
                {
                    using A2 = typename std::decay_t<decltype(pair)>::element_type;
                    pair = std::make_unique<A2>(on, job.batch / 2, job.frames, headScale, job.half, nullptr, job.fastTanh, job.filter.get());
                    SetLoss(*pair);
                    AddLosses(*pair);
                    pair->SetData(data.values.data(), data.values.size());
                    pair->SetSplit(job.batch);
                };
            if (job.active[0])
            {
                part(liteParts[0], device, job.headScale[0]);
                part(liteParts[1], *second, job.headScale[0]);
            }
            if (job.active[1])
            {
                part(fullParts[0], device, job.headScale[1]);
                part(fullParts[1], *second, job.headScale[1]);
            }
        }
    }

    // The samples of the input before the first one of the output
    size_t Context() const { return ReceptiveField + job.filterContext; }

    // One update on a batch of windows from a single capture. gradients, if given, receives those of the parameters.
    void Step(const Window* windows, Vector* gradients = nullptr, bool apply = true)
    {
        const size_t c = windows[0].capture;
        const Capture& capture = job.train[c];
        std::vector<size_t> starts(job.batch);
        for (size_t w = 0; w < job.batch; w++)
            starts[w] = data.inputs[c] + windows[w].position;
        // target = input + shift (32-bit arithmetic, as in the shaders)
        const uint32_t shift = data.targets[c] - data.inputs[c] + (uint32_t)Context();

        if (!losses.empty())
        {
            targets.resize(job.batch);
            for (size_t w = 0; w < job.batch; w++)
                targets[w] = capture.target.data() + windows[w].position + Context();
            for (size_t m = 0; m < losses.size(); m++)
                losses[m]->Prepare({ targets, job.frames, capture.synthetic, capture.mseScale, job.muteWeight.value_or(1), medianPower }, lossTables[m]);
        }

        std::vector<Vector*> params;
        std::vector<std::vector<Vector>> perBranch(2);
        std::vector<const Vector*> grads;
        std::vector<double> rates;
        const double audio = job.audioRate * std::pow(job.audioGamma, std::floor((double)(job.audioByEpoch ? epoch : updates) / job.audioStepSize));
        const double hyper = job.hyperRate * std::pow(job.hyperGamma, std::floor((double)(job.hyperByEpoch ? epoch : updates) / job.hyperStepSize));

        const double spectral = capture.synthetic ? 0.0 : job.mrstftWeight * capture.spectralScale;
        const Vector* weights[2] = {};
        Vector gradient[2];
        const auto t0 = std::chrono::steady_clock::now();
        if (job.conditioner)
            job.conditioner->Forward(capture.controls, conditioned);
        for (size_t side = 0; side < 2; side++)
            if (job.active[side])
            {
                weights[side] = job.conditioner ? &conditioned[side] : &job.branches[side].Forward(capture.controls);
                gradient[side].resize(weights[side]->size());
            }
        conditioner += Micro(t0);

        if (cpu)
            cpu->Step(weights, starts.data(), { capture.mseScale, spectral, capture.emphScale, job.preEmphasis, shift }, lossTables, gradient);
        else if (both)
        {
            both->SetLossTables(lossTables);
            both->Step(*weights[0], *weights[1], starts.data(), { capture.mseScale, spectral, capture.emphScale, job.preEmphasis, shift },
                gradient[0], gradient[1], c);
        }
        else
        {
            auto step = [&](size_t side, auto& network, auto& parts)
                {
                    if (!job.active[side])
                        return;
                    if (second)
                        Split(parts, network->times, *weights[side], starts, shift, capture, spectral, gradient[side], c);
                    else
                    {
                        network->SetLossTables(lossTables);
                        network->Step(*weights[side], starts.data(), shift, capture.mseScale, spectral, gradient[side], c, capture.emphScale, job.preEmphasis);
                    }
                };
            step(0, lite, liteParts);
            step(1, full, fullParts);
        }

        for (size_t side = 0; side < 2; side++)
        {
            if (!job.active[side])
                continue;
            Branch& branch = job.branches[side];
            const auto t2 = std::chrono::steady_clock::now();
            if (job.lossFactor != 1)
                for (float& g : gradient[side])
                    g *= (float)job.lossFactor;
            if (job.conditioner)
                continue;
            perBranch[side] = branch.Backward(gradient[side]);
            conditioner += Micro(t2);
            for (size_t i = 0; i < branch.params.size(); i++)
            {
                params.push_back(&branch.params[i]);
                grads.push_back(&perBranch[side][i]);
                rates.push_back(i == 0 ? audio : hyper);
            }
        }

        std::vector<Vector> shared;
        if (job.conditioner)
        {
            const auto t2 = std::chrono::steady_clock::now();
            shared = job.conditioner->Backward(capture.controls, gradient);
            conditioner += Micro(t2);
            std::vector<modules::ConditionerParameter>& own = job.conditioner->params;
            bool match = shared.size() == own.size();
            for (size_t i = 0; match && i < own.size(); i++)
            {
                match = shared[i].size() == own[i].values.size();
                params.push_back(&own[i].values);
                grads.push_back(&shared[i]);
                rates.push_back(own[i].network ? audio : hyper);
            }
            Require(match, "the module in place of the hypernetwork gives a gradient of another size than its parameters");
        }

        if (gradients)
            for (const Vector* g : grads)
                gradients->insert(gradients->end(), g->begin(), g->end());

        const auto t1 = std::chrono::steady_clock::now();
        if (!apply)
            return;
        // Weights that do not affect the output stay still: zero gradient before, value put back after (decay)
        std::vector<float> kept;
        for (size_t side = 0; side < 2; side++)
            for (const auto& [from, to] : job.inactive[side])
            {
                if (!job.active[side])
                    continue;
                std::fill(perBranch[side][0].begin() + from, perBranch[side][0].begin() + to, 0.0f);
                kept.insert(kept.end(), job.branches[side].params[0].begin() + from, job.branches[side].params[0].begin() + to);
            }
        constexpr size_t Hopeless = 50;    // steps skipped in a row
        if (adam.Update(params, grads, rates, job.decay, job.clip, job.adamW))
            skippedInARow = 0;
        else
        {
            skipped++;
            Require(++skippedInARow < Hopeless, std::to_string(Hopeless) + " steps in a row without a valid gradient: the training has diverged. "
                "The checkpoint of the last finished epoch and the best model are kept; try a lower learning rate, or check the WAVs");
        }
        auto value = kept.begin();
        for (size_t side = 0; side < 2; side++)
            for (const auto& [from, to] : job.inactive[side])
            {
                if (!job.active[side])
                    continue;
                std::copy_n(value, to - from, job.branches[side].params[0].begin() + from);
                value += to - from;
            }
        optimizer += Micro(t1);
        updates++;
    }

    // Mean ESR of the validations, [Lite, Full]; only = a single network
    std::pair<double, double> Validate(size_t only = 2) { return MeanEsr(job.validation, job.train.size(), only); }

    // The same on the end of the training captures
    std::pair<double, double> TrainEsr(size_t only = 2) { return MeanEsr(job.trainCheck, job.train.size() + job.validation.size(), only); }

    bool TrainEsrDue(size_t done, size_t epochs) const
    {
        return !job.trainCheck.empty() && (done == 1 || done >= epochs || done % job.trainCheckEvery == 0);
    }

    // The weights of a width at these controls; good until the next call
    const Vector& Weights(size_t side, const Vector& controls)
    {
        if (!job.conditioner)
            return job.branches[side].Forward(controls);
        job.conditioner->Forward(controls, conditioned);
        return conditioned[side];
    }

    // offset: where the captures start among those of the data
    std::pair<double, double> MeanEsr(const std::vector<Capture>& captures, size_t offset, size_t only)
    {
        double sum[2] = { 0, 0 };
        size_t count = 0;

        for (size_t v = 0; v < captures.size(); v++)
        {
            const Capture& capture = captures[v];
            const size_t c = offset + v, length = capture.target.size() - Context();
            double energy = 0;
            for (size_t i = Context(); i < capture.target.size(); i++)
                energy += (double)capture.target[i] * capture.target[i];
            if (energy == 0)
                continue;
            count++;

            for (size_t side = 0; side < 2; side++)
            {
                if (!job.active[side] || (only < 2 && side != only))
                    continue;
                const Vector& weights = Weights(side, capture.controls);
                Vector outputs(job.batch * job.frames);
                std::vector<size_t> starts(job.batch);
                double error = 0;

                for (size_t first = 0; first < length; first += job.batch * job.frames)
                {
                    // windows past the end repeat the last one and are not counted
                    for (size_t w = 0; w < job.batch; w++)
                        starts[w] = data.inputs[c] + std::min(first + w * job.frames, (length - 1) / job.frames * job.frames);
                    Side(side).Predict(weights, starts.data(), outputs.data());

                    for (size_t i = 0; i < job.batch * job.frames && first + i < length; i++)
                    {
                        const double d = (double)outputs[i] - capture.target[Context() + first + i];
                        error += d * d;
                    }
                }
                sum[side] += error / energy;
            }
        }
        return { sum[0] / count, sum[1] / count };
    }

    // Output of a branch at the given controls for any input
    Vector Render(size_t side, const Vector& weights, const Vector& x)
    {
        const size_t rf = Context(), window = job.frames + rf;
        Vector padded(rf + x.size() + job.batch * job.frames, 0.0f), inputs(job.batch * window), outputs(job.batch * job.frames), result(x.size());
        std::copy(x.begin(), x.end(), padded.begin() + rf);

        for (size_t first = 0; first < x.size(); first += job.batch * job.frames)
        {
            for (size_t w = 0; w < job.batch; w++)
            {
                const size_t at = std::min(first + w * job.frames, x.size());
                std::copy_n(padded.begin() + at, window, inputs.begin() + w * window);
            }
            Side(side).Forward(weights, inputs.data(), outputs.data());
            std::copy_n(outputs.begin(), std::min(outputs.size(), x.size() - first), result.begin() + first);
        }
        return result;
    }

    // Loudness and gain of a branch at its default controls
    Level Measure(size_t side, const Vector& weights)
    {
        return pnam::Measure(stimulus, [&](const Vector& x)
            {
                Vector y = Render(side, weights, x);
                for (float& value : y)
                    value = (float)(value / job.normalization);    // static: level of the capture
                return y;
            });
    }

    void SaveCheckpoint(const fs::path& path) const
    {
        Writer out;
        out.Value(CheckpointV2);
        out.Value(job.signature);
        out.Value(job.validationSignature);
        out.Value((uint64_t)epoch);
        out.Value((uint64_t)updates);
        out.Value((uint64_t)adam.step);
        if (job.conditioner)
            for (const modules::ConditionerParameter& p : job.conditioner->params)
                out.Floats(p.values);
        for (size_t side = 0; side < 2; side++)
        {
            for (const Vector& p : job.branches[side].params)
                out.Floats(p);
            out.Value(best[side].esr);
            out.Value(best[side].epoch);
            out.Value(best[side].level);
            out.Floats(best[side].chunk);
        }
        for (const auto& [m, v] : adam.moments)
        {
            out.Floats(m);
            out.Floats(v);
        }
        if (!job.trainCheck.empty())
        {
            out.Value(CheckpointTrainEsr);
            out.Value((uint64_t)job.selection);
            out.Value(job.selectionAlpha);
            for (size_t side = 0; side < 2; side++)
            {
                out.Value(best[side].train);
                out.Value(lowest[side]);
                out.Value((uint64_t)candidates[side].size());
                for (const Best& c : candidates[side])
                {
                    out.Value(c.esr);
                    out.Value(c.train);
                    out.Value(c.epoch);
                    out.Value(c.level);
                    out.Floats(c.chunk);
                }
            }
        }
        WriteAtomic(path, out.bytes);
    }

    // false: the validations are not the checkpoint's, so its best ESR cannot be compared with the new ones
    bool LoadCheckpoint(const fs::path& path)
    {
        Reader in;
        std::ifstream file(path, std::ios::binary);
        in.bytes.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());

        uint64_t done = 0, applied = 0, steps = 0;
        const auto [network, validation] = in.Header();
        if (network && job.signature && network != job.signature)
            throw JobError({ "checkpoint of another network, " + std::string(job.isStatic ? "or of another capture" : "or of other controls") + " (" + Utf8(path) + ")" });
        in.Value(done);
        in.Value(applied);
        in.Value(steps);
        std::vector<size_t> sizes;
        if (job.conditioner)
            for (modules::ConditionerParameter& p : job.conditioner->params)
            {
                in.Floats(p.values, p.values.size());
                sizes.push_back(p.values.size());
            }
        for (size_t side = 0; side < 2; side++)
        {
            for (Vector& p : job.branches[side].params)
            {
                in.Floats(p, p.size());
                if (job.active[side])    // Adam only holds the weights that are trained
                    sizes.push_back(p.size());
            }
            in.Value(best[side].esr);
            in.Value(best[side].epoch);
            in.Value(best[side].level);
            in.Floats(best[side].chunk);
        }
        adam.moments.clear();
        for (size_t size : sizes)
        {
            std::pair<Vector, Vector> moment;
            in.Floats(moment.first, size);
            in.Floats(moment.second, size);
            adam.moments.push_back(std::move(moment));
        }
        Selection method = Selection::Validation;    // of the checkpoints without the last part
        double alpha = job.selectionAlpha;
        for (size_t side = 0; side < 2; side++)
            lowest[side] = best[side].esr;
        if (in.at < in.bytes.size())
        {
            uint64_t mark = 0, chosen = 0;
            in.Value(mark);
            Require(mark == CheckpointTrainEsr, "checkpoint in another format");
            in.Value(chosen);
            in.Value(alpha);
            method = (Selection)chosen;
            for (size_t side = 0; side < 2; side++)
            {
                uint64_t count = 0;
                in.Value(best[side].train);
                in.Value(lowest[side]);
                in.Value(count);
                candidates[side].clear();
                for (uint64_t i = 0; i < count; i++)
                {
                    Best& c = candidates[side].emplace_back();
                    in.Value(c.esr);
                    in.Value(c.train);
                    in.Value(c.epoch);
                    in.Value(c.level);
                    in.Floats(c.chunk, best[side].chunk.size());
                }
            }
        }
        if (method != job.selection || (method == Selection::Combined && alpha != job.selectionAlpha))
            throw JobError({ "checkpoint of a training that chooses the best model in another way (checkpoint_method or checkpoint_alpha changed): " + Utf8(path) });
        epoch = done;
        updates = applied;
        adam.step = steps;
        return !validation || !job.validationSignature || validation == job.validationSignature;
    }

    // The ESR of the best model on the current validations
    void MeasureBest()
    {
        for (size_t side = 0; side < 2; side++)
        {
            if (!job.active[side] || !best[side].epoch)
                continue;
            best[side].esr = lowest[side] = OfBest(side, [&] { return Validate(side); });
        }
    }

    // The ESR on the training captures of the widths of the model that do not have it: the epoch they come from was not measured.
    // Which ones got it: [Lite, Full]
    std::pair<bool, bool> CompleteTrainEsr()
    {
        bool found[2] = {};
        for (size_t side = 0; side < 2; side++)
            if (job.active[side] && best[side].epoch && !job.trainCheck.empty() && !std::isfinite(best[side].train))
            {
                best[side].train = OfBest(side, [&] { return TrainEsr(side); });
                found[side] = std::isfinite(best[side].train);
            }
        return { found[0], found[1] };
    }

    // measure() with the weights of the best model of a width, which then goes back to those of the training
    template <typename Measured>
    double OfBest(size_t side, const Measured& measure)
    {
        if (job.conditioner)
        {
            const std::shared_ptr<modules::ConditionerModule> current = std::exchange(job.conditioner, JobConditioner(job, &best[0].chunk, &best[1].chunk));
            const auto [lite, full] = measure();
            job.conditioner = current;
            return side ? full : lite;
        }
        const std::vector<Vector> params = job.branches[side].params;
        float headScale = 0;
        Unpack(best[side].chunk, job.branches[side], headScale);
        const auto [lite, full] = measure();
        job.branches[side].params = params;
        return side ? full : lite;
    }

    void WriteModel(const fs::path& path) const
    {
        WriteAtomic(path, BuildPnam(job, best, { { "backend", "Bolt (" + DeviceName() + ")" },
            { "bolt_version", BOLT_VERSION }, { "uniform_weights", Uniform() } }));
    }

    // Keeps the weights of the widths that improved and rewrites the .pnam. train: the ESR on the training captures, NAN if not measured
    bool Keep(const double (&esr)[2], const double (&train)[2], const fs::path& pnamPath)
    {
        bool changed = false;
        const Vector nominal = NominalControls(job.payload.at("config").value("params", Json::array()));

        for (size_t side = 0; side < 2; side++)
            if (job.active[side] && esr[side] < lowest[side])
                lowest[side] = esr[side];
        for (size_t side = 0; side < 2 && !job.conditioner; side++)
        {
            if (!job.active[side])
                continue;
            Branch& branch = job.branches[side];
            if (job.selection == Selection::Validation)
            {
                if (!(esr[side] < best[side].esr))
                    continue;
                best[side] = { esr[side], epoch, Chunk(branch, job.headScale[side]), Measure(side, branch.Forward(nominal)), train[side] };
                changed = true;
                continue;
            }
            if (!std::isfinite(esr[side]) || !std::isfinite(train[side])
                || !AddCandidate(candidates[side], { esr[side], epoch, Chunk(branch, job.headScale[side]), {}, train[side] }, job.selection, job.selectionAlpha))
                continue;
            for (Best& c : candidates[side])
                if (c.epoch == epoch)
                    c.level = Measure(side, branch.Forward(nominal));
            const Best& chosen = Select(candidates[side], job.selection, job.selectionAlpha);
            if (chosen.epoch == best[side].epoch)
                continue;
            best[side] = chosen;
            changed = true;
        }
        if (job.conditioner)
            changed = KeepTogether(esr, train, nominal);
        if (changed && (!job.active[0] || best[0].epoch) && (!job.active[1] || best[1].epoch))
            WriteModel(pnamPath);
        return changed;
    }

    // With a module in place of the hypernetwork the two widths share its parameters: both are of the same epoch, chosen on the Full (on the
    // Lite if it is the only one). The other width is kept even if it is not trained: the module is made again from both
    bool KeepTogether(const double (&esr)[2], const double (&train)[2], const Vector& nominal)
    {
        const size_t main = job.active[1] ? 1 : 0, other = 1 - main;
        auto now = [&](size_t side) -> Best
            { return { esr[side], epoch, job.conditioner->Export(side, job.headScale[side]), {}, train[side] }; };
        auto measure = [&](size_t side, Best& of) { if (job.active[side]) of.level = Measure(side, Weights(side, nominal)); };
        if (job.selection == Selection::Validation)
        {
            if (!(esr[main] < best[main].esr))
                return false;
            for (size_t side = 0; side < 2; side++)
                measure(side, best[side] = now(side));
            return true;
        }
        if (!std::isfinite(esr[main]) || !std::isfinite(train[main])
            || !AddCandidate(candidates[main], now(main), job.selection, job.selectionAlpha))
            return false;
        candidates[other].push_back(now(other));
        std::erase_if(candidates[other], [&](const Best& c)
            { return std::none_of(candidates[main].begin(), candidates[main].end(), [&](const Best& kept) { return kept.epoch == c.epoch; }); });
        for (size_t side = 0; side < 2; side++)
            for (Best& c : candidates[side])
                if (c.epoch == epoch)
                    measure(side, c);
        const uint64_t chosen = Select(candidates[main], job.selection, job.selectionAlpha).epoch;
        if (chosen == best[main].epoch)
            return false;
        for (size_t side = 0; side < 2; side++)
            best[side] = *std::find_if(candidates[side].begin(), candidates[side].end(), [&](const Best& c) { return c.epoch == chosen; });
        return true;
    }

    bool OnCpu() const { return !gpu; }
    std::string DeviceName() const { return gpu ? gpu->GetName() : CpuName(); }
    bool Uniform() const { return gpu && UniformWeights(*gpu); }

protected:
    Job& job;
    Data data;
    std::vector<std::unique_ptr<modules::LossModule>> losses;    // used by the networks: declared before them
    std::vector<std::vector<float>> lossTables;                  // their numbers for this step
    double medianPower = 0;                                      // only computed for the modules
    std::unique_ptr<gpugrad::GpuDevice> gpu, second;             // none: on the processor
    std::vector<const float*> targets;                           // the windows of this step

    template <typename Network>
    void SetLoss(Network& network)
    {
        network.SetSpectralConvergence(job.spectralConvergence);
        network.SetSpectralFloor(job.spectralFloor);
        network.SetWaveform(!WaveformModule(job));
    }

    // Of the training captures that are not synthetic, for the modules
    static double MedianPower(const std::vector<Capture>& captures)
    {
        std::vector<double> powers;
        for (const Capture& capture : captures)
        {
            double sum = 0;
            for (const float v : capture.target)
                sum += (double)v * v;
            if (!capture.synthetic && sum > 0)
                powers.push_back(sum / (double)capture.target.size());
        }
        std::sort(powers.begin(), powers.end());
        return powers.empty() ? 0 : (powers[(powers.size() - 1) / 2] + powers[powers.size() / 2]) / 2;
    }

    template <typename Network>
    void AddLosses(Network& network)
    {
        lossTables.clear();
        for (const auto& module : losses)
        {
            network.AddLoss(*module);
            lossTables.emplace_back(job.batch * module->WordsPerWindow());
        }
    }

    Network& Side(size_t side)
    {
        if (cpu)
            return cpu->Get(side);
        if (both)
            return side ? (Network&)both->GetSecond() : both->GetFirst();
        return side ? (Network&)*full : *lite;
    }

    std::unique_ptr<CpuNetworks> cpu;
    std::unique_ptr<GpuPair<3, 8>> both;    // or lite and full
    std::unique_ptr<GpuA2<3>> lite;
    std::unique_ptr<GpuA2<8>> full;
    std::unique_ptr<GpuA2<3>> liteParts[2];
    std::unique_ptr<GpuA2<8>> fullParts[2];
    Adam adam;
    size_t updates = 0, epoch = 0;
    size_t skipped = 0, skippedInARow = 0;    // steps whose gradient was not made of finite numbers (in this run)
    Best best[2];
    std::vector<Best> candidates[2];               // only when the selection is not Validation: best is one of them
    double lowest[2] = { INFINITY, INFINITY };     // ESR of the validations, whatever epoch was chosen
    Vector stimulus;
    double conditioner = 0, optimizer = 0;
    Vector conditioned[2];    // the weights that the module gave

    // The step with the batch split: the two halves start together, exchange the norms of the spectral convergence, and the
    // gradients are summed
    template <typename Pair>
    void Split(Pair& pair, StepTimes& times, const Vector& weights, const std::vector<size_t>& starts, uint32_t shift,
        const Capture& capture, double spectral, Vector& gradient, size_t slot)
    {
        const auto begin = std::chrono::steady_clock::now();
        for (size_t p = 0; p < 2; p++)
        {
            pair[p]->SetLossTables(lossTables, p * (job.batch / 2));
            pair[p]->StepStart(weights, starts.data() + p * (job.batch / 2), shift, capture.mseScale, spectral, slot,
                capture.emphScale, job.preEmphasis);
        }
        float norms[2][6], whole[6];
        for (size_t p = 0; p < 2; p++)
            pair[p]->StepNorms(norms[p]);
        for (size_t i = 0; i < 6; i++)
            whole[i] = std::sqrt(norms[0][i] * norms[0][i] + norms[1][i] * norms[1][i]);
        for (size_t p = 0; p < 2; p++)
            pair[p]->StepMiddle(whole);
        Vector other(gradient.size());
        pair[0]->StepEnd(gradient);
        pair[1]->StepEnd(other);
        for (size_t i = 0; i < gradient.size(); i++)
            gradient[i] += other[i];
        times.submit += Micro(begin);
    }

    static double Micro(std::chrono::steady_clock::time_point from)
    {
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - from).count();
    }
};
}
