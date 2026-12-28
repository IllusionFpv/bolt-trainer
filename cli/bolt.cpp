// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// bolt train JOB [--data DIR] [--epochs N] [--gpus 1|2]
//       trains the job (job.json, docs/job.md). Writes next to it: model.pnam (the best one) and checkpoint.bin (at the
//       end of each epoch); if the checkpoint is already there, resumes from it. Progress in progress.json; command.json
//       {"action": "pause"|"stop"} stops it (control.h)
// bolt train INPUT.wav CAPTURE.wav [...]  the same from two WAVs: a static model, in a folder named after the capture (new_job.h)
// bolt new FOLDER [--name NAME] [--epochs N] [--delay SAMPLES] [--skip-start SECONDS] [--full-only] [--16bit] [--set NAME=VALUE ...] [--force]
//       writes job.json for a folder of captures, or for a ParaNAM Trainer project or dataset (new_job.h). --set: a value of the
//       recipe, by its name in "training" (--set seed=1 --set loss.spectral_weight=0.001)
// bolt check JOB [--data DIR] [--json]    can the job be trained? All the problems found; does not use the GPU
// bolt watch JOB                          follows a running training, also one of another process
// bolt eval MODEL.pnam DATA [--csv FILE] [--size full|lite] [--all] [--data DIR] [--threads N]
//       how close the model is to each validation (--all: to the training captures too). DATA is a job.json or ParaNAM's
//       data.json, or their folder; does not use the GPU (eval.h)
// bolt stability MODEL.pnam [--input WAV] [--json FILE] [--threads N]
//       does the model blow up on loud or unusual signals? Many positions of the controls; does not use the GPU (stability.h)
// bolt hypernetwork MODEL.pnam DATA [--points N] [--json FILE]
//       how much of its hypernetwork the model uses. DATA as for bolt eval: only the training positions are read (inspect.h)
// bolt loudness MODEL.pnam [MODEL.pnam ...] [--out DIR]
//       loudness and gain measured again; --out: writes copies of the models with the new numbers
// bolt bench [--gpus 1|2] [--seconds N] [--json]    how fast this card trains: needs no job
// bolt help recipe    the names and the values of --set
// bolt --version
// Exit code: 0 finished, paused or stopped; 1 error; 2 wrong command; 3 invalid job.
//
// JOB is the folder (or the job.json file). It can also be a ParaNAM Trainer job (spec.json + fast-cpu-template.json): then
// the files are still member-0/model_parametric.pnam, pnam-resume.bin and resume-0.json. The command can be left out:
// bolt JOB is bolt train JOB. For testing, after JOB:
//   --check DIR      runs the steps in DIR/batches.txt and writes grad1.f32 and params.f32 (tests/compare_train.py)
//   --measure FILE   loudness and gain of a .pnam of the same job (tests/compare_export.py)
//   --order FILE     batches chosen by a file, one per line
//   --model FILE     writes the model with its initial weights and tensor shapes, without a GPU (tests/check_job.py)
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "bolt_job.h"
#include "control.h"
#include "eval.h"
#include "export.h"
#include "gpu_a2.h"
#include "inspect.h"
#include "job.h"
#include "lock.h"
#include "new_job.h"
#include "wave.h"
#include "screen.h"
#include "stability.h"

using pnam::Vector;

namespace
{
// All the captures in a single block: each input file once, then the targets
struct Data
{
    Vector values;
    std::vector<uint32_t> inputs, targets;    // start of each capture in the block

    void Add(const std::vector<pnam::Capture>& captures, std::map<std::pair<std::string, size_t>, std::vector<uint32_t>>& seen)
    {
        for (const pnam::Capture& capture : captures)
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
            values.insert(values.end(), capture.target.begin(), capture.target.end());
        }
    }
};

struct Window
{
    size_t capture, position;
};

// The network for the views of the screen: Full, or Lite if it is the only one trained
void Picture(pnam::Screen& screen, pnam::Job& job)
{
    const size_t side = job.active[1] ? 1 : 0, channels = side ? 8 : 3;
    pnam::Branch& branch = job.branches[side];
    static const int kernels[] = { 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 15, 15, 6, 6, 6, 6, 6, 6, 6 };
    static const int dilations[] = { 1, 3, 7, 17, 41, 101, 239, 1, 3, 7, 17, 41, 101, 239, 1, 13, 1, 3, 7, 17, 41, 101, 239 };
    pnam::Screen::Net& net = screen.net;
    net.name = side ? "Full" : "Lite";

    // .nam order: rechannel, then for each layer convolution, condition input and 1x1, then the head
    size_t at = channels;
    for (size_t l = 0; l < 23; l++)
    {
        const size_t size = channels * channels * kernels[l] + channels + channels + channels * channels + channels;
        net.layers.push_back({ at, at + size });
        net.dilations.push_back(dilations[l]);
        at += size;
    }
    if (at + channels * 16 + 1 != branch.params[0].size())
    {
        net.layers.clear(), net.dilations.clear();
        return;    // a network of another shape: no views
    }
    // input and output of the data have different full scales (dBu): bring them to the same volts
    double volts = 1;
    if (job.metadata.contains("input_level_dbu") && job.metadata.contains("output_level_dbu")
        && job.metadata["input_level_dbu"].is_number() && job.metadata["output_level_dbu"].is_number())
        volts = std::pow(10.0, (job.metadata["output_level_dbu"].get<double>() - job.metadata["input_level_dbu"].get<double>()) / 20);
    // static: the network learns the capture at another level (read at every drawing: bolt watch finds it in progress.json)
    net.play = [channels, scale = job.headScale[side], volts, &job](const std::vector<float>& weights, const std::vector<float>& input)
        {
            std::vector<float> out = pnam::Wave(weights, (int)channels, scale, input);
            for (float& v : out)
                v = (float)(v * volts / job.normalization);
            return out;
        };

    const auto own = std::make_shared<pnam::Branch>(branch);    // drawing runs on another thread
    net.sync = [own, &branch] { own->params = branch.params; };
    if (job.isStatic)
    {
        net.read = [own](const std::vector<double>&, std::vector<float>& weights, std::vector<float>& hidden)
            {
                weights = own->params[0];
                hidden.clear();
            };
        return;
    }
    net.generated = branch.Positions();

    const pnam::Json specs = job.payload.at("config").at("params");
    for (const pnam::Json& spec : specs)
    {
        pnam::Screen::Net::Knob knob;
        knob.name = spec.at("name");
        knob.steps = spec.value("type", "continuous") == "switch";
        knob.low = knob.steps ? 0 : spec.at("min").get<double>();
        const std::vector<std::string> positions = knob.steps ? pnam::Positions(spec) : std::vector<std::string>();
        knob.high = knob.steps ? (double)positions.size() - 1 : spec.at("max").get<double>();
        const pnam::Json& start = spec.at("default");
        if (knob.steps && start.is_string())
            knob.nominal = (double)(std::find(positions.begin(), positions.end(), start.get<std::string>()) - positions.begin());
        else
            knob.nominal = start.get<double>();
        knob.value = knob.nominal;
        net.knobs.push_back(knob);
    }
    net.read = [own, specs](const std::vector<double>& values, std::vector<float>& weights, std::vector<float>& hidden)
        {
            pnam::Json named = pnam::Json::object();
            for (size_t i = 0; i < values.size(); i++)
                named[specs[i].at("name").get<std::string>()] = values[i];
            weights = own->Forward(pnam::Controls(named, specs));
            hidden = own->Inputs().size() > 1 ? own->Inputs()[1] : std::vector<float>();
        };
}

// The second row of the [i] panel. Not part of the recipe: it depends on the card and only changes the speed
std::string UniformRow(const std::string& state) { return "uniform weights: " + state; }

// The recipe, for the [i] panel
std::vector<std::string> Recipe(const pnam::Job& job)
{
    auto rate = [](double start, double factor, const std::string& every) { return std::format("{:g}, x{:g} every {}", start, factor, every); };
    auto steps = [](double count) { return std::format("{:g} steps", count); };
    std::vector<std::string> rows = { std::format("batch: {}   NY: {} samples   seed: {}", job.batch, job.frames, job.seed),
        "learning rate: " + rate(job.audioRate, job.audioGamma, job.isStatic && !job.native ? "epoch" : steps(job.audioStepSize)) };
    if (!job.isStatic)
    {
        const size_t side = job.active[1] ? 1 : 0;
        std::string shape;
        const std::vector<size_t> widths(job.branches[side].widths.begin(), job.branches[side].widths.end());
        for (size_t i = 1; i + 1 < widths.size(); i++)    // between the controls and the weights of the network
            shape += (shape.empty() ? "" : ", ") + std::to_string(widths[i]);
        size_t rank = 0;
        const pnam::Json& map = job.payload.at("config").at("submodels").at(side).at("config").at("hypernet").at("delta_map");
        for (const pnam::Json& target : map.is_object() ? map.at("targets") : map)
            rank = std::max(rank, target.value("rank", (size_t)0));
        rows.push_back("hypernetwork: " + shape + "   rank: " + std::to_string(rank));
        rows.push_back("hypernetwork rate: " + rate(job.hyperRate, job.hyperGamma, steps(job.hyperStepSize)));
    }
    rows.push_back(std::format("weight decay: {:g}   clip: {}", job.decay, job.clip > 0 ? std::format("{:g}", job.clip) : "off"));
    std::string loss = "loss: " + job.waveform;
    if (job.waveform == "dual_file_esr")
        loss += std::format(" (pre-emphasis {:g}, raw {:g}, floor {:g} dB, scale {:g})", job.preEmphasis, job.rawWeight, job.floorDb, job.lossScale);
    else if (job.levelExponent != 0)
        loss += std::format(" (level exponent {:g})", job.levelExponent);
    rows.push_back(loss);
    rows.push_back("MRSTFT: " + (job.mrstftWeight > 0 ? std::format("{:g}, {} spectral convergence", job.mrstftWeight, job.spectralConvergence ? "with" : "without") : "off"));
    return rows;
}

// The rows of the [i] panel
void Describe(pnam::Screen& screen, const pnam::Job& job, const pnam::fs::path& dir, const std::string& device, const std::string& uniform)
{
    screen.info = { "GPU: " + device, UniformRow(uniform),
        std::string("network: ") + (!job.active[0] ? "Full only" : !job.active[1] ? "Lite only" : "Full + Lite")
            + (job.half ? "   16-bit activations" : "   32-bit"),
        "captures: " + std::to_string(job.train.size()) + "   validations: " + std::to_string(job.validation.size()) };
    for (std::string& row : Recipe(job))
        screen.info.push_back(std::move(row));
    screen.info.push_back("job: " + pnam::Utf8(dir));
}

class Trainer
{
public:
    // gpus: "2" = batch split across two GPUs; "test" = the same GPU opened twice (a check). Without a stimulus (bolt bench) it
    // cannot write a model, and prints nothing
    Trainer(pnam::Job& job, const pnam::fs::path& stimulusPath, const std::string& gpus) :
        job(job), stimulus(stimulusPath.empty() ? Vector() : pnam::ReadWav(stimulusPath, job.sampleRate))
    {
        const bool quiet = stimulusPath.empty();
        std::map<std::pair<std::string, size_t>, std::vector<uint32_t>> seen;
        data.Add(job.train, seen);
        data.Add(job.validation, seen);
        data.values.resize(data.values.size() + job.frames + pnam::ReceptiveField);    // tail for the last windows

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
        if (job.active[0] && job.active[1] && !second && pnam::GpuPair<3, 8>::Fits(device, job.batch, job.frames))
        {
            both = std::make_unique<pnam::GpuPair<3, 8>>(device, job.batch, job.frames, job.headScale[0], job.headScale[1], job.half);
            both->GetFirst().SetSpectralConvergence(job.spectralConvergence);
            both->GetSecond().SetSpectralConvergence(job.spectralConvergence);
            both->SetData(data.values.data(), data.values.size());
            return;
        }
        if (job.active[0])
        {
            lite = std::make_unique<pnam::GpuA2<3>>(device, job.batch, job.frames, job.headScale[0], job.half);
            lite->SetSpectralConvergence(job.spectralConvergence);
            lite->SetData(data.values.data(), data.values.size());
        }
        if (job.active[1])
        {
            full = std::make_unique<pnam::GpuA2<8>>(device, job.batch, job.frames, job.headScale[1], job.half);
            full->SetSpectralConvergence(job.spectralConvergence);
            full->SetData(data.values.data(), data.values.size());
        }
        if (second)
        {
            auto part = [&](auto& pair, gpugrad::GpuDevice& on, float headScale)
                {
                    using A2 = typename std::decay_t<decltype(pair)>::element_type;
                    pair = std::make_unique<A2>(on, job.batch / 2, job.frames, headScale, job.half);
                    pair->SetSpectralConvergence(job.spectralConvergence);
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

    // One update on a batch of windows from a single capture. gradients, if given, receives those of the parameters.
    void Step(const Window* windows, Vector* gradients = nullptr, bool apply = true)
    {
        const size_t c = windows[0].capture;
        const pnam::Capture& capture = job.train[c];
        std::vector<size_t> starts(job.batch);
        for (size_t w = 0; w < job.batch; w++)
            starts[w] = data.inputs[c] + windows[w].position;
        // target = input + shift (32-bit arithmetic, as in the shaders)
        const uint32_t shift = data.targets[c] - data.inputs[c] + (uint32_t)pnam::ReceptiveField;

        std::vector<Vector*> params;
        std::vector<std::vector<Vector>> perBranch(2);
        std::vector<const Vector*> grads;
        std::vector<double> rates;
        const double audio = job.audioRate * std::pow(job.audioGamma,
            job.isStatic && !job.native ? (double)epoch : std::floor((double)updates / job.audioStepSize));
        const double hyper = job.hyperRate * std::pow(job.hyperGamma, std::floor((double)updates / job.hyperStepSize));

        const double spectral = capture.synthetic ? 0.0 : job.mrstftWeight;
        const Vector* weights[2] = {};
        Vector gradient[2];
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t side = 0; side < 2; side++)
            if (job.active[side])
            {
                weights[side] = &job.branches[side].Forward(capture.controls);
                gradient[side].resize(weights[side]->size());
            }
        conditioner += Micro(t0);

        if (both)
            both->Step(*weights[0], *weights[1], starts.data(), { capture.mseScale, spectral, capture.emphScale, job.preEmphasis, shift },
                gradient[0], gradient[1], c);
        else
        {
            auto step = [&](size_t side, auto& network, auto& parts)
                {
                    if (!job.active[side])
                        return;
                    if (second)
                        Split(parts, network->times, *weights[side], starts, shift, capture, spectral, gradient[side], c);
                    else
                        network->Step(*weights[side], starts.data(), shift, capture.mseScale, spectral, gradient[side], c, capture.emphScale, job.preEmphasis);
                };
            step(0, lite, liteParts);
            step(1, full, fullParts);
        }

        for (size_t side = 0; side < 2; side++)
        {
            if (!job.active[side])
                continue;
            pnam::Branch& branch = job.branches[side];
            const auto t2 = std::chrono::steady_clock::now();
            perBranch[side] = branch.Backward(gradient[side]);
            conditioner += Micro(t2);
            for (size_t i = 0; i < branch.params.size(); i++)
            {
                params.push_back(&branch.params[i]);
                grads.push_back(&perBranch[side][i]);
                rates.push_back(i == 0 ? audio : hyper);
            }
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
        if (adam.Update(params, grads, rates, job.decay, job.clip))
            skippedInARow = 0;
        else
        {
            skipped++;
            pnam::Require(++skippedInARow < Hopeless, std::to_string(Hopeless) + " steps in a row without a valid gradient: the training has diverged. "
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
    std::pair<double, double> Validate(size_t only = 2)
    {
        double sum[2] = { 0, 0 };
        size_t count = 0;

        for (size_t v = 0; v < job.validation.size(); v++)
        {
            const pnam::Capture& capture = job.validation[v];
            const size_t c = job.train.size() + v, length = capture.target.size() - pnam::ReceptiveField;
            double energy = 0;
            for (size_t i = pnam::ReceptiveField; i < capture.target.size(); i++)
                energy += (double)capture.target[i] * capture.target[i];
            if (energy == 0)
                continue;
            count++;

            for (size_t side = 0; side < 2; side++)
            {
                if (!job.active[side] || (only < 2 && side != only))
                    continue;
                const Vector& weights = job.branches[side].Forward(capture.controls);
                Vector outputs(job.batch * job.frames);
                std::vector<size_t> starts(job.batch);
                double error = 0;

                for (size_t first = 0; first < length; first += job.batch * job.frames)
                {
                    // windows past the end repeat the last one and are not counted
                    for (size_t w = 0; w < job.batch; w++)
                        starts[w] = data.inputs[c] + std::min(first + w * job.frames, (length - 1) / job.frames * job.frames);
                    if (side == 0)
                        Lite().Predict(weights, starts.data(), outputs.data());
                    else
                        Full().Predict(weights, starts.data(), outputs.data());

                    for (size_t i = 0; i < job.batch * job.frames && first + i < length; i++)
                    {
                        const double d = (double)outputs[i] - capture.target[pnam::ReceptiveField + first + i];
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
        const size_t rf = pnam::ReceptiveField, window = job.frames + rf;
        Vector padded(rf + x.size() + job.batch * job.frames, 0.0f), inputs(job.batch * window), outputs(job.batch * job.frames), result(x.size());
        std::copy(x.begin(), x.end(), padded.begin() + rf);

        for (size_t first = 0; first < x.size(); first += job.batch * job.frames)
        {
            for (size_t w = 0; w < job.batch; w++)
            {
                const size_t at = std::min(first + w * job.frames, x.size());
                std::copy_n(padded.begin() + at, window, inputs.begin() + w * window);
            }
            if (side == 0)
                Lite().Forward(weights, inputs.data(), outputs.data());
            else
                Full().Forward(weights, inputs.data(), outputs.data());
            std::copy_n(outputs.begin(), std::min(outputs.size(), x.size() - first), result.begin() + first);
        }
        return result;
    }

    // Loudness and gain of a branch at its default controls
    pnam::Level Measure(size_t side, const Vector& weights)
    {
        return pnam::Measure(stimulus, [&](const Vector& x)
            {
                Vector y = Render(side, weights, x);
                for (float& value : y)
                    value = (float)(value / job.normalization);    // static: level of the capture
                return y;
            });
    }

    void SaveCheckpoint(const pnam::fs::path& path) const
    {
        pnam::Writer out;
        out.Value(pnam::CheckpointV2);
        out.Value(job.signature);
        out.Value(job.validationSignature);
        out.Value((uint64_t)epoch);
        out.Value((uint64_t)updates);
        out.Value((uint64_t)adam.step);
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
        pnam::WriteAtomic(path, out.bytes);
    }

    // false: the validations are not the checkpoint's, so its best ESR cannot be compared with the new ones
    bool LoadCheckpoint(const pnam::fs::path& path)
    {
        pnam::Reader in;
        std::ifstream file(path, std::ios::binary);
        in.bytes.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());

        uint64_t done = 0, applied = 0, steps = 0;
        const auto [network, validation] = in.Header();
        if (network && job.signature && network != job.signature)
            throw pnam::JobError({ "checkpoint of another network, " + std::string(job.isStatic ? "or of another capture" : "or of other controls") + " (" + pnam::Utf8(path) + ")" });
        in.Value(done);
        in.Value(applied);
        in.Value(steps);
        std::vector<size_t> sizes;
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
            const std::vector<Vector> params = job.branches[side].params;
            float headScale = 0;
            pnam::Unpack(best[side].chunk, job.branches[side], headScale);
            const auto [lite, full] = Validate(side);
            best[side].esr = side ? full : lite;
            job.branches[side].params = params;
        }
    }

    void WriteModel(const pnam::fs::path& path) const
    {
        pnam::WriteAtomic(path, pnam::BuildPnam(job, best, { { "backend", "Bolt (" + DeviceName() + ")" },
            { "bolt_version", BOLT_VERSION }, { "uniform_weights", pnam::UniformWeights(device) } }));
    }

    // Keeps the weights of the widths that improved and rewrites the .pnam
    bool Keep(const double (&esr)[2], const pnam::fs::path& pnamPath)
    {
        bool changed = false;
        const Vector nominal = pnam::NominalControls(job.payload.at("config").value("params", pnam::Json::array()));

        for (size_t side = 0; side < 2; side++)
        {
            if (!job.active[side] || !(esr[side] < best[side].esr))
                continue;
            pnam::Branch& branch = job.branches[side];
            best[side] = { esr[side], epoch, pnam::Chunk(branch, job.headScale[side]), Measure(side, branch.Forward(nominal)) };
            changed = true;
        }
        if (changed && (!job.active[0] || best[0].epoch) && (!job.active[1] || best[1].epoch))
            WriteModel(pnamPath);
        return changed;
    }

    void Train(size_t epochs, const pnam::fs::path& jobDir)
    {
        const pnam::fs::path checkpoint = jobDir / (job.native ? "checkpoint.bin" : "pnam-resume.bin");
        const pnam::fs::path pnamPath = job.native ? jobDir / (job.isStatic ? "model.nam" : "model.pnam") : jobDir / "member-0" / (job.isStatic ? "model.nam" : "model_parametric.pnam");
        const size_t primary = job.active[1] ? 1 : 0;    // the width that decides the "best" ESR and the export
        if (pnam::fs::exists(checkpoint))
        {
            const bool comparable = LoadCheckpoint(checkpoint);
            if (!comparable)
            {
                MeasureBest();
                std::printf("The validations differ from the checkpoint's: the best model was measured again\n");
            }
            if (best[primary].epoch && (!comparable || !pnam::fs::exists(pnamPath)))
                WriteModel(pnamPath);
            std::printf("Resumed from epoch %zu (best %s %.6f at epoch %llu)\n", epoch, primary ? "Full" : "Lite", best[primary].esr,
                (unsigned long long)best[primary].epoch);
        }
        pnam::Control control(jobDir, DeviceName(), pnam::UniformWeights(device));
        control.Resume(epoch);

        pnam::Screen screen;
        pnam::Screen::State view;
        view.epochs = epochs;
        view.epoch = epoch;
        if (screen)
        {
            screen.full.active = job.active[1];
            screen.lite.active = job.active[0];
            Describe(screen, job, jobDir, DeviceName(), pnam::UniformWeights(device) ? "on" : "off");
            screen.info.push_back("model: " + pnam::Utf8(pnamPath));
            for (const pnam::Json& record : control.History())
            {
                if (job.active[1] && record.at("full").is_number())
                    screen.full.history.push_back(record.at("full"));
                if (job.active[0] && record.at("lite").is_number())
                    screen.lite.history.push_back(record.at("lite"));
            }
            screen.full.best = best[1].esr, screen.full.bestEpoch = (size_t)best[1].epoch;
            screen.lite.best = best[0].esr, screen.lite.bestEpoch = (size_t)best[0].epoch;
        }
        if (screen)
        {
            Picture(screen, job);
            screen.Snapshot();
        }
        bool quit = false;    // asked from the keyboard

        // Stops right away: the half-done epoch is dropped, resuming from the checkpoint of the last finished one (like the worker)
        auto interrupted = [&]
            {
                const std::string request = quit ? std::string("stop") : control.Request();
                if (request.empty())
                    return false;
                control.Write({ { "status", request == "pause" ? "paused" : "stopped" }, { "eta", nullptr }, { "batch_fraction", 0 } });
                screen.Close();
                std::printf("%s after epoch %zu\n", request == "pause" ? "Paused" : "Stopped", epoch);
                return true;
            };

        if (job.isStatic)
            control.Write({ { "normalization", job.normalization } });    // bolt watch cannot measure the capture
        while (epoch < epochs)
        {
            std::mt19937 rand(job.seed + (uint32_t)epoch * 1009);
            std::vector<std::vector<Window>> batches;

            for (size_t c = 0; c < job.train.size(); c++)
            {
                const size_t size = job.train[c].input.size();
                std::vector<Window> windows;
                for (size_t at = 0; at + pnam::ReceptiveField + job.frames <= size; at += job.frames)
                    windows.push_back({ c, at });
                std::shuffle(windows.begin(), windows.end(), rand);
                for (size_t first = 0; first + job.batch <= windows.size(); first += job.batch)
                    batches.emplace_back(windows.begin() + first, windows.begin() + first + job.batch);
            }
            std::shuffle(batches.begin(), batches.end(), rand);
            if (order.is_open())    // "capture position..." per batch, one epoch after the other
                for (auto& batch : batches)
                {
                    std::string line;
                    std::getline(order, line);
                    std::istringstream in(line);
                    size_t capture = 0, position = 0, n = 0;
                    in >> capture;
                    while (n < batch.size() && in >> position)
                        batch[n++] = { capture, position };
                    pnam::Require(n == batch.size(), "--order: missing or short lines");
                }

            control.Write({ { "status", "running" }, { "epoch", epoch + 1 }, { "epochs", epochs }, { "train_batches", batches.size() },
                { "batches_completed", 0 }, { "batch_fraction", 0 } });
            auto begin = std::chrono::steady_clock::now();
            auto checked = begin, reported = begin;
            char pressed = 0;
            view.step = 0;
            view.steps = batches.size();
            view.elapsed = control.Elapsed();
            screen.Draw(view);
            for (size_t done = 0; done < batches.size(); done++)
            {
                const auto now = std::chrono::steady_clock::now();
                if (done == 0 || now - checked >= std::chrono::milliseconds(250))
                {
                    char key = pressed ? pressed : screen.Key();
                    pressed = 0;
                    if (key == 'p')
                    {
                        // Pause in place: the GPU stays idle and the time does not count in the speed
                        auto since = std::chrono::steady_clock::now();
                        view.paused = true;
                        screen.Draw(view);
                        for (int round = 0;; round++)
                        {
                            if (round % 5 == 0)    // whoever follows must see that it is on hold, not closed
                                control.Write({ { "on_hold", true } });
                            std::this_thread::sleep_for(std::chrono::milliseconds(100));
                            key = screen.Key();
                            const auto pause = std::chrono::steady_clock::now() - since;
                            since += pause;
                            begin += pause;
                            control.Skip(pause);
                            if (key != 0 || !control.Request().empty())
                                break;
                        }
                        view.paused = false;
                        control.Write({ { "on_hold", false } });
                        screen.Draw(view);
                    }
                    quit = quit || key == 'q';
                    if (interrupted())
                        return;
                    checked = now;
                }
                Step(batches[done].data());
                if (const char key = screen.Key())    // the views answer right away; p and q are handled on the next round
                    pressed = key;
                screen.Tick();
                if (std::chrono::duration<double>(now - reported).count() >= 0.5)
                {
                    const double speed = (done + 1) / std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
                    control.Write({ { "skipped_steps", skipped }, { "batches_completed", done + 1 }, { "batch_fraction", (double)(done + 1) / batches.size() },
                        { "iterations_per_second", speed },
                        { "eta", ((double)(epochs - epoch) * batches.size() - (done + 1)) / speed } });
                    view.step = done + 1;
                    view.skipped = skipped;
                    view.elapsed = control.Elapsed();
                    view.speed = speed;
                    view.eta = ((double)(epochs - epoch) * batches.size() - (done + 1)) / speed;
                    screen.Update(view);
                    reported = now;
                }
            }
            const auto middle = std::chrono::steady_clock::now();
            const auto [esrLite, esrFull] = Validate();
            epoch++;
            const bool improved = Keep({ esrLite, esrFull }, pnamPath);
            SaveCheckpoint(checkpoint);
            if (!job.native)
                control.Save("resume-0.json", { { "completed_epoch", epoch }, { "restart_epoch", epoch + 1 }, { "global_step", updates },
                { "adam_step", adam.step }, { "best_esr", best[primary].esr } });
            const auto end = std::chrono::steady_clock::now();

            const double training = std::chrono::duration<double>(middle - begin).count();
            auto text = [&](size_t side, double esr) { return job.active[side] ? std::to_string(esr) : std::string("-"); };
            if (!screen)
            {
                std::printf("Epoch %zu/%zu: %zu steps, %.1f it/s, %.1f s + validation %.1f s | ESR Full=%s Lite=%s%s\n", epoch, epochs,
                    batches.size(), batches.size() / training, training, std::chrono::duration<double>(end - middle).count(),
                    text(1, esrFull).c_str(), text(0, esrLite).c_str(), improved ? " (best)" : "");
                if (skipped)
                    std::printf("  %zu steps skipped so far: their gradient was not valid\n", skipped);
                PrintProfile(training, batches.size());
                std::fflush(stdout);
            }
            else
                conditioner = optimizer = 0, lite ? (void)(lite->times = {}) : void(), full ? (void)(full->times = {}) : void(),
                    both ? (void)(both->times = {}) : void();
            control.Epoch(epoch, job.active[1] ? pnam::Json(esrFull) : pnam::Json(), job.active[0] ? pnam::Json(esrLite) : pnam::Json(),
                best[primary].esr);
            const double seconds = std::chrono::duration<double>(end - begin).count();
            view.epoch = epoch;
            view.step = 0;
            view.speed = batches.size() / training;
            view.eta = (double)(epochs - epoch) * seconds;
            view.elapsed = control.Elapsed();
            {
                const auto lock = screen.Lock();
                if (job.active[1])
                    screen.full.history.push_back(esrFull);
                if (job.active[0])
                    screen.lite.history.push_back(esrLite);
                screen.full.best = best[1].esr, screen.full.bestEpoch = (size_t)best[1].epoch;
                screen.lite.best = best[0].esr, screen.lite.bestEpoch = (size_t)best[0].epoch;
            }
            screen.Snapshot();
            screen.Draw(view);
            control.Write({ { "skipped_steps", skipped }, { "batches_completed", batches.size() }, { "batch_fraction", 1 }, { "global_step", updates },
                { "iterations_per_second", batches.size() / training }, { "eta", (double)(epochs - epoch) * seconds },
                { "export", best[primary].epoch ? pnam::Json(pnam::Utf8(pnamPath)) : pnam::Json() } });
        }
        control.Write({ { "status", "completed" }, { "eta", 0 } });
        screen.Close();
        std::printf("Finished. The best model is in %s\n", pnam::Utf8(pnamPath).c_str());
    }

    // Microseconds per step, since the start of the last epoch
    void PrintProfile(double seconds, size_t steps)
    {
        double accounted = conditioner + optimizer;
        std::printf("  profile (us per step): total %.0f | hypernetwork %.0f | Adam %.0f", seconds * 1e6 / steps, conditioner / steps, optimizer / steps);
        auto print = [&](const char* name, pnam::StepTimes& t)
            {
                accounted += t.write + t.record + t.submit + t.read;
                std::printf("\n    %s: write %.0f, record %.0f, submit and wait %.0f (GPU %.0f), read %.0f", name, t.write / steps,
                    t.record / steps, t.submit / steps, t.gpu / steps, t.read / steps);
                t = {};
            };
        if (both)
            print("Lite + Full", both->times);
        if (lite)
            print("Lite", lite->times);
        if (full)
            print("Full", full->times);
        std::printf("\n    rest %.0f\n", (seconds * 1e6 - accounted) / steps);
        conditioner = optimizer = 0;
    }

    std::ifstream order;

    // The step with the batch split: the two halves start together, exchange the norms of the spectral convergence, and the
    // gradients are summed
    template <typename Pair>
    void Split(Pair& pair, pnam::StepTimes& times, const Vector& weights, const std::vector<size_t>& starts, uint32_t shift,
        const pnam::Capture& capture, double spectral, Vector& gradient, size_t slot)
    {
        const auto begin = std::chrono::steady_clock::now();
        for (size_t p = 0; p < 2; p++)
            pair[p]->StepStart(weights, starts.data() + p * (job.batch / 2), shift, capture.mseScale, spectral, slot,
                capture.emphScale, job.preEmphasis);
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

    std::string DeviceName() const { return device.GetName(); }

private:
    pnam::Job& job;
    Data data;
    gpugrad::GpuDevice device;
    std::unique_ptr<gpugrad::GpuDevice> second;
    pnam::GpuA2<3>& Lite() { return both ? both->GetFirst() : *lite; }
    pnam::GpuA2<8>& Full() { return both ? both->GetSecond() : *full; }

    std::unique_ptr<pnam::GpuPair<3, 8>> both;    // or lite and full
    std::unique_ptr<pnam::GpuA2<3>> lite;
    std::unique_ptr<pnam::GpuA2<8>> full;
    std::unique_ptr<pnam::GpuA2<3>> liteParts[2];
    std::unique_ptr<pnam::GpuA2<8>> fullParts[2];
    pnam::Adam adam;
    size_t updates = 0, epoch = 0;
    size_t skipped = 0, skippedInARow = 0;    // steps whose gradient was not made of finite numbers (in this run)
    pnam::Best best[2];
    Vector stimulus;
    double conditioner = 0, optimizer = 0;

    static double Micro(std::chrono::steady_clock::time_point from)
    {
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - from).count();
    }
};

void WriteFloats(const pnam::fs::path& path, const Vector& values)
{
    std::ofstream(path, std::ios::binary).write((const char*)values.data(), (std::streamsize)(values.size() * sizeof(float)));
}

void Check(pnam::Job& job, Trainer& trainer, const pnam::fs::path& dir)
{
    std::ifstream file(dir / "batches.txt");
    std::string line;
    Vector first;
    bool isFirst = true;
    // With a file named "gradients" in DIR: no updates, grad1.f32 holds the gradient of each line
    const bool only = pnam::fs::exists(dir / "gradients");

    while (std::getline(file, line))
    {
        std::istringstream in(line);
        size_t capture, position;
        std::vector<Window> windows;
        in >> capture;
        while (in >> position)
            windows.push_back({ capture, position });
        if (windows.size() != job.batch)
            throw std::runtime_error("batches.txt: lines whose number of windows differs from the batch");
        trainer.Step(windows.data(), isFirst || only ? &first : nullptr, !only);
        isFirst = false;
    }

    Vector params;
    for (size_t side = 0; side < 2; side++)
        for (const Vector& p : job.branches[side].params)
                params.insert(params.end(), p.begin(), p.end());
    WriteFloats(dir / "grad1.f32", first);
    WriteFloats(dir / "params.f32", params);
}

// Loads the weights of a .pnam of this job and prints loudness and gain of each width
void Report(const pnam::Job& job, Trainer& trainer, const pnam::fs::path& path)
{
    pnam::Json payload = pnam::ReadJson(path);
    for (size_t side = 0; side < 2; side++)
    {
        float headScale = 0;
        pnam::Branch branch = pnam::LoadBranch(payload, side, job.shapes, headScale);
        const pnam::Level level = trainer.Measure(side, branch.Forward(pnam::NominalControls(payload.at("config").at("params"))));
        std::printf("MEASURE %zu %.10f %.10f\n", side, level.loudness, level.gain);
    }
}
}

// Follows, from the job's files, a training running in another process (also one started by other software). It does not
// use the GPU and writes nothing: open and close it whenever you like
void Watch(const pnam::fs::path& dir)
{
    pnam::Job job;
    {
        const pnam::Loading loading("opening the job...");
        job = pnam::LoadJob(dir, {}, pnam::Samples::None);
    }
    pnam::Screen screen;
    pnam::Require((bool)screen, "watching needs a terminal");
    Picture(screen, job);
    screen.net.levelKnown = !job.isStatic;    // the WAVs are not read here: the level is in progress.json
    screen.full.active = job.active[1];
    screen.lite.active = job.active[0];
    Describe(screen, job, dir, "?", "?");

    const pnam::fs::path progressPath = dir / "progress.json", checkpoint = dir / (job.native ? "checkpoint.bin" : "pnam-resume.bin");
    pnam::Screen::State view;
    view.watching = true;
    pnam::fs::file_time_type loaded{};
    bool first = true;
    auto read = std::chrono::steady_clock::time_point();

    for (;;)
    {
        if (screen.Key() == 'q')
            return;
        if (std::chrono::steady_clock::now() - read < std::chrono::milliseconds(500))
        {
            screen.Tick();
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            continue;
        }
        read = std::chrono::steady_clock::now();
        std::error_code error;

        // the weights of the last finished epoch (if the file is half written, try again on the next round)
        const auto written = pnam::fs::last_write_time(checkpoint, error);
        if (!error && written != loaded)
        {
            try
            {
                pnam::Reader in;
                std::ifstream file(checkpoint, std::ios::binary);
                in.bytes.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
                uint64_t ignored = 0;
                in.Header();
                for (int i = 0; i < 3; i++)
                    in.Value(ignored);
                for (size_t side = 0; side < 2; side++)
                {
                    for (Vector& p : job.branches[side].params)
                        in.Floats(p, p.size());
                    pnam::Best best;
                    in.Value(best.esr);
                    in.Value(best.epoch);
                    in.Value(best.level);
                    in.Floats(best.chunk);
                }
                loaded = written;
                screen.Snapshot();
            }
            catch (const std::exception&)
            {
            }
        }

        std::ifstream file(progressPath, std::ios::binary);
        const pnam::Json p = file ? pnam::Json::parse(file, nullptr, false) : pnam::Json();
        if (!p.is_object())
        {
            view.note = "waiting for Bolt";
            view.paused = true;
        }
        else
        {
            const auto lock = screen.Lock();
            screen.info[0] = "GPU: " + p.value("device_name", "?") + "   (watching)";
            if (p.contains("uniform_weights") && p["uniform_weights"].is_boolean())    // not there: a Bolt up to 0.3.0
                screen.info[1] = UniformRow(p["uniform_weights"].get<bool>() ? "on" : "off");
            auto number = [&](const char* key) { return p.contains(key) && p[key].is_number() ? p[key].get<double>() : 0.0; };
            const std::string status = p.value("status", "");
            view.epochs = (size_t)number("epochs");
            view.epoch = (size_t)number("completed_epoch");
            view.steps = (size_t)number("train_batches");
            view.step = status == "running" && number("batch_fraction") < 1 ? (size_t)number("batches_completed") : 0;
            view.speed = number("iterations_per_second");
            view.elapsed = p.contains("elapsed") ? number("elapsed") : -1;
            view.skipped = (size_t)number("skipped_steps");
            view.eta = status == "running" && p.contains("eta") && p["eta"].is_number() ? p["eta"].get<double>() : -1;

            const auto touched = pnam::fs::last_write_time(progressPath, error);
            const auto quiet = error ? 0 : std::chrono::duration_cast<std::chrono::seconds>(pnam::fs::file_time_type::clock::now()
                - touched).count();
            if (const double level = number("normalization"); job.isStatic && level > 0 && (level != job.normalization || !screen.net.levelKnown))
            {
                job.normalization = level;
                screen.net.levelKnown = true;
                screen.Snapshot();
            }
            view.note = status == "completed" ? "FINISHED" : status == "paused" ? "PAUSED (run it again to resume)"
                : status == "stopped" ? "STOPPED" : status == "failed" ? "ERROR: " + p.value("error", "") : quiet > 30 ? "nothing written for " + std::to_string(quiet) + " s: is Bolt closed?"
                : p.contains("on_hold") && p["on_hold"] == true ? "PAUSED from the keyboard of its own window" : "";
            view.paused = !view.note.empty();

            for (pnam::Screen::Width* width : { &screen.full, &screen.lite })
            {
                const char* key = width == &screen.full ? "full" : "lite";
                width->history.clear();
                width->best = 0;
                width->bestEpoch = 0;
                for (const pnam::Json& record : p.value("esr_history", pnam::Json::array()))
                {
                    if (!width->active || !record.contains(key) || !record[key].is_number())
                        continue;
                    const double esr = record[key];
                    width->history.push_back(esr);
                    if (!width->bestEpoch || esr < width->best)
                        width->best = esr, width->bestEpoch = record.value("epoch", (size_t)0);
                }
            }
        }
        if (first || view.paused)
            screen.Draw(view), first = false;
        else
            screen.Update(view);
    }
}

// The job check, without a GPU: plain text or JSON
int CheckJob(const pnam::fs::path& path, const pnam::fs::path& dataDir, bool json)
{
    std::vector<std::string> problems;
    pnam::Job job;
    try
    {
        job = pnam::IsBoltJob(path) ? pnam::BoltJobReader::Load(path, dataDir, pnam::Samples::Check) : pnam::LoadParanamJob(path, dataDir);
    }
    catch (const pnam::JobError& e)
    {
        problems = e.problems;
    }
    catch (const std::exception& e)
    {
        problems = { e.what() };
    }
    if (json)
        std::printf("%s\n", pnam::Json({ { "ok", problems.empty() }, { "problems", problems } }).dump(-1, ' ', false, pnam::Json::error_handler_t::replace).c_str());
    else if (problems.empty())
        std::printf("The job can be trained: %s, %zu epochs\n",
            !job.active[0] ? "Full only" : !job.active[1] ? "Lite only" : "Full + Lite", job.epochs);
    else
        std::printf("%s\n", pnam::JobError::Join(problems).c_str());
    return problems.empty() ? 0 : 3;
}

int Usage()
{
    std::fprintf(stderr, "usage: bolt train JOB [--data DIR] [--epochs N] [--gpus 1|2]\n"
                         "       bolt train INPUT.wav CAPTURE.wav [--epochs N] [--gpus 1|2] [--name NAME] [--delay SAMPLES] [--skip-start SECONDS] [--full-only] [--16bit] [--set NAME=VALUE ...]\n"
                         "       bolt new FOLDER [--name NAME] [--epochs N] [--delay SAMPLES] [--skip-start SECONDS] [--full-only] [--16bit] [--set NAME=VALUE ...] [--force]\n"
                         "       bolt check JOB [--data DIR] [--json]\n"
                         "       bolt watch JOB\n"
                         "       bolt eval MODEL.pnam DATA [--csv FILE] [--size full|lite] [--all] [--data DIR] [--threads N]\n"
                         "       bolt stability MODEL.pnam [--input WAV] [--json FILE] [--threads N]\n"
                         "       bolt hypernetwork MODEL.pnam DATA [--points N] [--json FILE]\n"
                         "       bolt loudness MODEL.pnam [MODEL.pnam ...] [--out DIR]\n"
                         "       bolt bench [--gpus 1|2] [--seconds N] [--json]\n"
                         "       bolt help recipe\n"
                         "       bolt --version\n");
    return 2;
}

// bolt help recipe: what --set accepts. The limits are those of BoltJobReader::ReadTraining(), the defaults those of JobMaker::Write()
int RecipeHelp()
{
    std::printf("%s", R"(The recipe, for bolt new and bolt train INPUT.wav CAPTURE.wav: --set NAME=VALUE, as many times as needed.
The same names are in "training" in job.json. To change a job that is already there, edit that file.

NAME                        VALUES                       DEFAULT
seed                        0 to 4294967295              938
batch                       1 to 1024                    16
window                      64 to 1048576 samples (1)    8192
network_rate.start          0 to 1                       0.004
network_rate.factor         0 to 1                       0.994
network_rate.every          steps, above 0               static: an epoch; parametric: from the data (2)
weight_decay                0 to 1                       static: 3.17e-07; parametric: 4e-05
clip                        above 0, or null = off       static: null; parametric: 1
loss.spectral_weight        0 or more, 0 = no MRSTFT     0.0005
loss.spectral_convergence   true, false                  true

Only for parametric models:
hypernetwork_rate.start     0 to 1                       0.001
hypernetwork_rate.factor    0 to 1                       0.994
hypernetwork_rate.every     steps, above 0               from the data (2)
loss.waveform               mse, dual_file_esr           dual_file_esr
loss.level_exponent         0 to 10, 0 = off             0
loss.pre_emphasis           0 to 1 (3)                   0
loss.raw_weight             0 or more (3)                1
loss.floor_db               0 to 300 (3)                 80
loss.scale                  above 0 (3)                  1

(1) more than 1024 with the MRSTFT    (2) follows batch and window    (3) only with dual_file_esr
Every "every" steps the learning rate is multiplied by "factor". Epochs and precision have their own options: --epochs N, --16bit.

Example: bolt train input.wav my-amp.wav --16bit --epochs 200 --set seed=1 --set loss.spectral_weight=0.001
)");
    return 0;
}

// A made-up job with Bolt's usual sizes: three knobs, a hypernetwork of 16 with rank 4, batch 16, windows of 8192 samples and
// four captures of 30 s. It distorts noise, so the numbers stay those of a training.
pnam::Job BenchJob(bool lite, bool full, bool half)
{
    pnam::Json controls = pnam::Json::array();
    for (const char* name : { "Drive", "Tone", "Level" })
        controls.push_back({ { "name", name }, { "type", "knob" }, { "min", 0 }, { "max", 10 }, { "default", 5 } });
    pnam::Hypernetwork hyper;
    hyper.hidden = { 16 };

    pnam::Job job;
    pnam::Model model = pnam::BuildModel(controls, pnam::Json::object(), hyper, 0.01, job.sampleRate, job.seed);
    for (size_t side = 0; side < 2; side++)
        job.branches[side] = pnam::LoadBranch(model.payload, side, model.shapes, job.headScale[side]);
    job.active[0] = lite;
    job.active[1] = full;
    job.half = half;
    job.mrstftWeight = 0.0005;
    job.decay = 4e-5;
    job.clip = 1;

    pnam::Random random(1);
    Vector input((size_t)job.sampleRate * 30);
    float last = 0;
    for (float& v : input)
        v = last = 0.97f * last + random.Normal(0.06);
    for (int c = 0; c < 4; c++)
    {
        pnam::Capture capture;
        capture.input = capture.target = input;
        for (float& v : capture.target)
            v = 0.5f * std::tanh((1 + 2 * c) * v);
        capture.controls = { c / 1.5f - 1, 0, 0 };
        job.train.push_back(std::move(capture));
    }
    return job;
}

struct Speed
{
    double rate = 0;      // steps per second: the median of the rounds
    double spread = 0;    // (fastest - slowest) / median
};

// The speed of the same step as bolt train: hypernetwork, GPU, Adam
Speed MeasureSpeed(bool lite, bool full, bool half, const std::string& gpus, double seconds)
{
    using Clock = std::chrono::steady_clock;
    auto since = [](Clock::time_point from) { return std::chrono::duration<double>(Clock::now() - from).count(); };

    pnam::Job job = BenchJob(lite, full, half);
    Trainer trainer(job, {}, gpus);
    std::mt19937 rand(1);
    const size_t windows = (job.train[0].input.size() - pnam::ReceptiveField) / job.frames;
    std::vector<Window> batch(job.batch);
    size_t steps = 0;
    auto step = [&]
        {
            for (Window& w : batch)
                w = { steps % job.train.size(), rand() % windows * job.frames };
            trainer.Step(batch.data());
            steps++;
        };

    // Not counted: the first steps of each capture record the GPU's commands, and the card has to speed up
    for (const auto begin = Clock::now(); steps < 2 * job.train.size() || since(begin) < seconds / 4;)
        step();

    std::vector<double> rates;
    for (int round = 0; round < 5; round++)
    {
        size_t done = 0;
        const auto begin = Clock::now();
        do
            step(), done++;
        while (since(begin) < seconds / 5);
        rates.push_back(done / since(begin));
    }
    for (size_t side = 0; side < 2; side++)
        for (const Vector& values : job.branches[side].params)
            if (!std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); }))
                throw std::runtime_error(std::string("the training gives numbers that are not finite in ") + (half ? "16" : "32")
                    + "-bit: the graphics driver may be faulty, try updating it");

    std::sort(rates.begin(), rates.end());
    return { rates[2], (rates.back() - rates.front()) / rates[2] };
}

// How fast this card trains, without a job or WAVs
int Bench(const std::vector<std::string>& args)
{
    bool json = false;
    double seconds = 5;
    std::string gpus = std::getenv("PNAM_GPU") ? std::getenv("PNAM_GPU") : "1";
    for (size_t i = 0; i < args.size(); i++)
    {
        const std::string value = i + 1 < args.size() ? args[i + 1] : "";
        if (args[i] == "--json")
            json = true;
        else if (args[i] == "--gpus" && (value == "1" || value == "2"))
            gpus = value, i++;
        else if (args[i] == "--seconds" && !value.empty() && value.size() < 4 && value.find_first_not_of("0123456789") == std::string::npos
            && std::stoi(value) > 0)
            seconds = std::stoi(value), i++;
        else
        {
            const bool known = args[i] == "--gpus" || args[i] == "--seconds";
            std::fprintf(stderr, known ? "%s: missing or invalid value\n" : "unknown option: %s\n", args[i].c_str());
            return Usage();
        }
    }

    gpugrad::GpuDeviceInfo info;
    bool can16 = false, uniform = false;
    std::vector<std::string> names;
    {
        const gpugrad::GpuDevice device;
        info = device.GetInfo();
        can16 = device.HasStorage16();
        uniform = pnam::UniformWeights(device);
        names.push_back(info.Name);
        if (gpus != "1")
        {
            std::unique_ptr<gpugrad::GpuDevice> second;
            try
            {
                second = std::make_unique<gpugrad::GpuDevice>(false, false, gpus == "2" ? 1 : 0);
            }
            catch (const std::exception& e)
            {
                throw std::runtime_error("the second card cannot be used (" + std::string(e.what()) + ")");
            }
            can16 = can16 && second->HasStorage16();
            names.push_back(second->GetName());
        }
    }
    const pnam::Job sizes{};
    pnam::Json results = pnam::Json::array();
    if (!json)
    {
        std::printf("%s%s (%s, %.0f GB)\n%s, Vulkan %s, uniform weights %s\n\nTraining steps per second (it/s), batch %zu, windows of %zu samples:\n\n"
                    "%-14s%10s%10s\n", names[0].c_str(), names.size() > 1 ? (" + " + names[1]).c_str() : "", info.Type.c_str(),
            info.MemoryBytes / 1073741824.0, info.Driver.c_str(), info.VulkanVersion.c_str(), uniform ? "on" : "off", sizes.batch, sizes.frames, "", "32-bit", "16-bit");
        std::fflush(stdout);
    }

    double worst = 0;
    static const struct { const char* name; const char* key; bool lite, full; } networks[] = {
        { "Full + Lite", "full+lite", true, true }, { "Full", "full", false, true }, { "Lite", "lite", true, false } };
    for (const auto& network : networks)
    {
        if (!json)
            std::printf("%-14s", network.name), std::fflush(stdout);
        double first = 0;
        for (const bool half : { false, true })
        {
            if (half && !can16)
            {
                if (!json)
                    std::printf("%10s", "-");
                continue;
            }
            const Speed speed = MeasureSpeed(network.lite, network.full, half, gpus, seconds);
            worst = std::max(worst, speed.spread);
            results.push_back({ { "network", network.key }, { "bits", half ? 16 : 32 }, { "it_per_s", speed.rate }, { "spread", speed.spread } });
            if (json)
                continue;
            std::printf("%10.1f", speed.rate);
            if (half)
                std::printf("   (%+.0f%%)", 100 * (speed.rate / first - 1));
            first = speed.rate;
            std::fflush(stdout);
        }
        if (!json)
            std::printf("\n");
    }

    if (json)
        std::printf("%s\n", pnam::Json({ { "gpus", names }, { "type", info.Type }, { "driver", info.Driver }, { "vulkan", info.VulkanVersion },
            { "memory_bytes", info.MemoryBytes }, { "half_precision", can16 }, { "uniform_weights", uniform }, { "batch", sizes.batch }, { "window", sizes.frames },
            { "results", results } }).dump(1, ' ', false, pnam::Json::error_handler_t::replace).c_str());
    else
    {
        std::printf("\n");
        if (!can16)
            std::printf("No 16-bit: this card or its driver cannot store 16-bit numbers (storageBuffer16BitAccess).\n");
        if (info.Type != "discrete")
            std::printf("This is not a dedicated graphics card: training will be slow.\n");
        if (worst > 0.1)
            std::printf("The speed changed by up to %.0f%% during a measurement: close what else uses the card and try again.\n", 100 * worst);
    }
    return 0;
}

// Writes the job of a folder and tells what was chosen
// The options of bolt new, from args[first] on. false: one is wrong, and it has been said
bool ReadNewOptions(const std::vector<std::string>& args, size_t first, pnam::NewOptions& options)
{
    for (size_t i = first; i < args.size(); i++)
    {
        const std::string& option = args[i];
        bool* flag = option == "--full-only" ? &options.fullOnly : option == "--16bit" ? &options.half : option == "--force" ? &options.force : nullptr;
        if (flag)
        {
            *flag = true;
            continue;
        }
        if ((option != "--name" && option != "--epochs" && option != "--delay" && option != "--skip-start" && option != "--set") || i + 1 == args.size())
        {
            std::fprintf(stderr, i + 1 == args.size() && option.starts_with("--") ? "%s: unknown, or its value is missing\n" : "unknown option: %s\n",
                option.c_str());
            return false;
        }
        const std::string& value = args[++i];
        if (option == "--name")
        {
            options.name = value;
            continue;
        }
        if (option == "--skip-start")
        {
            double seconds = -1;
            const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), seconds, std::chars_format::fixed);
            if (error != std::errc() || end != value.data() + value.size() || !(seconds >= 0 && seconds <= 1e6))
            {
                std::fprintf(stderr, "--skip-start: invalid value \"%s\", seconds are needed, for example 13\n", value.c_str());
                return false;
            }
            options.skipStart = seconds;
            continue;
        }
        if (option == "--set")
        {
            const size_t equals = value.find('=');
            const std::string name = value.substr(0, equals);
            if (equals == std::string::npos || equals + 1 == value.size() || name.empty() || name.front() == '.' || name.back() == '.'
                || name.find("..") != std::string::npos)
            {
                std::fprintf(stderr, "--set: \"%s\" should be name=value, for example loss.spectral_weight=0.001 (bolt help recipe lists them)\n", value.c_str());
                return false;
            }
            if (name == "epochs" || name == "half_precision")    // one way only to say it
            {
                std::fprintf(stderr, "--set %s: use %s\n", name.c_str(), name == "epochs" ? "--epochs" : "--16bit");
                return false;
            }
            pnam::Json parsed = pnam::Json::parse(value.substr(equals + 1), nullptr, false);
            options.set.push_back({ name, parsed.is_discarded() ? pnam::Json(value.substr(equals + 1)) : std::move(parsed) });    // a word: mse
            continue;
        }
        const bool negative = option == "--delay" && value.starts_with("-");
        const std::string digits = value.substr(negative);
        if (digits.empty() || digits.size() > 7 || digits.find_first_not_of("0123456789") != std::string::npos
            || (option == "--epochs" && std::stol(digits) == 0))
        {
            std::fprintf(stderr, "%s: invalid value \"%s\"\n", option.c_str(), value.c_str());
            return false;
        }
        if (option == "--epochs")
            options.epochs = std::stoul(digits);
        else
            options.delay = negative ? -std::stol(digits) : std::stol(digits);
    }
    return true;
}

// What a job just made says about itself
void PrintNotes(const pnam::NewResult& made, const pnam::NewOptions& options)
{
    for (const std::string& note : made.notes)
        std::printf("  %s\n", note.c_str());
    if (!made.source.empty() && !options.half)
        std::printf("  32-bit training. 16-bit is usually faster: add --16bit when you make the job\n");
}

int NewJob(const std::vector<std::string>& args)
{
    pnam::NewOptions options;
    if (!ReadNewOptions(args, 1, options))
        return Usage();

    pnam::NewResult made;
    {
        pnam::Loading loading("listening to the captures");
        made = pnam::JobMaker::Make(args[0], options, std::ref(loading));
    }
    std::printf("Job written from: %s\n", made.source.c_str());
    PrintNotes(made, options);
    std::printf("\nTo train it: bolt train \"%s\"\n", args[0].c_str());
    return 0;
}

// bolt train INPUT.wav CAPTURE.wav: makes the job, then args become those of bolt train JOB. Not 0: the exit code
int TrainPair(std::vector<std::string>& args)
{
    std::vector<std::string> training, making;    // options of bolt train, options of bolt new
    for (size_t i = 2; i < args.size(); i++)
    {
        if (args[i] == "--force")    // it would only replace the job, not the model already trained
        {
            std::fprintf(stderr, "unknown option: --force\n");
            return Usage();
        }
        const bool gpus = args[i] == "--gpus", epochs = args[i] == "--epochs", value = i + 1 < args.size();
        if (gpus || epochs)
            training.push_back(args[i]);
        if (!gpus)
            making.push_back(args[i]);
        if (value && (gpus || epochs || args[i] == "--name" || args[i] == "--delay" || args[i] == "--skip-start" || args[i] == "--set"))
        {
            i++;
            if (gpus || epochs)
                training.push_back(args[i]);
            if (!gpus)
                making.push_back(args[i]);
        }
    }
    pnam::NewOptions options;
    if (!ReadNewOptions(making, 0, options))
        return Usage();
    try
    {
        pnam::NewResult made;
        {
            pnam::Loading loading("listening to the capture");
            made = pnam::JobMaker::MakePair(args[0], args[1], options, std::ref(loading));
        }
        std::printf("Job: %s%s\n", pnam::Utf8(made.file).c_str(), made.source.empty() ? " (already there)" : "");
        PrintNotes(made, options);
        std::fflush(stdout);
        args = { made.file.parent_path().string() };
        args.insert(args.end(), training.begin(), training.end());
        return 0;
    }
    catch (const std::exception& e)
    {
        std::fflush(stdout);
        std::fprintf(stderr, "error: %s\n", e.what());
        return dynamic_cast<const pnam::JobError*>(&e) ? 3 : 1;
    }
}

int Eval(const std::vector<std::string>& args)
{
    pnam::EvalOptions options;
    std::vector<std::string> paths;
    for (size_t i = 0; i < args.size(); i++)
    {
        const std::string& option = args[i];
        if (!option.starts_with("--"))
        {
            paths.push_back(option);
            continue;
        }
        if (option == "--all")
        {
            options.all = true;
            continue;
        }
        const bool known = option == "--csv" || option == "--size" || option == "--data" || option == "--threads";
        if (!known || i + 1 == args.size())
        {
            std::fprintf(stderr, known ? "%s: missing value\n" : "unknown option: %s\n", option.c_str());
            return Usage();
        }
        const std::string& value = args[++i];
        const bool number = !value.empty() && value.size() < 4 && value.find_first_not_of("0123456789") == std::string::npos && std::stoi(value) > 0;
        if ((option == "--size" && value != "full" && value != "lite") || (option == "--threads" && !number))
        {
            std::fprintf(stderr, "%s: invalid value \"%s\"\n", option.c_str(), value.c_str());
            return Usage();
        }
        if (option == "--threads")
            options.threads = std::stoul(value);
        else if (option == "--size")
            options.size = value;
        else
            (option == "--csv" ? options.csv : options.dataDir) = value;
    }
    if (paths.size() != 2)
        return Usage();
    options.model = paths[0];
    options.data = paths[1];
    try
    {
        return pnam::Evaluate(options);
    }
    catch (const std::exception& e)
    {
        std::fflush(stdout);
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}

int Stability(const std::vector<std::string>& args, const pnam::fs::path& loudness)
{
    pnam::StabilityOptions options;
    options.loudness = loudness;
    std::vector<std::string> paths;
    for (size_t i = 0; i < args.size(); i++)
    {
        const std::string& option = args[i];
        if (!option.starts_with("--"))
        {
            paths.push_back(option);
            continue;
        }
        const bool known = option == "--input" || option == "--json" || option == "--threads";
        if (!known || i + 1 == args.size())
        {
            std::fprintf(stderr, known ? "%s: missing value\n" : "unknown option: %s\n", option.c_str());
            return Usage();
        }
        const std::string& value = args[++i];
        if (option != "--threads")
            (option == "--input" ? options.input : options.json) = value;
        else if (value.empty() || value.size() > 3 || value.find_first_not_of("0123456789") != std::string::npos || std::stoi(value) == 0)
        {
            std::fprintf(stderr, "--threads: invalid value \"%s\"\n", value.c_str());
            return Usage();
        }
        else
            options.threads = std::stoul(value);
    }
    if (paths.size() != 1)
        return Usage();
    options.model = paths[0];
    try
    {
        return pnam::CheckStability(options);
    }
    catch (const std::exception& e)
    {
        std::fflush(stdout);
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}

// bolt hypernetwork and bolt loudness
int Inspect(const std::string& command, const std::vector<std::string>& args, const pnam::fs::path& stimulus)
{
    const bool loudness = command == "loudness";
    pnam::HypernetworkOptions hypernetwork;
    pnam::LoudnessOptions level;
    level.stimulus = stimulus;
    std::vector<std::string> paths;
    for (size_t i = 0; i < args.size(); i++)
    {
        const std::string& option = args[i];
        if (!option.starts_with("--"))
        {
            paths.push_back(option);
            continue;
        }
        const bool known = loudness ? option == "--out" : option == "--points" || option == "--json";
        if (!known || i + 1 == args.size())
        {
            std::fprintf(stderr, known ? "%s: missing value\n" : "unknown option: %s\n", option.c_str());
            return Usage();
        }
        const std::string& value = args[++i];
        if (option == "--out")
            level.out = value;
        else if (option == "--json")
            hypernetwork.json = value;
        else if (value.empty() || value.size() > 4 || value.find_first_not_of("0123456789") != std::string::npos || std::stoi(value) < 2)
        {
            std::fprintf(stderr, "--points: invalid value \"%s\"\n", value.c_str());
            return Usage();
        }
        else
            hypernetwork.points = std::stoul(value);
    }
    if (loudness ? paths.empty() : paths.size() != 2)
        return Usage();
    try
    {
        if (loudness)
        {
            level.models.assign(paths.begin(), paths.end());
            return pnam::MeasureLoudness(level);
        }
        hypernetwork.model = paths[0];
        hypernetwork.data = paths[1];
        return pnam::InspectHypernetwork(hypernetwork);
    }
    catch (const std::exception& e)
    {
        std::fflush(stdout);
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}

int main(int argc, char** argv)
{
    std::vector<std::string> args(argv + 1, argv + argc);
    pnam::SoundFolder() = pnam::fs::path(argv[0]).parent_path();
    if (args.empty())
        return Usage();
    if (args[0] == "--version")
    {
        std::printf("Bolt %s, job version %d\n", BOLT_VERSION, pnam::JobVersion);
        return 0;
    }
    if (args[0] == "help" || args[0] == "--help")
        return args.size() == 2 && args[1] == "recipe" ? RecipeHelp() : (Usage(), args.size() == 1 ? 0 : 2);

    if (args[0] == "eval")
        return Eval({ args.begin() + 1, args.end() });
    if (args[0] == "stability")
        return Stability({ args.begin() + 1, args.end() }, pnam::fs::path(argv[0]).parent_path() / "loudness_input.wav");
    if (args[0] == "hypernetwork" || args[0] == "loudness")
        return Inspect(args[0], { args.begin() + 1, args.end() }, pnam::fs::path(argv[0]).parent_path() / "loudness_input.wav");
    if (args[0] == "bench")
    {
        try
        {
            return Bench({ args.begin() + 1, args.end() });
        }
        catch (const std::exception& e)
        {
            std::fflush(stdout);
            std::fprintf(stderr, "\nerror: %s\n", e.what());
            return 1;
        }
    }

    // Command and job; without a command it is train
    std::string command = "train";
    if (args[0] == "train" || args[0] == "check" || args[0] == "watch" || args[0] == "new")
    {
        command = args[0];
        args.erase(args.begin());
    }
    if (args.empty() || args[0].starts_with("--"))
        return Usage();
    if (command == "train" && args.size() > 1 && !args[1].starts_with("--"))
        if (const int code = TrainPair(args))
            return code;
    const pnam::fs::path path = args[0];

    pnam::fs::path dataDir, stepsDir, measure, orderPath, modelPath;
    std::string gpus = std::getenv("PNAM_GPU") ? std::getenv("PNAM_GPU") : "1";
    size_t epochs = 0;
    bool json = false;
    for (size_t i = 1; i < args.size() && command != "new"; i++)    // new reads its own
    {
        const std::string option = args[i];
        if (option == "--json" && command == "check")
        {
            json = true;
            continue;
        }
        const bool training = command == "train";
        const bool known = (option == "--data" && command != "watch") || (training && (option == "--epochs"
            || option == "--gpus" || option == "--check" || option == "--measure" || option == "--order" || option == "--model"));
        if (!known || i + 1 == args.size())
        {
            if (option == "--set" || option == "--skip-start")
                std::fprintf(stderr, "%s only works while a job is being made (bolt new, or bolt train with two WAVs): this one has its %s in job.json\n",
                    option.c_str(), option == "--set" ? "recipe" : "train_range");
            else
                std::fprintf(stderr, known ? "%s: missing value\n" : "unknown option: %s\n", option.c_str());
            return Usage();
        }
        const std::string value = args[++i];
        if (option == "--epochs" || option == "--gpus")
        {
            if (value.empty() || value.size() > 7 || value.find_first_not_of("0123456789") != std::string::npos || std::stoul(value) == 0
                || (option == "--gpus" && value != "1" && value != "2"))
            {
                std::fprintf(stderr, "%s: invalid value \"%s\"\n", option.c_str(), value.c_str());
                return Usage();
            }
            if (option == "--epochs")
                epochs = std::stoul(value);
            else
                gpus = value;
        }
        else
            (option == "--check" ? stepsDir : option == "--measure" ? measure : option == "--order" ? orderPath
                : option == "--model" ? modelPath : dataDir) = value;
    }

    bool started = false;    // from here on an error is also written to progress.json
    try
    {
        if (command == "new")
            return NewJob(args);
        if (command == "check")
            return CheckJob(path, dataDir, json);
        const pnam::fs::path inner = pnam::fs::is_directory(path / "job") ? path / "job" : path;    // the folder that contains job/
        if (command == "watch")
        {
            Watch(pnam::JobDir(inner));
            return 0;
        }

        std::unique_ptr<pnam::JobLock> lock;
        if (stepsDir.empty() && measure.empty() && modelPath.empty())
        {
            if (const pnam::fs::path dir = pnam::JobDir(path); pnam::fs::is_directory(dir))
            {
                lock = std::make_unique<pnam::JobLock>(dir);    // if it is taken, progress.json belongs to the other one
                started = true;
                pnam::Control::Clear(dir);
            }
        }
        pnam::Job job;
        {
            pnam::Loading loading("loading the captures");
            job = pnam::LoadJob(path, dataDir, pnam::Samples::All, std::ref(loading));
        }
        if (!modelPath.empty())
        {
            pnam::WriteAtomic(pnam::fs::absolute(modelPath), pnam::Json({ { "model", job.payload }, { "shapes", job.shapes } }).dump());
            return 0;
        }
        Trainer trainer(job, pnam::fs::path(argv[0]).parent_path() / "loudness_input.wav", gpus);
        std::printf("%s: %zu captures, %zu validations, batch %zu, NY %zu\n", trainer.DeviceName().c_str(), job.train.size(),
            job.validation.size(), job.batch, job.frames);

        if (!stepsDir.empty())
            Check(job, trainer, stepsDir);
        else if (!measure.empty())
            Report(job, trainer, measure);
        else
        {
            if (!orderPath.empty())
                trainer.order.open(orderPath);
            trainer.Train(epochs ? epochs : job.epochs, pnam::JobDir(path));
        }
        return 0;
    }
    catch (const std::exception& e)
    {
        std::fflush(stdout);
        std::fprintf(stderr, "error: %s\n", e.what());
        if (started)
            pnam::Control::Failed(pnam::JobDir(path), e.what());
        return dynamic_cast<const pnam::JobError*>(&e) ? 3 : 1;
    }
}
