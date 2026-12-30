// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// The .pnam (as ParaNAM Trainer writes it: fast_cpu_training.py and export_metadata.py), loudness and gain for the
// metadata (nam/models/base.py) and the checkpoint to resume from.
#pragma once

#include <charconv>
#include <chrono>
#include <cmath>
#include <ctime>
#include <fstream>
#include <functional>
#include <system_error>
#include <thread>

#include "job.h"
#include "modules.h"
#include "numbers.h"

namespace pnam
{
// Writes to a file next to it and then renames it: a reader never sees a half-written file. Windows does not replace a file that
// another program (a reader, an antivirus, a backup) holds open: it is tried again for as long as patience says
inline void WriteAtomic(const fs::path& path, const std::string& bytes, std::chrono::milliseconds patience = std::chrono::seconds(5))
{
    if (path.has_parent_path())
        fs::create_directories(path.parent_path());
    fs::path temp = path;
    temp += ".tmp";
    {
        std::ofstream file(temp, std::ios::binary);
        file.write(bytes.data(), (std::streamsize)bytes.size());
        if (!file)
            throw std::runtime_error("cannot write: " + temp.string());
    }
    const auto end = std::chrono::steady_clock::now() + patience;
    std::error_code error;
    for (fs::rename(temp, path, error); error; fs::rename(temp, path, error))
    {
#if defined(_WIN32)
        if (std::chrono::steady_clock::now() < end)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }
#endif
        throw fs::filesystem_error("cannot replace the file (does another program hold it open?)", path, error);
    }
}

// Output of the model for any input, preceded by silence: as long as the input
using Render = std::function<Vector(const Vector&)>;

struct Level
{
    double loudness = -INFINITY, gain = 0;
};

// K-weighted level (BS.1770-4) of the 7 bursts of the stimulus, averaged in dB, + 3 dB
inline double BurstLoudness(const Vector& y)
{
    static const double sos[2][6] = {
        { 1.53512485958697, -2.69169618940638, 1.19839281085285, 1.0, -1.69065929318241, 0.73248077421585 },
        { 1.0, -2.0, 1.0, 1.0, -1.99004745483398, 0.99007225036621 } };
    std::vector<double> signal(y.begin(), y.end());

    for (const auto& s : sos)
    {
        double z1 = 0, z2 = 0;
        for (double& x : signal)
        {
            const double out = s[0] * x + z1;
            z1 = s[1] * x - s[4] * out + z2;
            z2 = s[2] * x - s[5] * out;
            x = out;
        }
    }

    const size_t burst = signal.size() / 7, trim = std::min<size_t>(1440, burst / 4);
    double total = 0;
    for (size_t b = 0; b < 7; b++)
    {
        double sum = 0;
        for (size_t i = b * burst + trim; i < (b + 1) * burst - trim; i++)
            sum += signal[i] * signal[i];
        if (!(sum > 0))
            return -INFINITY;
        total += -0.691 + 10 * std::log10(sum / (double)(burst - 2 * trim));
    }
    return total / 7 + 3.0;
}

// stimulus: resources/loudness_input.wav; render: the model at its default controls
inline Level Measure(const Vector& stimulus, const Render& render)
{
    Level level;
    double sum = 0, last = 0;

    for (int i = 0; i <= 10; i++)
    {
        Vector x(stimulus);
        const float gain = (float)(i / 10.0);
        for (float& value : x)
            value *= gain;
        const double loudness = BurstLoudness(render(x));
        const double amplitude = std::isinf(loudness) ? 0.0 : std::pow(10.0, loudness / 20.0);
        sum += amplitude;
        last = amplitude;
        if (i == 10)
            level.loudness = loudness;
    }

    // 0 = linear gain ("triangle"), 1 = fully compressed ("square")
    const double highest = last * 11, lowest = 0.5 * highest, range = highest - lowest;
    if (std::isfinite(range) && range > 0)
        level.gain = std::clamp((sum - lowest) / range, 0.0, 1.0);
    return level;
}

// The inverse of Chunk(): the weights of a branch from those of a .pnam with the same network
inline void Unpack(const Vector& chunk, Branch& branch, float& headScale)
{
    size_t at = 0;
    auto take = [&](Vector& values)
        {
            if (at + values.size() > chunk.size())
                throw std::runtime_error("weights of another network");
            std::copy_n(chunk.begin() + at, values.size(), values.begin());
            at += values.size();
        };
    take(branch.params[0]);
    headScale = chunk.at(at++);
    for (size_t i = 1; i < branch.params.size(); i++)
        take(branch.params[i]);
    take(branch.anchor);
}

inline Vector NominalControls(const Json& specs)
{
    Json values = Json::object();
    for (const Json& spec : specs)
        values[spec.at("name").get<std::string>()] = spec.at("default");
    return Controls(values, specs);
}

// The weights of a branch as they are in the .pnam: base, head scale, hypernetwork layers, anchor
inline Vector Chunk(const Branch& branch, float headScale)
{
    Vector chunk = branch.params[0];
    chunk.push_back(headScale);
    for (size_t i = 1; i < branch.params.size(); i++)
        chunk.insert(chunk.end(), branch.params[i].begin(), branch.params[i].end());
    chunk.insert(chunk.end(), branch.anchor.begin(), branch.anchor.end());
    return chunk;
}

// The float32 as its shortest decimal (readers get the same bits back, the file stays small)
inline double Compact(float value)
{
    char text[32];
    const auto end = std::to_chars(text, text + sizeof text, value).ptr;
    double result = 0;
    ParseNumber(std::string(text, end), result);
    return result;
}

// The best of a width: weights, epoch (0 = nothing yet) and measurements
struct Best
{
    double esr = INFINITY;
    uint64_t epoch = 0;
    Vector chunk;
    Level level;
    double train = NAN;    // the ESR on Job::trainCheck, if it was measured
};

inline std::string BuildNam(const Job& job, const Best (&best)[2], const Json& maker);

// maker: who trained it (backend, version...), added to metadata.training
inline std::string BuildPnam(const Job& job, const Best (&best)[2], const Json& maker)
{
    if (job.isStatic)
        return BuildNam(job, best, maker);
    Json payload = job.payload;
    const bool packed = job.active[0] && job.active[1];
    const size_t main = job.active[1] ? 1 : 0;
    Vector weights = packed ? best[0].chunk : best[main].chunk;
    if (packed)
        weights.insert(weights.end(), best[1].chunk.begin(), best[1].chunk.end());
    Json& list = payload["weights"] = Json::array();
    for (float value : weights)
        list.push_back(Compact(value));

    Json& metadata = payload["metadata"];
    if (!metadata.is_object())
        metadata = Json::object();
    metadata.update(job.metadata);

    const std::time_t now = std::time(nullptr);
    const std::tm local = *std::localtime(&now);
    metadata["date"] = { { "year", local.tm_year + 1900 }, { "month", local.tm_mon + 1 }, { "day", local.tm_mday },
        { "hour", local.tm_hour }, { "minute", local.tm_min }, { "second", local.tm_sec } };

    auto level = [](Json& target, const Level& level)
        {
            if (!target.is_object())
                target = Json::object();
            target.erase("loudness");
            target.erase("gain");
            if (std::isfinite(level.loudness))
                target["loudness"] = level.loudness;
            target["gain"] = level.gain;
        };
    if (packed)
        for (size_t side = 0; side < 2; side++)
            level(payload["config"]["submodels"][side]["metadata"], best[side].level);
    level(metadata, best[main].level);

    metadata["training"] = { { "optimizer", job.adamW ? "AdamW" : "Adam" },
        { "waveform_loss", WaveformName(job) },
        { "mrstft_weight", job.mrstftWeight },
        { "validation_esr_full", best[1].esr }, { "validation_esr_lite", best[0].esr },
        { "epoch", best[1].epoch }, { "epoch_full", best[1].epoch }, { "epoch_lite", best[0].epoch },
        { "checkpoint_method", SelectionNames[(size_t)job.selection] },
        { "deterministic_training", job.deterministic } };
    if (!job.modules.empty())
        metadata["training"]["modules"] = ModulesJson(job);
    metadata["training"].update(maker);
    if (job.native)
        metadata["training"]["recipe"] = job.advanced;    // the "training" section of Bolt's job
    else
    {
        metadata["training"]["checkpoint_alpha"] = job.advanced.value("checkpoint_alpha", 0.75);
        metadata["training"]["advanced_training"] = job.advanced;
    }
    for (size_t side = 0; side < 2; side++)
        if (std::isfinite(best[side].train))
            metadata["training"][side ? "train_esr_full" : "train_esr_lite"] = best[side].train;
    if (!packed)
    {
        // like ParaNAM Trainer's select_export: only the trained width stays in the file
        Json& training = metadata["training"];
        const std::string name = main ? "full" : "lite", other = main ? "lite" : "full";
        for (const std::string field : { "validation_esr_", "epoch_" })
            training.erase(field + other);
        training["epoch"] = best[main].epoch;
        training["a2_flavor"] = name;
        const Json child = payload.at("config").at("submodels").at(main);
        payload["architecture"] = child.at("architecture");
        payload["config"] = child.at("config");
    }
    return payload.dump();
}

// The static .nam: each width with its own weights; the head scale brings the output back to the level of the capture
inline std::string BuildNam(const Job& job, const Best (&best)[2], const Json& maker)
{
    Json payload = job.payload;
    Json& metadata = payload["metadata"];
    if (!metadata.is_object())
        metadata = Json::object();

    const std::time_t now = std::time(nullptr);
    const std::tm local = *std::localtime(&now);
    const Json date = { { "year", local.tm_year + 1900 }, { "month", local.tm_mon + 1 }, { "day", local.tm_mday },
        { "hour", local.tm_hour }, { "minute", local.tm_min }, { "second", local.tm_sec } };

    auto level = [](Json& target, const Level& level)
        {
            if (std::isfinite(level.loudness))
                target["loudness"] = level.loudness;
            target["gain"] = level.gain;
        };
    const bool packed = job.active[0] && job.active[1];
    const size_t main = job.active[1] ? 1 : 0;
    for (size_t side = 0; side < 2; side++)
    {
        if (!job.active[side])
            continue;
        Json& model = payload["config"]["submodels"][side]["model"];
        Vector weights = best[side].chunk, filterWeights;
        if (job.filter)
        {
            const auto end = weights.end() - 1, begin = end - job.filter->Weights();    // before the head scale
            filterWeights.assign(begin, end);
            weights.erase(begin, end);
        }
        weights.back() = (float)(weights.back() / job.normalization);
        Json& list = model["weights"] = Json::array();
        for (float value : weights)
            list.push_back(Compact(value));
        model["config"]["head_scale"] = Compact(weights.back());
        if (job.filter)
            model = Json(job.filter->Join(model, filterWeights));
        if (!model["metadata"].is_object())
            model["metadata"] = Json::object();
        model["metadata"]["date"] = date;
        level(model["metadata"], best[side].level);
    }
    metadata["date"] = date;
    level(metadata, best[main].level);
    const std::string name = main ? "full" : "lite";
    Json& training = metadata["training"] = { { "optimizer", job.adamW ? "AdamW" : "Adam" }, { "waveform_loss", "mse" },
        { "mrstft_weight", job.mrstftWeight }, { "validation_reference", name },
        { "validation_esr", best[main].esr }, { "epoch", best[main].epoch }, { "checkpoint_method", "validation" } };
    if (!job.modules.empty())
        training["modules"] = ModulesJson(job);
    training.update(maker);
    for (size_t side = 0; side < 2; side++)
        if (job.active[side])
        {
            training[side ? "validation_esr_full" : "validation_esr_lite"] = best[side].esr;
            training[side ? "epoch_full" : "epoch_lite"] = best[side].epoch;
        }
    if (job.native)
        training["recipe"] = job.advanced;    // the "training" section of Bolt's job
    if (packed)
        return payload.dump();
    // like ParaNAM Trainer's select_export: only the trained width stays, as an ordinary .nam
    training["a2_flavor"] = name;
    Json model = payload.at("config").at("submodels").at(main).at("model");
    model["metadata"].update(metadata);
    return model.dump();
}

// ---- checkpoint: written at the end of each epoch, binary, readable only by this program on the same job

struct Writer
{
    std::string bytes;
    void Raw(const void* p, size_t n) { bytes.append((const char*)p, n); }
    template <typename T> void Value(const T& value) { Raw(&value, sizeof value); }
    void Floats(const Vector& v)
    {
        Value((uint64_t)v.size());
        Raw(v.data(), v.size() * sizeof(float));
    }
};

constexpr uint64_t CheckpointTrainEsr = 0x524553454e4152;    // after the rest, only if the job measures the ESR on the training captures
constexpr uint64_t CheckpointV1 = 0x31304d414e50, CheckpointV2 = 0x32304d414e50;    // "PNAM01", "PNAM02"

struct Reader
{
    std::string bytes;
    size_t at = 0;
    void Raw(void* p, size_t n)
    {
        if (at + n > bytes.size())
            throw std::runtime_error("truncated checkpoint");
        std::memcpy(p, bytes.data() + at, n);
        at += n;
    }
    template <typename T> void Value(T& value) { Raw(&value, sizeof value); }
    // Start of the file: fingerprints of the network and of the validations (0 = not written, in first-version checkpoints)
    std::pair<uint64_t, uint64_t> Header()
    {
        uint64_t magic = 0, network = 0, validation = 0;
        Value(magic);
        Require(magic == CheckpointV1 || magic == CheckpointV2, "checkpoint in another format");
        if (magic == CheckpointV2)
            Value(network), Value(validation);
        return { network, validation };
    }
    // With expected != 0 the length must match (same job)
    void Floats(Vector& v, size_t expected = 0)
    {
        uint64_t size = 0;
        Value(size);
        if ((expected && size != expected) || size > bytes.size())
            throw std::runtime_error("checkpoint of another job");
        v.resize(size);
        Raw(v.data(), size * sizeof(float));
    }
};
}
