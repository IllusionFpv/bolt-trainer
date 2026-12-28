// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// The training job (Job), the WAV captures and the reader for the job of ParaNAM Trainer's native worker (spec.json +
// fast-cpu-template.json, as written by virtualforge's scripts/train_pc/vulkan_job.py). Bolt's own job.json is in bolt_job.h.
// What we cannot do is rejected, not ignored.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "json.hpp"

#include "hypernet.h"

namespace pnam
{
using Json = nlohmann::json;
namespace fs = std::filesystem;

inline Json ReadJson(const fs::path& path)
{
    std::ifstream file(path);
    if (!file)
        throw std::runtime_error("cannot read: " + path.string());
    return Json::parse(file);
}

inline void Require(bool condition, const std::string& what)
{
    if (!condition)
        throw std::runtime_error("not supported: " + what);
}

// Format and length of a WAV without reading its samples
struct WavInfo
{
    uint32_t format = 0, channels = 0, rate = 0, bits = 0;
    size_t frames = 0;
    bool Readable() const { return channels == 1 && ((format == 1 && (bits == 16 || bits == 24 || bits == 32)) || (format == 3 && bits == 32)); }
};

inline WavInfo ProbeWav(const fs::path& path)
{
    std::ifstream file(path, std::ios::binary);
    Require((bool)file, "not found: " + path.string());
    const uint64_t total = fs::file_size(path);
    uint8_t head[40] = {};
    auto u16 = [&](size_t at) { return (uint32_t)head[at] | ((uint32_t)head[at + 1] << 8); };
    auto u32 = [&](size_t at) { return u16(at) | (u16(at + 2) << 16); };
    file.read((char*)head, 12);
    Require(file && !std::memcmp(head, "RIFF", 4) && !std::memcmp(head + 8, "WAVE", 4), "not a WAV: " + path.string());

    WavInfo info;
    for (uint64_t at = 12; at + 8 <= total;)
    {
        file.seekg((std::streamoff)at);
        file.read((char*)head, 8);
        const uint64_t size = u32(4), body = at + 8;
        if (!std::memcmp(head, "fmt ", 4))
        {
            std::memset(head, 0, sizeof head);
            file.read((char*)head, (std::streamsize)std::min<uint64_t>(size, sizeof head));
            info.format = u16(0) == 0xfffe ? u16(24) : u16(0);
            info.channels = u16(2);
            info.rate = u32(4);
            info.bits = u16(14);
            file.clear();
        }
        else if (!std::memcmp(head, "data", 4))
        {
            Require(info.bits >= 8 && info.channels > 0, "WAV without a format: " + path.string());
            info.frames = (size_t)(std::min(size, total - body) / (info.bits / 8 * info.channels));
            return info;
        }
        at = body + size + (size & 1);
    }
    throw std::runtime_error("WAV without data: " + path.string());
}

// Mono WAV, 16/24/32-bit PCM or 32-bit float
inline Vector ReadWav(const fs::path& path, int rate)
{
    std::ifstream file(path, std::ios::binary);
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    auto u16 = [&](size_t at) { return (uint32_t)bytes[at] | ((uint32_t)bytes[at + 1] << 8); };
    auto u32 = [&](size_t at) { return u16(at) | (u16(at + 2) << 16); };
    Require(bytes.size() > 44 && !std::memcmp(bytes.data(), "RIFF", 4) && !std::memcmp(bytes.data() + 8, "WAVE", 4), "not a WAV: " + path.string());

    uint32_t format = 0, channels = 0, sampleRate = 0, bits = 0;

    for (size_t at = 12; at + 8 <= bytes.size();)
    {
        const size_t size = u32(at + 4), body = at + 8;

        if (!std::memcmp(&bytes[at], "fmt ", 4))
        {
            format = u16(body);
            channels = u16(body + 2);
            sampleRate = u32(body + 4);
            bits = u16(body + 14);
            if (format == 0xfffe)
                format = u16(body + 24);
        }
        else if (!std::memcmp(&bytes[at], "data", 4))
        {
            Require(channels == 1 && sampleRate == (uint32_t)rate, "WAV not mono or with another sample rate: " + path.string());
            const size_t width = bits / 8, count = std::min(size, bytes.size() - body) / width;
            Vector samples(count);

            for (size_t i = 0; i < count; i++)
            {
                const uint8_t* p = &bytes[body + i * width];
                if (format == 1 && bits == 16)
                    samples[i] = (float)(int16_t)(p[0] | (p[1] << 8)) / 32768.0f;
                else if (format == 1 && bits == 24)
                    samples[i] = (float)((int32_t)(((uint32_t)p[0] << 8) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 24)) >> 8) / 8388608.0f;
                else if (format == 1 && bits == 32)
                    samples[i] = (float)(int32_t)u32(body + i * width) / 2147483648.0f;
                else if (format == 3 && bits == 32)
                    std::memcpy(&samples[i], p, 4);
                else
                    Require(false, "WAV format of " + path.string());
            }
            return samples;
        }
        at = body + size + (size & 1);
    }
    throw std::runtime_error("WAV without data: " + path.string());
}

struct Capture
{
    fs::path inputPath;
    Vector input, target;    // already trimmed and aligned
    Vector controls;
    double mseScale = 1;     // times 2/(samples in the batch): the waveform error
    double emphScale = 0;    // ESR: the weight of the pre-emphasized error (0 = MSE)
    bool synthetic = false;
};

struct Job
{
    // Bolt's job (job.json): its own output file names; false = ParaNAM Trainer's job, with the files its followers look for
    bool native = false;
    // Fingerprints of network and controls, and of the validations: resuming compares them with the checkpoint (0 = unknown)
    uint64_t signature = 0, validationSignature = 0;
    std::vector<Capture> train, validation;
    Json payload;            // the model with the initial weights, for the .pnam
    Json shapes;             // hypernetwork tensors of each network
    bool active[2] = { true, true };    // [Lite, Full]: which ones are trained and exported
    Json metadata;           // spec.model.metadata
    Json advanced;           // the recipe, as written in the job (for the model's metadata)
    int sampleRate = 48000;
    // Static (.nam): one capture, Full and Lite with their own weights, output brought to -18 dBFS, learning rate decaying every epoch
    bool isStatic = false;
    double normalization = 1;
    std::vector<std::pair<size_t, size_t>> inactive[2];    // base weights Adam must not touch
    Branch branches[2];      // Lite, Full
    float headScale[2];
    size_t batch = 16, frames = 8192, epochs = 100;
    double audioRate = 0.004, hyperRate = 0.001, decay = 0, clip = 0, mrstftWeight = 0;
    bool spectralConvergence = true;    // in the MRSTFT, besides the log magnitude
    double audioGamma = 1, hyperGamma = 1;    // learning rate decay, every stepSize updates
    double audioStepSize = 1, hyperStepSize = 1;    // may be fractional
    std::string waveform = "mse";
    double preEmphasis = 0.85, rawWeight = 1, floorDb = 30, lossScale = 1;    // dual_file_esr only
    double levelExponent = 0;    // weight of each capture for its level (0 = none)
    bool muteReference = false;  // synthetic silent captures count as if they were at -18 dBFS
    uint32_t seed = 938;
    bool half = false;    // 16-bit activations and layer gradients
};

// The positions of a switch, in order: "options" (as the .pnam writes them) or "enum_names"
inline std::vector<std::string> Positions(const Json& spec)
{
    if (!spec.contains("options") || spec.at("options").is_null())
        return spec.at("enum_names").get<std::vector<std::string>>();
    std::vector<std::pair<int, std::string>> found;
    for (const Json& option : spec.at("options"))
        found.push_back({ option.at("value").get<int>(), option.at("name").get<std::string>() });
    std::sort(found.begin(), found.end());
    std::vector<std::string> names;
    for (const auto& [value, name] : found)
        names.push_back(name);
    return names;
}

inline Vector Controls(const Json& values, const Json& specs)
{
    Vector result;
    for (const Json& spec : specs)
    {
        const Json& raw = values.at(spec.at("name").get<std::string>());
        if (spec.value("type", "continuous") == "switch")
        {
            const std::vector<std::string> names = Positions(spec);
            size_t index = 0;
            if (raw.is_string())
                index = std::find(names.begin(), names.end(), raw.get<std::string>()) - names.begin();
            else
                index = (size_t)raw.get<double>();
            Require(index < names.size(), "switch position");
            for (size_t i = 0; i < names.size(); i++)
                result.push_back(i == index ? 1.0f : 0.0f);
        }
        else
        {
            const double low = spec.at("min"), high = spec.at("max");
            const double v = (raw.get<double>() - low) / (high - low);
            const bool unit = spec.contains("normalization") && spec.at("normalization") == "min_max_unit";
            result.push_back((float)(unit ? v : 2 * v - 1));
        }
    }
    return result;
}

// Start and end of the part to use, like Python slices: negative seconds count from the end
inline std::pair<long long, long long> Bounds(const Json& row, long long length, int rate)
{
    auto at = [&](const char* key, long long fallback)
        {
            const std::string seconds = std::string(key) + "_seconds", samples = std::string(key) + "_samples";
            long long value = fallback;
            if (row.contains(samples) && !row.at(samples).is_null())
                value = row.at(samples);
            else if (row.contains(seconds) && !row.at(seconds).is_null())
                value = std::llround(rate * row.at(seconds).get<double>());
            if (value < 0)
                value += length;
            return std::clamp<long long>(value, 0, length);
        };
    const long long start = at("start", 0);
    return { start, std::max(start, at("stop", length)) };
}

inline Capture LoadCapture(const Json& row, const Json& specs, int rate, const fs::path& dataDir)
{
    auto path = [&](const char* key)
        {
            const fs::path p = fs::u8path(row.at(key).get<std::string>());
            return dataDir.empty() ? p : dataDir / p.filename();
        };
    Capture capture;
    capture.inputPath = path("x_path");
    Vector x = ReadWav(capture.inputPath, rate), y = ReadWav(path("y_path"), rate);
    Require(x.size() == y.size(), "input and output have different lengths");

    const auto [start, stop] = Bounds(row, (long long)x.size(), rate);
    x = Vector(x.begin() + start, x.begin() + stop);
    y = Vector(y.begin() + start, y.begin() + stop);

    const double delayValue = row.value("delay", 0.0);
    const long long delay = (long long)delayValue;
    Require((double)delay == delayValue, "fractional alignment");
    if (delay > 0)
    {
        x.resize(x.size() - delay);
        y.erase(y.begin(), y.begin() + delay);
    }
    else if (delay < 0)
    {
        x.erase(x.begin(), x.begin() - delay);
        y.resize(y.size() + delay);
    }

    const float gain = (float)std::pow(10.0, row.value("input_gain", 0.0) / 20.0), scale = (float)row.value("y_scale", 1.0);
    for (float& value : x)
        value *= gain;
    for (float& value : y)
        value *= scale;

    capture.input = std::move(x);
    capture.target = std::move(y);
    capture.controls = Controls(row.at("params"), specs);
    return capture;
}

inline Branch LoadBranch(const Json& payload, size_t index, const Json& shapes, float& headScale)
{
    const Json& sub = payload.at("config").at("submodels").at(index);
    const size_t offset = sub.at("weight_offset"), weightCount = sub.at("weight_count"), count = sub.at("base_weight_count");
    const Json& all = payload.at("weights");
    Vector flat(weightCount);
    for (size_t i = 0; i < weightCount; i++)
        flat[i] = (float)all.at(offset + i).get<double>();

    Branch branch;
    headScale = flat[count - 1];
    branch.params.emplace_back(flat.begin(), flat.begin() + count - 1);

    size_t at = count;
    const Json& tensors = shapes.at(index);
    for (size_t i = 0; i < tensors.size(); i++)
    {
        size_t size = 1;
        for (const Json& n : tensors[i])
            size *= n.get<size_t>();
        branch.params.emplace_back(flat.begin() + at, flat.begin() + at + size);
        at += size;
        if (i % 2 == 0)
        {
            if (i == 0)
                branch.widths.push_back(tensors[i][1]);
            branch.widths.push_back(tensors[i][0]);
        }
    }
    branch.anchor.assign(flat.begin() + at, flat.end());

    const Json& hypernet = sub.at("config").at("hypernet");
    const Json& activation = hypernet.at("activation");
    const std::string name = activation.is_string() ? activation.get<std::string>() : activation.at("name").get<std::string>();
    Require(name == "LeakyReLU" || name == "ReLU", "hypernetwork activation " + name);
    branch.slope = name == "ReLU" ? 0.0f : (activation.is_object() ? activation.value("negative_slope", 0.01f) : 0.01f);

    const Json& map = hypernet.at("delta_map");
    for (const Json& t : map.is_object() ? map.at("targets") : map)
    {
        Target target;
        target.lowRank = t.at("mode") != "full";
        target.offset = t.at("export_offset");
        target.count = t.at("numel");
        if (target.lowRank)
        {
            target.rank = t.at("rank");
            target.out = t.at("out_features");
            target.rest = t.at("rest_features");
            Require(target.out * target.rest == target.count, "low-rank target");
        }
        branch.targets.push_back(target);
    }
    Require(branch.Positions() == branch.anchor.size(), "hypernetwork outputs do not match the targets");
    return branch;
}

// Like the worker's file_energies + waveform_gradient: each real capture divided by its energy (whole and
// pre-emphasized), with a floor at floor_db below the median; synthetic silent captures stay unweighted MSE
inline void DualFileEsr(Job& job)
{
    const float pre = (float)job.preEmphasis;
    std::vector<std::pair<double, double>> energies(job.train.size());
    std::vector<double> raw;

    for (size_t c = 0; c < job.train.size(); c++)
    {
        if (job.train[c].synthetic)
            continue;
        const Vector& y = job.train[c].target;
        double total = 0, emphasized = 0;
        for (float value : y)
            total += (double)value * value;
        for (size_t i = 1; i < y.size(); i++)
        {
            const float value = y[i] - pre * y[i - 1];
            emphasized += (double)value * value;
        }
        energies[c] = { total / (double)y.size(), emphasized / (double)(y.size() - 1) };
        Require(energies[c].first > 0 && energies[c].second > 0, "dual_file_esr: a real capture is silent");
        raw.push_back(energies[c].first);
    }
    std::sort(raw.begin(), raw.end());
    Require(!raw.empty(), "dual_file_esr without real captures");
    const double floor = raw[(raw.size() - 1) / 2] * std::pow(10.0, -job.floorDb / 10.0);

    for (size_t c = 0; c < job.train.size(); c++)
    {
        Capture& capture = job.train[c];
        if (capture.synthetic)
        {
            capture.mseScale = 1;
            continue;
        }
        const double lift = std::max(1.0, floor / energies[c].first);
        const double scale = capture.mseScale * job.lossScale;
        capture.mseScale = job.rawWeight * scale / (energies[c].first * lift);
        capture.emphScale = scale / (energies[c].second * lift);
    }
}

// The loss weights of each training capture, once the data is loaded
inline void WeighCaptures(Job& job)
{
    if (job.levelExponent != 0)
        for (Capture& capture : job.train)
        {
            double total = 0;
            for (float value : capture.target)
                total += (double)value * value;
            total /= (double)capture.target.size();
            const double reference = std::pow(10.0, -1.8);
            if (capture.synthetic && job.muteReference)
                total = reference;
            capture.mseScale = std::pow(reference / std::max(total, std::pow(10.0, -5.8)), job.levelExponent / 2);
        }
    if (job.waveform == "dual_file_esr")
        DualFileEsr(job);
}

// Static: the capture brought to -18 dBFS, so that the learning rate suits any level. BuildNam() puts the level back
inline void NormalizeStatic(Job& job)
{
    Require(job.train.size() == 1 && job.waveform == "mse", "static: a single capture, mse loss");
    double total = 0;
    for (float value : job.train[0].target)
        total += (double)value * value;
    Require(total > 0, "silent static capture");
    job.normalization = std::pow(10.0, -18.0 / 20.0) / std::sqrt(total / (double)job.train[0].target.size());
    for (std::vector<Capture>* split : { &job.train, &job.validation })
        for (Capture& capture : *split)
            for (float& value : capture.target)
                value *= (float)job.normalization;
}

// A static network: weights in the .nam order, the head scale last
inline void LoadStaticBranch(Job& job, size_t side, const Json& weights)
{
    Vector flat;
    for (const Json& value : weights)
        flat.push_back((float)value.get<double>());
    job.headScale[side] = flat.back();
    flat.pop_back();
    job.branches[side].params = { std::move(flat) };
}

// True if an "activation" in there (a name, an object, or a list per layer) is not LeakyReLU. The hypernetwork has its own
inline bool OtherActivation(const Json& config)
{
    auto other = [](const Json& value)
        {
            const Json name = value.is_object() ? value.value("type", value.value("name", Json())) : value;
            return !name.is_null() && name != "LeakyReLU";
        };
    if (config.is_object())
    {
        for (const auto& [key, value] : config.items())
        {
            if (key == "hypernet")
                continue;
            if (key == "activation" ? (value.is_array() ? std::any_of(value.begin(), value.end(), other) : other(value)) : OtherActivation(value))
                return true;
        }
        return false;
    }
    return config.is_array() && std::any_of(config.begin(), config.end(), [](const Json& item) { return item.is_structured() && OtherActivation(item); });
}

// The settings of ParaNAM Trainer that change the training and Bolt does not have: refused, never left out in silence
// (check_nonfinite_gradients is not among them: Bolt always does it). They
// are looked for both among the settings and where ParaNAM Trainer writes the value its engines read
inline void RefuseUnsupported(const Json& spec, const Json& payload)
{
    const Json& learning = spec.at("learning");
    const Json& model = spec.at("model");
    const Json& options = spec.at("preferences").at("advanced_training");
    const Json loss = model.value("loss", Json::object()), trainer = learning.value("trainer", Json::object());
    const Json net = model.value("net", Json::object()).value("config", Json::object());
    auto on = [](const Json& from, const char* key) { return from.contains(key) && from[key].is_boolean() && from[key].get<bool>(); };
    auto off = [](const Json& from, const char* key) { return from.contains(key) && from[key].is_boolean() && !from[key].get<bool>(); };
    auto number = [](const Json& from, const char* key, double otherwise) { return from.contains(key) && from[key].is_number() ? from[key].get<double>() : otherwise; };

    std::vector<std::string> found;
    auto refuse = [&](bool wanted, const char* what) { if (wanted) found.push_back(what); };
    refuse((options.contains("a2_activation") && options["a2_activation"] != "LeakyReLU") || OtherActivation(net)
        || OtherActivation(payload.value("config", Json::object())), "a2_activation (only LeakyReLU)");
    refuse(number(options, "trainable_ir_taps", 0) != 0 || number(net, "trainable_ir_taps", 0) != 0, "trainable_ir_taps");
    refuse(options.value("branch_loss_reduction", "sum") != "sum" || loss.value("training_recipe", "a2") == "legacy", "branch_loss_reduction (only sum)");
    refuse(on(options, "deterministic_training") || on(trainer, "deterministic"), "deterministic_training");
    if (number(loss, "mrstft_weight", 0) != 0)    // without the MRSTFT these two mean nothing
    {
        refuse(number(options, "mrstft_floor_dbfs", -300) > -300 || number(loss, "mrstft_floor_dbfs", -300) > -300, "mrstft_floor_dbfs");
        refuse(off(options, "mrstft_spectral_convergence") || off(loss, "mrstft_spectral_convergence"), "mrstft_spectral_convergence off");
    }
    std::string all;
    for (const std::string& name : found)
        all += (all.empty() ? "" : ", ") + name;
    Require(found.empty(), all);
}

// How much of the captures to load: nothing (only their number, the WAVs may even be gone), a check of the files, all of it
enum class Samples { None, Check, All };

using LoadProgress = std::function<void(size_t done, size_t total)>;    // called after each capture

inline Job LoadParanamJob(const fs::path& jobDir, const fs::path& dataDir, Samples samples = Samples::All, const LoadProgress& progress = {})
{
    const Json spec = ReadJson(jobDir / "spec.json"), tmpl = ReadJson(jobDir / "fast-cpu-template.json");
    const Json& payload = tmpl.at("model");
    const Json& learning = spec.at("learning");
    const Json& model = spec.at("model");
    const Json& preferences = spec.at("preferences");
    const Json& options = preferences.at("advanced_training");
    Job job;

    job.isStatic = payload.at("architecture") == "SlimmableContainer";
    Require(job.isStatic || (payload.at("architecture") == "ParametricSlimmableContainer" && tmpl.at("layout").empty()),
        "only HyperA2 and static A2");
    if (samples != Samples::None)    // bolt watch only looks: it may be a training of ParaNAM Trainer itself
        RefuseUnsupported(spec, payload);
    job.waveform = learning.value("waveform_loss", "mse");
    Require(job.waveform == "mse" || job.waveform == "dual_file_esr", "waveform_loss " + job.waveform + " (only mse and dual_file_esr)");
    job.preEmphasis = learning.value("dual_pre_emphasis", 0.85);
    job.floorDb = learning.value("dual_floor_db", 30.0);
    job.rawWeight = learning.value("dual_raw_weight", 1.0);
    job.lossScale = learning.value("waveform_loss_scale", 1.0);
    if (learning.value("rms_loss_normalization", false))
        job.levelExponent = learning.value("rms_loss_normalization_exponent", 2.0);
    job.muteReference = learning.value("synthetic_mute_reference_rms", false);
    Require(options.value("optimizer", "Adam") == "Adam", "only Adam");
    Require(!learning.value("snr_weighted_loss_normalization", false), "snr_weighted_loss_normalization");
    Require(options.value("checkpoint_method", "validation") == "validation", "checkpoint_method (only validation)");
    const std::string flavor = options.value("a2_flavor", "packed");    // widths to train
    Require(flavor == "packed" || flavor == "full" || flavor == "lite", "a2_flavor " + flavor);
    job.active[0] = flavor != "full";    // Lite
    job.active[1] = flavor != "lite";    // Full

    job.payload = payload;
    job.shapes = tmpl.value("shapes", Json::array());
    job.metadata = model.value("metadata", Json::object());
    job.advanced = options;
    for (size_t i = 0; i < 2; i++)
    {
        if (!job.isStatic)
        {
            job.branches[i] = LoadBranch(payload, i, tmpl.at("shapes"), job.headScale[i]);
            continue;
        }
        LoadStaticBranch(job, i, payload.at("config").at("submodels").at(i).at("model").at("weights"));
        if (tmpl.contains("inactive_adam_spans"))
            for (const Json& span : tmpl.at("inactive_adam_spans").at(i))
            {
                job.inactive[i].push_back({ span.at(0).get<size_t>(), span.at(1).get<size_t>() });
                Require(job.inactive[i].back().second <= job.branches[i].params[0].size(), "inactive_adam_spans");
            }
    }

    job.batch = preferences.at("batch_size");
    job.epochs = preferences.at("epochs");
    job.frames = options.at("ny");
    job.half = options.value("fast_cpu_vulkan_16bit", false);
    job.audioRate = options.at("learning_rate");
    job.hyperRate = options.value("hypernetwork_learning_rate", job.audioRate);
    job.decay = model.at("optimizer").value("weight_decay", 0.0);
    const Json trainer = learning.value("trainer", Json::object());    // like the worker
    job.clip = trainer.contains("gradient_clip_val") && !trainer.at("gradient_clip_val").is_null()
        ? trainer.at("gradient_clip_val").get<double>() : 0.0;
    job.mrstftWeight = model.at("loss").value("mrstft_weight", 0.0);
    job.seed = learning.value("seed", 938);

    if (job.isStatic)
    {
        const Json& scheduler = model.at("lr_scheduler");
        Require(scheduler.at("class") == "ExponentialLR", "static lr_scheduler (only ExponentialLR)");
        job.audioGamma = scheduler.at("kwargs").at("gamma");
    }
    else if (model.contains("lr_scheduler") && !model.at("lr_scheduler").is_null())
    {
        const Json& scheduler = model.at("lr_scheduler");
        Require(scheduler.at("class") == "IndependentGroupLR", "lr_scheduler " + scheduler.at("class").get<std::string>());
        auto read = [&](const char* group, double& gamma, double& size)
            {
                const Json& g = scheduler.at("kwargs").at(group);
                Require(g.at("interval") == "step", "learning rate per epoch");
                gamma = g.at("gamma");
                size = g.value("step_size", 1.0);
            };
        read("audio", job.audioGamma, job.audioStepSize);
        read("hypernetwork", job.hyperGamma, job.hyperStepSize);
    }

    const int rate = payload.at("sample_rate").get<int>();
    job.sampleRate = rate;
    const Json specs = payload.at("config").value("params", Json::array());
    const Json common = spec.at("data").value("common", Json::object());
    std::set<size_t> synthetic;
    for (const Json& i : learning.value("synthetic_mute_train_indices", Json::array()))
        synthetic.insert(i.get<size_t>());

    size_t done = 0;
    const size_t total = spec.at("data").at("train").size() + spec.at("data").at("validation").size();
    for (const char* split : { "train", "validation" })
    {
        const bool training = std::string(split) == "train";
        std::set<size_t> excluded;
        if (!training)
            for (const Json& i : learning.value("synthetic_mute_validation_indices", Json::array()))
                excluded.insert(i.get<size_t>());

        size_t index = 0;
        for (const Json& item : spec.at("data").at(split))
        {
            done++;
            if (excluded.count(index++))
                continue;
            if (samples == Samples::None)
            {
                (training ? job.train : job.validation).emplace_back();
                continue;
            }
            Json row = common;
            row.update(item);
            Capture capture = LoadCapture(row, specs, rate, dataDir);
            Require(job.isStatic || capture.controls.size() == job.branches[0].widths.front(), "number of controls");

            if (training)
            {
                capture.synthetic = synthetic.count(index - 1) != 0;
                job.train.push_back(std::move(capture));
            }
            else
                job.validation.push_back(std::move(capture));
            if (progress)
                progress(done, total);
        }
    }
    if (samples == Samples::None)
        return job;
    if (job.isStatic)
    {
        NormalizeStatic(job);
        job.metadata = payload.value("metadata", Json::object());
    }
    WeighCaptures(job);
    return job;
}
}
