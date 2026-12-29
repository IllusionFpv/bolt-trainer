// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// The WAV captures and the reader for the job of ParaNAM Trainer's native worker (spec.json +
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

#include "job_data.h"
#include "network.h"
#include "conditioner.h"
#include "filter.h"
#include "loss.h"
#include "modules.h"

namespace pnam
{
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

// How many numbers Controls() makes
inline size_t InputCount(const Json& specs)
{
    size_t count = 0;
    for (const Json& spec : specs)
        count += spec.value("type", "continuous") == "switch" ? Positions(spec).size() : 1;
    return count;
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

// The last files read, for captures one after the other that use the same ones
struct LastWavs
{
    fs::path paths[2];
    Vector samples[2];

    const Vector& Get(size_t which, const fs::path& path, int rate)
    {
        if (paths[which] != path)
        {
            paths[which].clear();
            samples[which] = ReadWav(path, rate);
            paths[which] = path;
        }
        return samples[which];
    }
};

inline Capture LoadCapture(const Json& row, const Json& specs, int rate, const fs::path& dataDir, LastWavs* last = nullptr)
{
    auto path = [&](const char* key)
        {
            const fs::path p = fs::u8path(row.at(key).get<std::string>());
            return dataDir.empty() ? p : dataDir / p.filename();
        };
    Capture capture;
    capture.inputPath = path("x_path");
    LastWavs own;
    LastWavs& wavs = last ? *last : own;
    const Vector& allX = wavs.Get(0, capture.inputPath, rate);
    const Vector& allY = wavs.Get(1, path("y_path"), rate);
    Require(allX.size() == allY.size(), "input and output have different lengths");

    const auto [start, stop] = Bounds(row, (long long)allX.size(), rate);
    Vector x(allX.begin() + start, allX.begin() + stop), y(allY.begin() + start, allY.begin() + stop);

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

// The names of every "activation" in there (a name, an object, or a list per layer). The hypernetwork has its own
inline void ListActivations(const Json& config, std::set<std::string>& names)
{
    auto add = [&](const Json& value)
        {
            const Json name = value.is_object() ? value.value("type", value.value("name", Json())) : value;
            if (!name.is_null())
                names.insert(name.is_string() ? name.get<std::string>() : name.dump());
        };
    if (config.is_array())
        for (const Json& item : config)
            ListActivations(item, names);
    if (!config.is_object())
        return;
    for (const auto& [key, value] : config.items())
        if (key == "activation" && value.is_array())
            std::for_each(value.begin(), value.end(), add);
        else if (key == "activation")
            add(value);
        else if (key != "hypernet")
            ListActivations(value, names);
}

// The activation of the layers in a job of ParaNAM Trainer: the setting, the network and the template must say the same.
// Empty: LeakyReLU
inline std::set<std::string> LayerActivations(const Json& spec, const Json& payload)
{
    std::set<std::string> names;
    const Json& options = spec.at("preferences").at("advanced_training");
    if (options.contains("a2_activation"))
        ListActivations({ { "activation", options["a2_activation"] } }, names);
    ListActivations(spec.at("model").value("net", Json::object()).value("config", Json::object()), names);
    ListActivations(payload.value("config", Json::object()), names);
    return names;
}

// The settings of ParaNAM Trainer that change the training and Bolt does not have: refused, never left out in silence
// (check_nonfinite_gradients is not among them: Bolt always does it). They
// are looked for both among the settings and where ParaNAM Trainer writes the value its engines read
inline void RefuseUnsupported(const Json& spec, const Json& payload)
{
    const Json& learning = spec.at("learning");
    const Json& model = spec.at("model");
    const Json& options = spec.at("preferences").at("advanced_training");
    const Json loss = model.value("loss", Json::object());
    const Json net = model.value("net", Json::object()).value("config", Json::object());
    auto number = [](const Json& from, const char* key, double otherwise) { return from.contains(key) && from[key].is_number() ? from[key].get<double>() : otherwise; };

    std::vector<std::string> found;
    auto refuse = [&](bool wanted, const char* what) { if (wanted) found.push_back(what); };
    const std::set<std::string> activations = LayerActivations(spec, payload);
    refuse(activations.size() > 1 || (!activations.empty() && *activations.begin() != "LeakyReLU" && *activations.begin() != "Fasttanh"),
        "a2_activation (LeakyReLU or Fasttanh, the same in the whole job)");
    const Json wanted = learning.value("bolt_modules", Json::object());
    const bool filtered = std::any_of(AllModules().begin(), AllModules().end(),
        [&](const ListedModule& listed) { return listed.module->makeFilter && wanted.contains(listed.name); });
    refuse(!filtered && (number(options, "trainable_ir_taps", 0) != 0 || number(net, "trainable_ir_taps", 0) != 0), "trainable_ir_taps");
    std::string all;
    for (const std::string& name : found)
        all += (all.empty() ? "" : ", ") + name;
    Require(found.empty(), all);
}

// The settings that are neither read here nor known to make no difference. The job is good all the same: a new version of ParaNAM Trainer may write
// something that does not concern the training, but whoever trains must know. null = not set. Known: the jobs of ParaNAM Trainer up to 0.11.0
inline std::vector<std::string> UnknownSettings(const Json& spec)
{
    static const std::set<std::string>
        learning = { "bolt_modules", "checkpoint_metric", "dual_floor_db", "dual_pre_emphasis", "dual_raw_weight", "export_checkpoints", "rms_level_min_rms_dbfs",
            "rms_level_weight", "rms_loss_normalization", "rms_loss_normalization_exponent", "seed", "segment_esr_min_rms_dbfs", "separate_size_checkpoints",
            "snr_noise_powers", "snr_weighted_loss_normalization", "synthetic_mute_loss_weight", "synthetic_mute_reference_rms", "synthetic_mute_train_indices",
            "synthetic_mute_validation_indices", "torch_compile", "train_dataloader", "trainer", "trainer_fit_kwargs", "val_dataloader", "waveform_loss",
            "waveform_loss_scale" },
        trainer = { "accelerator", "benchmark", "deterministic", "devices", "enable_model_summary", "enable_progress_bar", "gradient_clip_algorithm",
            "gradient_clip_val", "logger", "max_epochs", "num_sanity_val_steps", "precision" },
        model = { "check_nonfinite_gradients", "hypernet_lr_scale", "loss", "lr_scheduler", "metadata", "net", "optimizer" },
        loss = { "mrstft_floor_dbfs", "mrstft_spectral_convergence", "mrstft_weight", "synthetic_mute", "training_recipe", "val_loss" },
        optimizer = { "class", "lr", "weight_decay" },
        advanced = { "a2_activation", "a2_flavor", "branch_loss_reduction", "check_nonfinite_gradients", "checkpoint_alpha", "checkpoint_method",
            "condition_dilated_convolutions", "cudnn_benchmark", "deterministic_training", "dual_floor_db", "dual_pre_emphasis", "dual_raw_weight", "fit_mrstft",
            "gradient_clip_val", "gradient_clipping", "hypernetwork_hidden_layers", "hypernetwork_hidden_size", "hypernetwork_learning_rate",
            "hypernetwork_lr_decay", "hypernetwork_lr_decay_factor", "hypernetwork_mode", "hypernetwork_rank", "hypernetwork_rate_preset", "hypernetwork_recipe",
            "learning_rate", "lr_decay", "lr_decay_factor", "mrstft_floor_dbfs", "mrstft_spectral_convergence", "mrstft_weight", "ny", "optimizer", "rate_preset",
            "rms_level_min_rms_dbfs", "rms_level_weight", "rms_loss_normalization", "rms_loss_normalization_exponent", "segment_esr_min_rms_dbfs",
            "snr_weighted_loss_normalization", "synthetic_mute_loss_weight", "synthetic_mute_reference_rms", "train_esr_every", "trainable_ir_taps",
            "training_seed", "waveform_loss", "waveform_loss_scale", "weight_decay" },
        data = { "allow_variable_validation_lengths", "common", "joint", "train", "train_evaluation", "type", "validation" },
        row = { "delay", "input_gain", "ny", "params", "require_input_pre_silence", "start_samples", "start_seconds", "stop_samples", "stop_seconds", "x_path",
            "y_path", "y_scale" };

    std::set<std::string> found;    // each one once, also if every capture has it
    auto look = [&](const Json& section, const std::string& name, const std::set<std::string>& known)
        {
            if (section.is_object())
                for (const auto& [key, value] : section.items())
                    if (!value.is_null() && !known.contains(key) && !(name == "advanced_training" && key.starts_with("fast_cpu_")))    // only speed
                        found.insert(name + "." + key);
        };
    auto part = [](const Json& from, const char* key) { return from.is_object() ? from.value(key, Json()) : Json(); };
    look(part(spec, "learning"), "learning", learning);
    look(part(part(spec, "learning"), "trainer"), "learning.trainer", trainer);
    look(part(spec, "model"), "model", model);
    look(part(part(spec, "model"), "loss"), "model.loss", loss);
    look(part(part(spec, "model"), "optimizer"), "model.optimizer", optimizer);
    look(part(part(spec, "preferences"), "advanced_training"), "advanced_training", advanced);
    look(part(spec, "data"), "data", data);
    look(part(part(spec, "data"), "common"), "data.common", row);
    for (const char* split : { "train", "validation", "train_evaluation" })
        for (const Json& item : part(part(spec, "data"), split))
            look(item, std::string("data.") + split, row);
    return { found.begin(), found.end() };
}

// How the best epoch is chosen, and how often the ESR on the training captures is measured
inline void ReadSelection(Job& job, const Json& spec)
{
    const Json& options = spec.at("preferences").at("advanced_training");
    const Json method = options.value("checkpoint_method", Json("validation")), alpha = options.value("checkpoint_alpha", Json(0.75)),
        every = options.value("train_esr_every", Json(1));
    const auto name = std::find(std::begin(SelectionNames), std::end(SelectionNames), method.is_string() ? method.get<std::string>() : "");
    Require(name != std::end(SelectionNames), "checkpoint_method (validation, tolerance or combined)");
    Require(alpha.is_number() && alpha.get<double>() >= 0 && alpha.get<double>() <= 1, "checkpoint_alpha (0 to 1)");
    Require(every.is_number_integer() && every.get<int64_t>() >= 1 && every.get<int64_t>() <= 10, "train_esr_every (1 to 10)");
    job.selection = (Selection)(name - std::begin(SelectionNames));
    job.selectionAlpha = alpha.get<double>();
    job.trainCheckEvery = job.selection == Selection::Validation ? every.get<size_t>() : 1;    // the others need it at every epoch
}

// How much of the captures to load: nothing (only their number, the WAVs may even be gone), a check of the files, all of it
enum class Samples { None, Check, All };

using LoadProgress = std::function<void(size_t done, size_t total)>;    // called after each capture

inline Job LoadParanamJob(const fs::path& jobDir, const fs::path& dataDir, Samples samples = Samples::All, const LoadProgress& progress = {})
{
    const Json spec = ReadJson(jobDir / "spec.json"), tmpl = ReadJson(jobDir / "fast-cpu-template.json");
    Json payload = tmpl.at("model");
    const Json& learning = spec.at("learning");
    const Json& model = spec.at("model");
    const Json& preferences = spec.at("preferences");
    const Json& options = preferences.at("advanced_training");
    Job job;

    job.isStatic = payload.at("architecture") == "SlimmableContainer";
    Require(job.isStatic || payload.at("architecture") == "ParametricSlimmableContainer", "only HyperA2 and static A2");
    if (samples != Samples::None)    // bolt watch only looks: it may be a training of ParaNAM Trainer itself
    {
        RefuseUnsupported(spec, payload);
        job.unknown = UnknownSettings(spec);
    }
    job.waveform = learning.value("waveform_loss", "mse");
    Json wanted = learning.value("bolt_modules", Json::object());    // for the modules ParaNAM Trainer has no names for
    if (job.waveform == "dual_file_esr_level" && !job.isStatic)    // the ESR, plus modules/rms_level
    {
        job.waveform = "dual_file_esr";
        if (const double weight = learning.value("rms_level_weight", 0.01); weight != 0)
            wanted["rms_level"] = { { "weight", weight }, { "minimum", learning.value("rms_level_min_rms_dbfs", -58.0) } };
    }
    job.modules = ReadModules(wanted, job.isStatic, "bolt_modules",
        [](const std::string& where, const std::string& what) { Require(false, where + ": " + what); });
    const bool conditioned = ConditionerChoice(job.modules);
    if (!job.isStatic && !conditioned)
        for (const Json& sub : payload.at("config").value("submodels", Json::array()))
            Require(sub.value("architecture", "HyperWaveNet") == "HyperWaveNet",
                "the network " + sub.value("architecture", "") + ": it takes a module in place of the hypernetwork (bolt_modules)");
    Require(job.waveform == "mse" || job.waveform == "dual_file_esr", "waveform_loss " + job.waveform + " (only mse, dual_file_esr and dual_file_esr_level)");
    job.preEmphasis = learning.value("dual_pre_emphasis", 0.85);
    job.floorDb = learning.value("dual_floor_db", 30.0);
    job.rawWeight = learning.value("dual_raw_weight", 1.0);
    job.lossScale = learning.value("waveform_loss_scale", 1.0);
    if (learning.value("rms_loss_normalization", false))
        job.levelExponent = learning.value("rms_loss_normalization_exponent", 2.0);
    job.muteReference = learning.value("synthetic_mute_reference_rms", false);
    if (learning.contains("synthetic_mute_loss_weight"))    // always there from 0.11; the jobs before it keep their weights
    {
        const Json& weight = learning.at("synthetic_mute_loss_weight");
        Require(weight.is_number() && weight.get<double>() >= 0 && weight.get<double>() <= 100, "synthetic_mute_loss_weight (0 to 100)");
        job.muteWeight = weight.get<double>();
    }
    if (const std::string problem = WaveformProblem(job); !problem.empty())
        Require(false, problem);
    const std::string kind = model.value("optimizer", Json::object()).value("class", options.value("optimizer", "Adam"));
    Require(kind == "Adam" || kind == "AdamW", "optimizer " + kind + " (only Adam and AdamW)");
    job.adamW = kind == "AdamW";
    const bool snr = learning.value("snr_weighted_loss_normalization", false) && !job.isStatic;
    // The app measures the noise before the training starts; null = it could not, and that capture counts in full
    Require(!snr || samples == Samples::None || learning.contains("snr_noise_powers"), "snr_weighted_loss_normalization without snr_noise_powers");
    if (!job.isStatic)    // a static model has a single capture: ParaNAM Trainer too only looks at its validation
        ReadSelection(job, spec);
    const std::string flavor = options.value("a2_flavor", "packed");    // widths to train
    Require(flavor == "packed" || flavor == "full" || flavor == "lite", "a2_flavor " + flavor);
    job.active[0] = flavor != "full";    // Lite
    job.active[1] = flavor != "lite";    // Full
    if (flavor == "packed" && model.value("loss", Json::object()).value("training_recipe", "a2") == "legacy")    // branch_loss_reduction: mean
        job.lossFactor = 0.5;

    job.fastTanh = LayerActivations(spec, payload).contains("Fasttanh");
    std::array<Vector, 2> filterWeights;
    if (job.isStatic)
        filterWeights = AttachFilter(job, payload);
    job.payload = payload;
    job.shapes = tmpl.value("shapes", Json::array());
    job.metadata = model.value("metadata", Json::object());
    job.advanced = options;
    for (size_t i = 0; i < 2; i++)
    {
        if (conditioned)
            continue;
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

    AddFilterWeights(job, filterWeights);
    job.inputs = InputCount(payload.at("config").value("params", Json::array()));
    AttachConditioner(job);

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
    if (const Json weight = model.at("loss").value("mrstft_weight", Json()); !weight.is_null())    // null = off, from 0.11
        job.mrstftWeight = weight.get<double>();
    if (job.mrstftWeight != 0)    // without the MRSTFT these two mean nothing. What the engines read, or else the setting
    {
        auto setting = [&](const char* key, const Json& standard) { return model.at("loss").value(key, options.value(key, standard)); };
        const Json floor = setting("mrstft_floor_dbfs", -300.0), convergence = setting("mrstft_spectral_convergence", true);
        Require(floor.is_number() && floor.get<double>() >= -300 && floor.get<double>() <= 0, "mrstft_floor_dbfs (-300 to 0)");
        Require(convergence.is_boolean(), "mrstft_spectral_convergence (true or false)");
        job.spectralFloor = floor.get<double>();
        job.spectralConvergence = convergence.get<bool>();
    }
    // Nothing to do for it: on one machine a training done twice is already identical (tests/regression.py --exact)
    const Json repeat = trainer.contains("deterministic") ? trainer.at("deterministic") : options.value("deterministic_training", Json(false));
    job.deterministic = repeat.is_boolean() && repeat.get<bool>();
    job.seed = learning.value("seed", 938);

    if (job.isStatic)
    {
        const Json& scheduler = model.at("lr_scheduler");
        Require(scheduler.at("class") == "ExponentialLR", "static lr_scheduler (only ExponentialLR)");
        job.audioGamma = scheduler.at("kwargs").at("gamma");
        job.audioByEpoch = true;
    }
    else if (model.contains("lr_scheduler") && !model.at("lr_scheduler").is_null())
    {
        const Json& scheduler = model.at("lr_scheduler");
        const std::string name = scheduler.at("class");
        const bool one = name == "StepLR" || name == "UpdateCadenceLR" || name == "ExponentialLR";    // the hypernetwork follows the network
        Require(one || name == "IndependentGroupLR", "lr_scheduler " + name);
        auto read = [&](const char* group, double& gamma, double& size, bool& byEpoch)
            {
                const Json& g = one ? scheduler.at("kwargs") : scheduler.at("kwargs").at(group);
                byEpoch = (one ? scheduler : g).value("interval", "epoch") != "step";
                gamma = g.at("gamma");
                size = g.value("step_size", 1.0);
            };
        read("audio", job.audioGamma, job.audioStepSize, job.audioByEpoch);
        read("hypernetwork", job.hyperGamma, job.hyperStepSize, job.hyperByEpoch);
    }

    const int rate = payload.at("sample_rate").get<int>();
    job.sampleRate = rate;
    const Json specs = payload.at("config").value("params", Json::array());
    const Json common = spec.at("data").value("common", Json::object());
    std::set<size_t> synthetic;
    for (const Json& i : learning.value("synthetic_mute_train_indices", Json::array()))
        synthetic.insert(i.get<size_t>());

    // The same captures as "train", in the same order, but only their last seconds
    const Json checks = job.isStatic ? Json::array() : spec.at("data").value("train_evaluation", Json::array());
    Require(checks.empty() || checks.size() == spec.at("data").at("train").size(), "train_evaluation with other captures than train");
    const bool chunks = preferences.value("capture_type", "parametric") == "parametric"
        && (preferences.value("signal_strategy", "") == "chunks" || preferences.value("input_mode", "") == "chunks");
    LastWavs last;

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
            Capture capture = LoadCapture(row, specs, rate, dataDir, &last);
            Require(job.isStatic || capture.controls.size() == job.inputs, "number of controls");

            if (training)
            {
                capture.synthetic = synthetic.count(index - 1) != 0;
                if (snr && !capture.synthetic)
                {
                    std::string path = row.at("y_path");
                    std::replace(path.begin(), path.end(), '\\', '/');
                    const Json& powers = learning.at("snr_noise_powers");
                    Require(powers.contains(path), "snr_noise_powers without " + path);
                    if (const Json& power = powers.at(path); !power.is_null())
                    {
                        const double scale = row.value("y_scale", 1.0);
                        capture.noise = power.get<double>() * scale * scale;
                        Require(*capture.noise >= 0 && std::isfinite(*capture.noise), "snr_noise_powers of " + path);
                    }
                }
                const bool synthetic = capture.synthetic;
                job.train.push_back(std::move(capture));
                if (!checks.empty() && !synthetic)    // silence has no ESR
                {
                    Json check = common;
                    check.update(checks.at(index - 1));
                    if (chunks && check.contains("start_seconds") && !check["start_seconds"].is_null())
                    {
                        // The ESR starts exactly there: what fills the receptive field comes from before
                        check["start_samples"] = (long long)(check["start_seconds"].get<double>() * rate) - (long long)ReceptiveField
                            - std::max(0LL, -(long long)check.value("delay", 0.0));
                        check.erase("start_seconds");
                    }
                    Capture end = LoadCapture(check, specs, rate, dataDir, &last);
                    Require(end.target.size() > ReceptiveField, "train_evaluation: too short: " + check.at("y_path").get<std::string>());
                    if (std::any_of(end.target.begin() + ReceptiveField, end.target.end(), [](float v) { return v != 0; }))
                        job.trainCheck.push_back(std::move(end));
                }
            }
            else
                job.validation.push_back(std::move(capture));
            if (progress)
                progress(done, total);
        }
    }
    if (samples == Samples::None)
        return job;
    Require(job.selection == Selection::Validation || !job.trainCheck.empty(),
        std::string("checkpoint_method ") + SelectionNames[(size_t)job.selection] + " without training captures to measure (train_evaluation)");
    if (job.isStatic)
    {
        NormalizeStatic(job);
        job.metadata = payload.value("metadata", Json::object());
    }
    WeighCaptures(job);
    return job;
}
}
