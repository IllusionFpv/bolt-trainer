// SPDX-License-Identifier: GPL-3.0-only
// Il lavoro da addestrare (Job), le catture WAV e il lettore del job del worker nativo del ParaNAM Trainer (spec.json +
// fast-cpu-template.json, come li scrive scripts/train_pc/vulkan_job.py). Il job di Bolt (job.json) sta in bolt_job.h.
// Cio' che non si sa fare viene rifiutato, non ignorato.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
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
        throw std::runtime_error("non letto: " + path.string());
    return Json::parse(file);
}

inline void Require(bool condition, const std::string& what)
{
    if (!condition)
        throw std::runtime_error("non supportato: " + what);
}

// Formato e lunghezza di un WAV senza leggerne i campioni
struct WavInfo
{
    uint32_t format = 0, channels = 0, rate = 0, bits = 0;
    size_t frames = 0;
    bool Readable() const { return channels == 1 && ((format == 1 && (bits == 16 || bits == 24 || bits == 32)) || (format == 3 && bits == 32)); }
};

inline WavInfo ProbeWav(const fs::path& path)
{
    std::ifstream file(path, std::ios::binary);
    Require((bool)file, "non trovato: " + path.string());
    const uint64_t total = fs::file_size(path);
    uint8_t head[40] = {};
    auto u16 = [&](size_t at) { return (uint32_t)head[at] | ((uint32_t)head[at + 1] << 8); };
    auto u32 = [&](size_t at) { return u16(at) | (u16(at + 2) << 16); };
    file.read((char*)head, 12);
    Require(file && !std::memcmp(head, "RIFF", 4) && !std::memcmp(head + 8, "WAVE", 4), "non e' un WAV: " + path.string());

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
            Require(info.bits >= 8 && info.channels > 0, "WAV senza formato: " + path.string());
            info.frames = (size_t)(std::min(size, total - body) / (info.bits / 8 * info.channels));
            return info;
        }
        at = body + size + (size & 1);
    }
    throw std::runtime_error("WAV senza dati: " + path.string());
}

// WAV mono PCM 16/24/32 bit o float 32
inline Vector ReadWav(const fs::path& path, int rate)
{
    std::ifstream file(path, std::ios::binary);
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    auto u16 = [&](size_t at) { return (uint32_t)bytes[at] | ((uint32_t)bytes[at + 1] << 8); };
    auto u32 = [&](size_t at) { return u16(at) | (u16(at + 2) << 16); };
    Require(bytes.size() > 44 && !std::memcmp(bytes.data(), "RIFF", 4) && !std::memcmp(bytes.data() + 8, "WAVE", 4), "non e' un WAV: " + path.string());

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
            Require(channels == 1 && sampleRate == (uint32_t)rate, "WAV non mono o frequenza diversa: " + path.string());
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
                    Require(false, "formato WAV di " + path.string());
            }
            return samples;
        }
        at = body + size + (size & 1);
    }
    throw std::runtime_error("WAV senza dati: " + path.string());
}

struct Capture
{
    fs::path inputPath;
    Vector input, target;    // gia' ritagliati e allineati
    Vector controls;
    double mseScale = 1;     // per 2/(campioni del batch): l'errore sull'onda
    double emphScale = 0;    // ESR: il peso dell'errore con pre-enfasi (0 = MSE)
    bool synthetic = false;
};

struct Job
{
    // Job di Bolt (job.json): nomi dei file d'uscita suoi; false = job del ParaNAM Trainer, coi file che cerca chi lo segue
    bool native = false;
    // Impronte di rete e manopole, e delle validazioni: la ripresa le confronta col checkpoint (0 = non si sa)
    uint64_t signature = 0, validationSignature = 0;
    std::vector<Capture> train, validation;
    Json payload;            // il modello coi pesi iniziali, per il .pnam
    Json shapes;             // tensori dell'ipernetwork di ogni rete
    bool active[2] = { true, true };    // [Lite, Full]: quali si addestrano ed esportano
    Json metadata;           // spec.model.metadata
    Json advanced;           // la ricetta, com'e' scritta nel job (nei metadati del modello)
    int sampleRate = 48000;
    // Statico (.nam): una cattura, Full e Lite con pesi propri, uscita portata a -18 dBFS, passo che cala a ogni epoca
    bool isStatic = false;
    double normalization = 1;
    std::vector<std::pair<size_t, size_t>> inactive[2];    // pesi di base che Adam non deve toccare
    Branch branches[2];      // Lite, Full
    float headScale[2];
    size_t batch = 16, frames = 8192, epochs = 100;
    double audioRate = 0.004, hyperRate = 0.001, decay = 0, clip = 0, mrstftWeight = 0;
    double audioGamma = 1, hyperGamma = 1;    // decadimento del passo, ogni stepSize aggiornamenti
    double audioStepSize = 1, hyperStepSize = 1;    // anche frazionari
    std::string waveform = "mse";
    double preEmphasis = 0.85, rawWeight = 1, floorDb = 30, lossScale = 1;    // solo dual_file_esr
    double levelExponent = 0;    // peso di ogni cattura per il suo livello (0 = nessuno)
    bool muteReference = false;  // le mute sintetiche contano come a -18 dBFS
    uint32_t seed = 938;
    bool half = false;    // attivazioni e gradienti di strato a 16 bit
};

// Le posizioni di un interruttore, in ordine: "options" (come le scrive il .pnam) o "enum_names"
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
            Require(index < names.size(), "posizione di interruttore");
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

// Inizio e fine del pezzo da usare, come le fette di Python: secondi negativi contano dalla fine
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
    Require(x.size() == y.size(), "ingresso e uscita di lunghezza diversa");

    const auto [start, stop] = Bounds(row, (long long)x.size(), rate);
    x = Vector(x.begin() + start, x.begin() + stop);
    y = Vector(y.begin() + start, y.begin() + stop);

    const double delayValue = row.value("delay", 0.0);
    const long long delay = (long long)delayValue;
    Require((double)delay == delayValue, "allineamento frazionario");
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
    Require(name == "LeakyReLU" || name == "ReLU", "attivazione dell'ipernetwork " + name);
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
            Require(target.out * target.rest == target.count, "bersaglio a basso rango");
        }
        branch.targets.push_back(target);
    }
    Require(branch.Positions() == branch.anchor.size(), "uscite dell'ipernetwork diverse dai bersagli");
    return branch;
}

// Come file_energies + waveform_gradient del worker: ogni cattura vera divisa per la sua energia (intera e con
// pre-enfasi), con un pavimento a floor_db sotto la mediana; le mute sintetiche restano MSE non pesata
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
        Require(energies[c].first > 0 && energies[c].second > 0, "dual_file_esr: cattura vera silenziosa");
        raw.push_back(energies[c].first);
    }
    std::sort(raw.begin(), raw.end());
    Require(!raw.empty(), "dual_file_esr senza catture vere");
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

// I pesi della loss di ogni cattura di addestramento, a dati caricati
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

inline Job LoadParanamJob(const fs::path& jobDir, const fs::path& dataDir)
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
        "solo HyperA2 e A2 statico");
    job.waveform = learning.value("waveform_loss", "mse");
    Require(job.waveform == "mse" || job.waveform == "dual_file_esr", "waveform_loss " + job.waveform + " (solo mse e dual_file_esr)");
    job.preEmphasis = learning.value("dual_pre_emphasis", 0.85);
    job.floorDb = learning.value("dual_floor_db", 30.0);
    job.rawWeight = learning.value("dual_raw_weight", 1.0);
    job.lossScale = learning.value("waveform_loss_scale", 1.0);
    if (learning.value("rms_loss_normalization", false))
        job.levelExponent = learning.value("rms_loss_normalization_exponent", 2.0);
    job.muteReference = learning.value("synthetic_mute_reference_rms", false);
    Require(options.value("optimizer", "Adam") == "Adam", "solo Adam");
    Require(!learning.value("snr_weighted_loss_normalization", false), "snr_weighted_loss_normalization");
    Require(options.value("checkpoint_method", "validation") == "validation", "checkpoint_method (solo validation)");
    const std::string flavor = options.value("a2_flavor", "packed");    // larghezze da addestrare
    Require(flavor == "packed" || flavor == "full" || flavor == "lite", "a2_flavor " + flavor);
    Require(flavor == "packed" || !job.isStatic, "a2_flavor full o lite: solo nei parametrici");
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
        const Json& weights = payload.at("config").at("submodels").at(i).at("model").at("weights");
        Vector flat;
        for (const Json& value : weights)
            flat.push_back((float)value.get<double>());
        job.headScale[i] = flat.back();
        flat.pop_back();
        if (tmpl.contains("inactive_adam_spans"))
            for (const Json& span : tmpl.at("inactive_adam_spans").at(i))
            {
                job.inactive[i].push_back({ span.at(0).get<size_t>(), span.at(1).get<size_t>() });
                Require(job.inactive[i].back().second <= flat.size(), "inactive_adam_spans");
            }
        job.branches[i].params = { std::move(flat) };
    }

    job.batch = preferences.at("batch_size");
    job.epochs = preferences.at("epochs");
    job.frames = options.at("ny");
    job.half = options.value("fast_cpu_vulkan_16bit", false);
    job.audioRate = options.at("learning_rate");
    job.hyperRate = options.value("hypernetwork_learning_rate", job.audioRate);
    job.decay = model.at("optimizer").value("weight_decay", 0.0);
    const Json trainer = learning.value("trainer", Json::object());    // come il worker
    job.clip = trainer.contains("gradient_clip_val") && !trainer.at("gradient_clip_val").is_null()
        ? trainer.at("gradient_clip_val").get<double>() : 0.0;
    job.mrstftWeight = model.at("loss").value("mrstft_weight", 0.0);
    job.seed = learning.value("seed", 938);

    if (job.isStatic)
    {
        const Json& scheduler = model.at("lr_scheduler");
        Require(scheduler.at("class") == "ExponentialLR", "lr_scheduler statico (solo ExponentialLR)");
        job.audioGamma = scheduler.at("kwargs").at("gamma");
    }
    else if (model.contains("lr_scheduler") && !model.at("lr_scheduler").is_null())
    {
        const Json& scheduler = model.at("lr_scheduler");
        Require(scheduler.at("class") == "IndependentGroupLR", "lr_scheduler " + scheduler.at("class").get<std::string>());
        auto read = [&](const char* group, double& gamma, double& size)
            {
                const Json& g = scheduler.at("kwargs").at(group);
                Require(g.at("interval") == "step", "passo per epoca");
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
            if (excluded.count(index++))
                continue;
            Json row = common;
            row.update(item);
            Capture capture = LoadCapture(row, specs, rate, dataDir);
            Require(job.isStatic || capture.controls.size() == job.branches[0].widths.front(), "numero di manopole");

            if (training)
            {
                capture.synthetic = synthetic.count(index - 1) != 0;
                job.train.push_back(std::move(capture));
            }
            else
                job.validation.push_back(std::move(capture));
        }
    }
    if (job.isStatic)
    {
        Require(job.train.size() == 1 && job.waveform == "mse", "statico: una cattura sola, loss mse");
        double total = 0;
        for (float value : job.train[0].target)
            total += (double)value * value;
        Require(total > 0, "cattura statica silenziosa");
        job.normalization = std::pow(10.0, -18.0 / 20.0) / std::sqrt(total / (double)job.train[0].target.size());
        for (std::vector<Capture>* split : { &job.train, &job.validation })
            for (Capture& capture : *split)
                for (float& value : capture.target)
                    value *= (float)job.normalization;
        job.metadata = payload.value("metadata", Json::object());
    }
    WeighCaptures(job);
    return job;
}
}
