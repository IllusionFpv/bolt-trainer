// SPDX-License-Identifier: GPL-3.0-only
// Il .pnam (come lo scrive il ParaNAM Trainer: fast_cpu_training.py e export_metadata.py), loudness e gain dei metadati
// (nam/models/base.py) e il checkpoint per riprendere.
#pragma once

#include <charconv>
#include <cmath>
#include <ctime>
#include <fstream>
#include <functional>

#include "job.h"

namespace pnam
{
// Scrive in un file accanto e poi lo rinomina: chi legge non vede mai un file a meta'
inline void WriteAtomic(const fs::path& path, const std::string& bytes)
{
    fs::create_directories(path.parent_path());
    fs::path temp = path;
    temp += ".tmp";
    {
        std::ofstream file(temp, std::ios::binary);
        file.write(bytes.data(), (std::streamsize)bytes.size());
        if (!file)
            throw std::runtime_error("non scritto: " + temp.string());
    }
    fs::rename(temp, path);
}

// Uscita del modello per un ingresso qualunque, preceduto da silenzio: lunga come l'ingresso
using Render = std::function<Vector(const Vector&)>;

struct Level
{
    double loudness = -INFINITY, gain = 0;
};

// Livello pesato K (BS.1770-4) delle 7 raffiche dello stimolo, medie in dB, + 3 dB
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

// stimulus: resources/loudness_input.wav; render: il modello alle manopole di default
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

    // 0 = guadagno lineare ("triangolo"), 1 = tutto compresso ("quadrato")
    const double highest = last * 11, lowest = 0.5 * highest, range = highest - lowest;
    if (std::isfinite(range) && range > 0)
        level.gain = std::clamp((sum - lowest) / range, 0.0, 1.0);
    return level;
}

// Il contrario di Chunk(): i pesi di un ramo da quelli di un .pnam con la stessa rete
inline void Unpack(const Vector& chunk, Branch& branch, float& headScale)
{
    size_t at = 0;
    auto take = [&](Vector& values)
        {
            if (at + values.size() > chunk.size())
                throw std::runtime_error("pesi di un'altra rete");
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

// I pesi di un ramo come stanno nel .pnam: base, scala di testa, strati dell'ipernetwork, ancora
inline Vector Chunk(const Branch& branch, float headScale)
{
    Vector chunk = branch.params[0];
    chunk.push_back(headScale);
    for (size_t i = 1; i < branch.params.size(); i++)
        chunk.insert(chunk.end(), branch.params[i].begin(), branch.params[i].end());
    chunk.insert(chunk.end(), branch.anchor.begin(), branch.anchor.end());
    return chunk;
}

// Il float32 col suo decimale piu' corto (il lettore ritrova gli stessi bit, il file resta piccolo)
inline double Compact(float value)
{
    char text[32];
    const auto end = std::to_chars(text, text + sizeof text, value).ptr;
    double result = 0;
    std::from_chars(text, end, result);
    return result;
}

// Il meglio di una larghezza: pesi, epoca (0 = ancora niente) e misure
struct Best
{
    double esr = INFINITY;
    uint64_t epoch = 0;
    Vector chunk;
    Level level;
};

inline std::string BuildNam(const Job& job, const Best (&best)[2], const std::string& backend);

inline std::string BuildPnam(const Job& job, const Best (&best)[2], const std::string& backend)
{
    if (job.isStatic)
        return BuildNam(job, best, backend);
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

    metadata["training"] = { { "backend", backend }, { "optimizer", "Adam" }, { "waveform_loss", job.waveform },
        { "mrstft_weight", job.mrstftWeight },
        { "validation_esr_full", best[1].esr }, { "validation_esr_lite", best[0].esr },
        { "epoch", best[1].epoch }, { "epoch_full", best[1].epoch }, { "epoch_lite", best[0].epoch },
        { "checkpoint_method", "validation" },
        { "deterministic_training", false } };
    if (job.native)
        metadata["training"]["recipe"] = job.advanced;    // "training" del job di Bolt
    else
    {
        metadata["training"]["checkpoint_alpha"] = job.advanced.value("checkpoint_alpha", 0.75);
        metadata["training"]["advanced_training"] = job.advanced;
    }
    if (!packed)
    {
        // come select_export del ParaNAM Trainer: nel file resta la sola larghezza addestrata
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

// Il .nam statico: ogni larghezza coi suoi pesi; la scala di testa riporta l'uscita al livello della cattura
inline std::string BuildNam(const Job& job, const Best (&best)[2], const std::string& backend)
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
    for (size_t side = 0; side < 2; side++)
    {
        Json& model = payload["config"]["submodels"][side]["model"];
        Vector weights = best[side].chunk;
        weights.back() = (float)(weights.back() / job.normalization);
        Json& list = model["weights"] = Json::array();
        for (float value : weights)
            list.push_back(Compact(value));
        model["config"]["head_scale"] = Compact(weights.back());
        if (!model["metadata"].is_object())
            model["metadata"] = Json::object();
        model["metadata"]["date"] = date;
        level(model["metadata"], best[side].level);
    }
    metadata["date"] = date;
    level(metadata, best[1].level);
    metadata["training"] = { { "backend", backend }, { "optimizer", "Adam" }, { "waveform_loss", "mse" },
        { "mrstft_weight", job.mrstftWeight }, { "validation_reference", "full" },
        { "validation_esr", best[1].esr }, { "validation_esr_full", best[1].esr }, { "validation_esr_lite", best[0].esr },
        { "epoch", best[1].epoch }, { "epoch_full", best[1].epoch }, { "epoch_lite", best[0].epoch },
        { "checkpoint_method", "validation" } };
    return payload.dump();
}

// ---- checkpoint: scritto a fine epoca, binario, leggibile solo da questo programma sullo stesso job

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

constexpr uint64_t CheckpointV1 = 0x31304d414e50, CheckpointV2 = 0x32304d414e50;    // "PNAM01", "PNAM02"

struct Reader
{
    std::string bytes;
    size_t at = 0;
    void Raw(void* p, size_t n)
    {
        if (at + n > bytes.size())
            throw std::runtime_error("checkpoint troncato");
        std::memcpy(p, bytes.data() + at, n);
        at += n;
    }
    template <typename T> void Value(T& value) { Raw(&value, sizeof value); }
    // L'inizio del file: impronte della rete e delle validazioni (0 = non scritte, nei checkpoint della prima versione)
    std::pair<uint64_t, uint64_t> Header()
    {
        uint64_t magic = 0, network = 0, validation = 0;
        Value(magic);
        Require(magic == CheckpointV1 || magic == CheckpointV2, "checkpoint di un altro formato");
        if (magic == CheckpointV2)
            Value(network), Value(validation);
        return { network, validation };
    }
    // Con expected != 0 la lunghezza deve essere quella (stesso job)
    void Floats(Vector& v, size_t expected = 0)
    {
        uint64_t size = 0;
        Value(size);
        if ((expected && size != expected) || size > bytes.size())
            throw std::runtime_error("checkpoint di un altro job");
        v.resize(size);
        Raw(v.data(), size * sizeof(float));
    }
};
}
