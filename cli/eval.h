// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// bolt eval: how close a finished .pnam or .nam is to each capture. Runs on the CPU, so it also works while the card is training.
// The CSV has the columns of the evaluation script it replaces in virtualforge (one row per capture).
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdio>
#include <exception>
#include <format>
#include <mutex>
#include <set>
#include <numbers>
#include <string>
#include <thread>
#include <vector>

#include "bolt_job.h"
#include "control.h"
#include "export.h"
#include "new_job.h"
#include "wave.h"

namespace pnam
{
// One network of a .pnam: the hypernetwork, and the channels of its A2
struct EvalNetwork
{
    Branch branch;
    float headScale = 0;
    int channels = 0;
    bool fastTanh = false;
    size_t inputs = 0;    // numbers that come from the controls
    std::shared_ptr<const modules::ConditionerModule> conditioner;    // in place of the branch
    std::shared_ptr<const modules::FilterModule> filter;    // after the network: its weights are the last ones
    size_t side = 0;                                                  // of the module: 0 Lite, 1 Full

    // More threads may call it together
    Vector Weights(const Vector& controls) const
    {
        if (conditioner)
        {
            Vector both[2];
            conditioner->Forward(controls, both);
            return std::move(both[side]);
        }
        Branch own = branch;    // Forward() writes in it
        return own.Forward(controls);
    }
};

// Weights of an A2 in the .nam order, head scale included (Lite 1871, Full 12146)
inline size_t WaveWeights(int channels)
{
    const size_t c = (size_t)channels;
    size_t count = c + 16 * c + 1 + 1;
    for (int kernel : WaveKernels)
        count += c * c * kernel + c + c + c * c + c;
    return count;
}

inline Json ReadPnam(const fs::path& path)
{
    std::ifstream in(path, std::ios::binary);
    Require(in.good(), "cannot open " + Utf8(path));
    Require(in.peek() == '{', Utf8(path) + " is not a .pnam or a .nam");
    return ReadJson(path);
}

// A static model: an ordinary .nam, or one with Lite and Full
inline bool IsStaticModel(const Json& payload)
{
    const std::string architecture = payload.value("architecture", "");
    return architecture == "WaveNet" || architecture == "SlimmableContainer" || FilterFor(architecture, payload);
}

inline Json ModelControls(const Json& payload)
{
    if (IsStaticModel(payload))
        return Json::array();
    const Json& config = payload.at("config");
    return config.contains("params") ? config.at("params") : config.at("submodels").at(0).at("config").at("params");
}

inline int ModelRate(const Json& payload)
{
    return payload.contains("sample_rate") && !payload.at("sample_rate").is_null() ? payload.at("sample_rate").get<int>() : 48000;
}

// The networks of a container, in the order of the file; those of a static one have no name, only their channels
inline std::vector<std::string> Sizes(const Json& payload)
{
    std::vector<std::string> sizes;
    if (payload.at("config").contains("submodels"))
        for (const Json& sub : payload.at("config").at("submodels"))
        {
            if (!IsStaticModel(payload))
            {
                sizes.push_back(sub.at("name"));
                continue;
            }
            const Json layers = SplitModel(sub.at("model"), payload).network.at("config").value("layers", Json::array());
            const Json channels = layers.size() == 1 ? layers[0].value("channels", Json()) : Json();
            Require(channels == 3 || channels == 8, "not an A2");
            sizes.push_back(channels == 3 ? "lite" : "full");
        }
    return sizes;
}

// What is played is the Full; a model with a single network has no choice
inline std::string PlayedSize(const Json& payload)
{
    const std::vector<std::string> sizes = Sizes(payload);
    return sizes.empty() || std::find(sizes.begin(), sizes.end(), "full") != sizes.end() ? "full" : sizes.back();
}

// Default value of a control; for a switch, the index of its position
inline double InitialValue(const Json& spec)
{
    const bool given = spec.contains("default");
    if (spec.value("type", "continuous") == "switch" && given && spec.at("default").is_string())
    {
        const std::vector<std::string> names = Positions(spec);
        return (double)(std::find(names.begin(), names.end(), spec.at("default").get<std::string>()) - names.begin());
    }
    if (given && spec.at("default").is_number())
        return spec.at("default");
    return spec.value("type", "continuous") == "switch" ? 0.0 : spec.at("min").get<double>();
}

// "full" or "lite" of a model that holds both, or the only one there is
inline EvalNetwork LoadNetwork(const Json& payload, const std::string& size)
{
    const std::string architecture = payload.value("architecture", "");
    const bool isStatic = IsStaticModel(payload);
    Json sub;
    if (architecture == "SlimmableContainer")
    {
        const std::vector<std::string> sizes = Sizes(payload);
        const auto found = std::find(sizes.begin(), sizes.end(), size);
        Require(found != sizes.end(), "the model has no " + size + " network");
        sub = payload.at("config").at("submodels").at(found - sizes.begin()).at("model");
    }
    else if (isStatic)
        sub = payload;
    else if (architecture == "ParametricSlimmableContainer")
    {
        for (const Json& candidate : payload.at("config").at("submodels"))
            if (candidate.value("name", "") == size)
                sub = candidate;
        Require(!sub.is_null(), "the model has no " + size + " network");
    }
    else
    {
        Require(architecture == "HyperWaveNet" || ConditionerFor(architecture, payload), "only A2 models (.pnam or .nam), not \"" + architecture + "\"");
        sub = { { "architecture", architecture }, { "config", payload.at("config") }, { "weight_offset", 0 }, { "weight_count", payload.at("weights").size() } };
    }

    FilteredNetwork filtered;
    if (isStatic)
    {
        filtered = SplitModel(sub, payload);
        sub = filtered.network;
    }

    // The A2 that wave.h computes, and nothing else
    const Json& config = sub.at("config");
    const Json layers = config.value("layers", Json::array());
    Require(layers.size() == 1, "not an A2");
    const Json& layer = layers[0];
    Require(layer.contains("kernel_sizes") && layer.contains("activation"), "not an A2");
    EvalNetwork network;
    network.channels = layer.at("channels");
    Require(layer.at("kernel_sizes") == Json(WaveKernels) && layer.at("dilations") == Json(WaveDilations), "not an A2: other layers");
    std::set<std::string> names;
    for (const Json& activation : layer.at("activation").is_array() ? layer.at("activation") : Json::array({ layer.at("activation") }))
    {
        const std::string name = activation.is_string() ? activation.get<std::string>() : activation.at("type").get<std::string>();
        Require(name == "Fasttanh" || (name == "LeakyReLU" && (activation.is_string() || std::abs(activation.value("negative_slope", 0.01) - 0.01) < 1e-9)),
            "activation " + name + " (only LeakyReLU and Fasttanh)");
        names.insert(name);
    }
    Require(names.size() == 1, "not an A2: different activations");
    network.fastTanh = names.contains("Fasttanh");
    for (const auto& [key, value] : layer.items())
        Require(!key.ends_with("_film") || !value.value("active", false), "FiLM models are not supported");
    const Json size1 = 1;
    Require(layer.value("bottleneck", Json(network.channels)) == Json(network.channels) && layer.value("groups_input", size1) == size1,
        "not an A2: bottleneck or groups");
    const int head = layer.contains("head") && layer.at("head").is_object() ? layer.at("head").value("kernel_size", 16) : 16;
    Require(head == 16, "not an A2: another head");

    if (isStatic)
    {
        Vector weights = sub.at("weights").get<Vector>();
        Require(weights.size() == WaveWeights(network.channels), "the number of weights does not match the network");
        network.headScale = weights.back();
        weights.pop_back();
        weights.insert(weights.end(), filtered.weights.begin(), filtered.weights.end());
        network.filter = filtered.filter;
        network.branch.params = { std::move(weights) };
        return network;
    }
    sub["base_weight_count"] = WaveWeights(network.channels);
    network.inputs = InputCount(config.at("params"));
    if (const std::string kind = sub.value("architecture", "HyperWaveNet"); kind != "HyperWaveNet")
    {
        const std::optional<ModuleChoice> choice = ConditionerFor(kind, payload);
        Require(choice.has_value(), "the network " + kind + ": this Bolt has no module for it");
        const modules::ConditionerWidth width = WidthOf(sub, payload.at("weights"));
        modules::ConditionerSource source;
        network.side = network.channels == 8;
        source.widths[network.side] = &width;
        source.inputs = network.inputs;
        network.headScale = width.weights[width.networkWeights];
        network.conditioner = MakeConditioner(*choice, source);
        return network;
    }

    // Shapes of the hypernetwork's tensors: weights and biases of each layer
    size_t inputs = 0, outputs = 0;
    for (const Json& spec : config.at("params"))
        inputs += spec.value("type", "continuous") == "switch" ? Positions(spec).size() : 1;
    const Json& map = config.at("hypernet").at("delta_map");
    for (const Json& t : map.is_object() ? map.at("targets") : map)
        outputs += t.at("mode") == "full" ? t.at("numel").get<size_t>()
            : t.at("rank").get<size_t>() * (t.at("out_features").get<size_t>() + t.at("rest_features").get<size_t>());
    std::vector<size_t> widths = { inputs };
    for (const Json& hidden : config.at("hypernet").at("hidden_sizes"))
        widths.push_back(hidden);
    widths.push_back(outputs);
    Json shapes = Json::array();
    size_t expected = WaveWeights(network.channels) + outputs;
    for (size_t i = 0; i + 1 < widths.size(); i++)
    {
        shapes.push_back({ widths[i + 1], widths[i] });
        shapes.push_back(Json::array({ widths[i + 1] }));
        expected += widths[i + 1] * (widths[i] + 1);
    }
    Require(expected == sub.at("weight_count").get<size_t>(), "the number of weights does not match the network");

    Json one = { { "config", { { "submodels", Json::array({ sub }) } } }, { "weights", payload.at("weights") } };
    network.branch = LoadBranch(one, 0, Json::array({ shapes }), network.headScale);
    return network;
}

// A capture to evaluate: a row as LoadCapture() reads it, plus what goes in the CSV
struct EvalRow
{
    std::string split, file;
    size_t index = 0;
    bool mute = false;
    OrderedJson controls;
    Json row;
};

// The captures of a folder or a file: Bolt's job.json, or ParaNAM Trainer's data.json (with the silent captures of learning.json)
inline std::vector<EvalRow> EvalRows(const fs::path& path, const fs::path& dataDir, bool all)
{
    fs::path file = path;
    if (fs::is_directory(path))
        file = fs::exists(path / "job.json") ? path / "job.json" : path / "data.json";
    Require(fs::exists(file), "no job.json or data.json in " + Utf8(path));
    std::ifstream in(file, std::ios::binary);
    const OrderedJson root = OrderedJson::parse(in);
    const bool own = root.contains("data");
    const OrderedJson& data = own ? root.at("data") : root;
    fs::path folder = fs::absolute(file).parent_path();
    if (!dataDir.empty())
        folder = dataDir;
    else if (own)
        folder /= fs::u8path(data.value("folder", "."));

    Json learning = Json::object();
    if (!own && fs::exists(file.parent_path() / "learning.json"))
        learning = ReadJson(file.parent_path() / "learning.json");

    std::vector<EvalRow> rows;
    for (const std::string split : { "train", "validation" })
    {
        if (split == "train" && !all)
            continue;
        std::set<size_t> mutes;
        for (const Json& i : learning.value("synthetic_mute_" + split + "_indices", Json::array()))
            mutes.insert(i.get<size_t>());
        size_t index = 0;
        for (const OrderedJson& item : data.at(split))
        {
            EvalRow row;
            row.split = split;
            row.index = index++;
            if (own)
            {
                row.file = item.at("file");
                row.controls = item.value("controls", OrderedJson::object());    // a static job has none
                row.mute = item.value("mute", false);
                const OrderedJson range = item.contains("range") ? item.at("range")
                    : data.contains(split + "_range") ? data.at(split + "_range") : OrderedJson::array({ nullptr, nullptr });
                row.row = { { "x_path", item.contains("input") ? item.at("input") : data.at("input") }, { "y_path", row.file },
                    { "start_seconds", range.at(0) }, { "stop_seconds", range.at(1) }, { "delay", item.value("delay", 0.0) },
                    { "input_gain", item.value("input_gain_db", 0.0) }, { "y_scale", item.value("output_scale", 1.0) } };
            }
            else
            {
                row.file = item.at("y_path");
                row.controls = item.value("params", OrderedJson::object());
                row.mute = mutes.count(row.index) != 0;
                row.row = Json(data.value("common", OrderedJson::object()));
                row.row.update(Json(item));
            }
            row.row["params"] = Json(row.controls);
            for (const char* key : { "x_path", "y_path" })    // an absolute path stays as it is
                row.row[key] = Utf8(folder / fs::u8path(row.row.at(key).get<std::string>()));
            rows.push_back(std::move(row));
        }
    }
    return rows;
}

// Calls work(0) ... work(count - 1) on several threads; an exception in one is thrown again here
template <typename Work>
void InParallel(size_t count, size_t threads, Work&& work)
{
    std::atomic<size_t> next = 0;
    std::exception_ptr failed;
    std::atomic<bool> stop = false;
    auto run = [&]
        {
            try
            {
                for (size_t i; !stop && (i = next++) < count;)
                    work(i);
            }
            catch (...)
            {
                if (!stop.exchange(true))
                    failed = std::current_exception();
            }
        };
    std::vector<std::thread> pool;
    for (size_t t = 1; t < std::min(threads, count); t++)
        pool.emplace_back(run);
    run();
    for (std::thread& thread : pool)
        thread.join();
    if (failed)
        std::rethrow_exception(failed);
}

// The output for x, all of it: before the first sample there is silence, as when the .pnam is played (and in ParaNAM Trainer's
// evaluation). So the ESR differs a little from the one of bolt train, which starts after the receptive field.
inline Vector EvalOutput(const Vector& weights, const EvalNetwork& network, const Vector& input)
{
    const size_t before = network.filter ? network.filter->Context() : 0, last = network.filter ? network.filter->Weights() : 0;
    const Vector own = network.filter ? Vector(weights.begin(), weights.end() - last) : Vector();
    Vector x(ReceptiveField + before + input.size(), 0.0f);
    std::copy(input.begin(), input.end(), x.begin() + ReceptiveField + before);
    constexpr size_t Chunk = 48000;
    const size_t length = input.size();
    Vector out(length);
    for (size_t from = 0; from < length; from += Chunk)
    {
        const size_t count = std::min(Chunk, length - from);
        const Vector part = WaveAfter(network.filter ? own : weights, network.channels, network.headScale, x.data() + from, ReceptiveField + before + count, ReceptiveField, network.fastTanh);
        if (network.filter)
            network.filter->Forward(std::span(weights).last(last), part.data(), out.data() + from, count);
        else
            std::copy(part.begin(), part.end(), out.begin() + from);
    }
    return out;
}

// Discrete Fourier transform of any length (Bluestein), in double
inline std::vector<std::complex<double>> Fourier(const std::vector<std::complex<double>>& x)
{
    using Complex = std::complex<double>;
    const size_t n = x.size();
    size_t m = 1;
    while (m < 2 * n)
        m *= 2;

    std::vector<Complex> roots(m / 2);
    for (size_t i = 0; i < m / 2; i++)
        roots[i] = std::polar(1.0, -2 * std::numbers::pi * (double)i / (double)m);
    auto radix2 = [&](std::vector<Complex>& a)
        {
            for (size_t i = 1, j = 0; i < m; i++)
            {
                size_t bit = m >> 1;
                for (; j & bit; bit >>= 1)
                    j ^= bit;
                j ^= bit;
                if (i < j)
                    std::swap(a[i], a[j]);
            }
            for (size_t size = 2; size <= m; size *= 2)
                for (size_t start = 0, step = m / size; start < m; start += size)
                    for (size_t k = 0; k < size / 2; k++)
                    {
                        const Complex w = roots[k * step], u = a[start + k], v = a[start + k + size / 2];
                        const Complex t(v.real() * w.real() - v.imag() * w.imag(), v.real() * w.imag() + v.imag() * w.real());
                        a[start + k] = u + t;
                        a[start + k + size / 2] = u - t;
                    }
        };

    std::vector<Complex> chirp(n), a(m), b(m);
    for (size_t i = 0; i < n; i++)
        chirp[i] = std::polar(1.0, -std::numbers::pi * (double)((unsigned long long)i * i % (2 * n)) / (double)n);
    for (size_t i = 0; i < n; i++)
    {
        a[i] = x[i] * chirp[i];
        b[i] = std::conj(chirp[i]);
        if (i)
            b[m - i] = b[i];
    }
    radix2(a);
    radix2(b);
    for (size_t i = 0; i < m; i++)
        a[i] = std::conj(a[i] * b[i]);    // the inverse transform, from the forward one
    radix2(a);
    std::vector<Complex> result(n);
    for (size_t i = 0; i < n; i++)
        result[i] = std::conj(a[i]) / (double)m * chirp[i];
    return result;
}

inline constexpr double EvalBands[5] = { 0, 200, 2000, 8000, INFINITY };

// Energy of the error over that of the target, in each band
inline std::array<double, 4> BandEsr(const float* target, const Vector& output, int rate)
{
    const size_t n = output.size();
    std::vector<std::complex<double>> both(n);    // two real signals in one transform
    for (size_t i = 0; i < n; i++)
        both[i] = { target[i], (double)output[i] - target[i] };
    both = Fourier(both);
    double energy[4] = {}, error[4] = {};
    for (size_t k = 0; k <= n / 2; k++)
    {
        const std::complex<double> z = both[k], c = std::conj(both[(n - k) % n]);
        const double f = (double)k * rate / (double)n;
        const size_t band = f < EvalBands[1] ? 0 : f < EvalBands[2] ? 1 : f < EvalBands[3] ? 2 : 3;
        energy[band] += std::norm(z + c) / 4;
        error[band] += std::norm(z - c) / 4;
    }
    std::array<double, 4> result;
    for (size_t i = 0; i < 4; i++)
        result[i] = energy[i] > 0 ? error[i] / energy[i] : NAN;
    return result;
}

struct EvalOptions
{
    fs::path model, data, dataDir, csv;
    std::string size = "full";
    bool all = false;    // the training captures too
    size_t threads = std::max(1u, std::thread::hardware_concurrency());
};

inline int Evaluate(const EvalOptions& options)
{
    const Json payload = ReadPnam(options.model);
    const EvalNetwork network = LoadNetwork(payload, options.size);
    const Json specs = ModelControls(payload);
    const int rate = ModelRate(payload);
    const std::vector<EvalRow> rows = EvalRows(options.data, options.dataDir, options.all);
    Require(!rows.empty(), "no captures to evaluate");

    auto number = [](double v)    // the shortest that reads back the same, as Python writes it
        {
            std::string text = std::format("{}", v);
            return text.find_first_not_of("-0123456789") == std::string::npos ? text + ".0" : text;
        };
    auto quoted = [](std::string text)
        {
            if (text.find_first_of(",\"\r\n") == std::string::npos)
                return text;
            for (size_t at = 0; (at = text.find('"', at)) != std::string::npos; at += 2)
                text.insert(at, 1, '"');
            return '"' + text + '"';
        };
    std::vector<std::string> names;
    for (const auto& [name, value] : rows[0].controls.items())
        names.push_back(name);
    std::string csv = "split,i,file";
    for (const std::string& name : names)
        csv += ',' + quoted(name);
    csv += ",mute,out_dbfs,target_dbfs,esr,level_diff_db,esr_0_200,esr_200_2000,esr_2000_8000,esr_8000_top\r\n";

    // One capture per thread. The transform of a long one takes a lot of memory: fewer at a time then
    size_t longest = 1;
    for (const EvalRow& row : rows)
    {
        const auto [start, stop] = Bounds(row.row, (long long)ProbeWav(fs::u8path(row.row.at("y_path").get<std::string>())).frames, rate);
        longest = std::max(longest, (size_t)(stop - start));
    }
    const size_t threads = std::clamp<size_t>(15000000 / longest, 1, options.threads);

    struct Result
    {
        std::string csv, line;
        double esr = NAN;
        bool ready = false;
    };
    std::vector<Result> results(rows.size());
    std::mutex printing;
    size_t printed = 0;
    InParallel(rows.size(), threads, [&](size_t at)
        {
            const EvalRow& row = rows[at];
            Result result;
            const Capture capture = LoadCapture(row.row, specs, rate, {});
            Require(!capture.input.empty(), row.file + ": no samples in the range to evaluate");
            Require(capture.controls.size() == network.inputs, row.file + ": other controls than the model's");
            const Vector output = EvalOutput(network.Weights(capture.controls), network, capture.input);
            const float* target = capture.target.data();

            double energy = 0, level = 0, error = 0;
            for (size_t i = 0; i < output.size(); i++)
            {
                energy += (double)target[i] * target[i];
                level += (double)output[i] * output[i];
                error += ((double)output[i] - target[i]) * ((double)output[i] - target[i]);
            }
            auto hundredths = [](double v) { return std::round(v * 100) / 100; };
            auto db = [&](double total) { return hundredths(20 * std::log10(std::max(std::sqrt(total / (double)output.size()), 1e-12))); };
            const double outDb = db(level), targetDb = db(energy), esr = error / energy;

            result.csv = std::format("{},{},{}", row.split, row.index, quoted(row.file));
            for (const std::string& name : names)
            {
                const OrderedJson value = row.controls.contains(name) ? row.controls.at(name) : OrderedJson();
                result.csv += ',' + (value.is_null() ? std::string() : value.is_string() ? quoted(value.get<std::string>()) : value.dump());
            }
            result.csv += std::format(",{},{},{}", row.mute ? "True" : "False", number(outDb), number(targetDb));
            if (row.mute)
                result.csv += ",,,,,,";    // its target is silence: only the level of the output matters
            else
            {
                result.csv += std::format(",{},{}", number(esr), number(hundredths(outDb - targetDb)));
                for (double band : BandEsr(target, output, rate))
                    result.csv += ',' + number(band);
                if (row.split == "validation")
                    result.esr = esr;
            }
            result.csv += "\r\n";
            result.line = std::format("{:<10} {:3} esr={} {}\n", row.split, row.index, row.mute ? "None" : std::format("{:.4f}", esr), row.file);
            result.ready = true;

            const std::lock_guard lock(printing);
            results[at] = std::move(result);
            for (; printed < results.size() && results[printed].ready; printed++)    // in order
                std::fputs(results[printed].line.c_str(), stdout);
            std::fflush(stdout);
        });
    std::vector<double> validations;
    for (const Result& result : results)
    {
        csv += result.csv;
        if (std::isfinite(result.esr))
            validations.push_back(result.esr);
    }
    if (!options.csv.empty())
        WriteAtomic(options.csv, csv);
    if (!validations.empty())
    {
        std::sort(validations.begin(), validations.end());
        const size_t half = validations.size() / 2;
        std::printf("Validations: %zu, median ESR %.5f, highest %.5f\n", validations.size(),
            validations.size() % 2 ? validations[half] : (validations[half - 1] + validations[half]) / 2, validations.back());
    }
    return 0;
}
}
