// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// Bolt's job (job.json, docs/job.md): checks every entry, builds the .pnam model and the initial weights.
// An unknown key is an error; problems are all collected instead of stopping at the first one.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpu_a2.h"
#include "job.h"
#include "modules.h"

namespace pnam
{
constexpr int JobVersion = 1;

// Invalid or unsupported job: one problem per line
struct JobError : std::runtime_error
{
    std::vector<std::string> problems;

    explicit JobError(const std::vector<std::string>& found) : std::runtime_error(Join(found)), problems(found) {}

    static std::string Join(const std::vector<std::string>& lines)
    {
        std::string text = "invalid job";
        for (const std::string& line : lines)
            text += "\n  - " + line;
        return text;
    }
};

// ---- checked reading

class Checker
{
public:
    std::vector<std::string> problems;

    void Say(const std::string& where, const std::string& what) { problems.push_back(where + ": " + what); }

    // An object with these keys and no others
    bool Keys(const Json& value, const std::string& where, std::initializer_list<const char*> required, std::initializer_list<const char*> optional = {})
    {
        if (!value.is_object())
        {
            Say(where, "must be an object");
            return false;
        }
        bool complete = true;
        for (const char* key : required)
            if (!value.contains(key))
                Say(where, std::string("missing \"") + key + "\""), complete = false;
        for (const auto& [key, ignored] : value.items())
        {
            auto same = [&, name = key](const char* k) { return name == k; };
            if (std::none_of(required.begin(), required.end(), same) && std::none_of(optional.begin(), optional.end(), same))
                Say(where, "unknown key \"" + key + "\"");
        }
        return complete;
    }

    // A missing key takes the fallback (Keys complains about the required ones)
    double Number(const Json& object, const char* key, const std::string& where, double fallback, double low, double high)
    {
        if (!object.contains(key))
            return fallback;
        const Json& value = object.at(key);
        const double number = value.is_number() ? value.get<double>() : NAN;
        if (!(number >= low && number <= high))
        {
            Say(where + "." + key, "must be a number between " + Short(low) + " and " + Short(high));
            return fallback;
        }
        return number;
    }

    size_t Whole(const Json& object, const char* key, const std::string& where, size_t fallback, size_t low, size_t high)
    {
        const size_t before = problems.size();
        const double number = Number(object, key, where, (double)fallback, (double)low, (double)high);
        if (problems.size() == before && number != std::floor(number))
        {
            Say(where + "." + key, "must be an integer");
            return fallback;
        }
        return (size_t)number;
    }

    bool Flag(const Json& object, const char* key, const std::string& where, bool fallback)
    {
        if (!object.contains(key))
            return fallback;
        if (!object.at(key).is_boolean())
        {
            Say(where + "." + key, "must be true or false");
            return fallback;
        }
        return object.at(key).get<bool>();
    }

    std::string Text(const Json& object, const char* key, const std::string& where, const std::string& fallback,
        std::initializer_list<const char*> choices = {})
    {
        if (!object.contains(key))
            return fallback;
        const std::string text = object.at(key).is_string() ? object.at(key).get<std::string>() : "";
        if (text.empty())
            Say(where + "." + key, "must be a non-empty string");
        else if (choices.size() && std::none_of(choices.begin(), choices.end(), [&](const char* c) { return text == c; }))
        {
            std::string list;
            for (const char* choice : choices)
                list += std::string(list.empty() ? "" : ", ") + choice;
            Say(where + "." + key, "\"" + text + "\" not supported (" + list + ")");
        }
        else
            return text;
        return fallback;
    }

    static std::string Short(double value)
    {
        char text[32];
        std::snprintf(text, sizeof text, "%g", value);
        return text;
    }
};

// ---- model

// The shape of the A2 (the same as in core/a2.h)
inline constexpr int A2Sizes[23] = { 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 15, 15, 6, 6, 6, 6, 6, 6, 6 };
inline constexpr int A2Steps[23] = { 1, 3, 7, 17, 41, 101, 239, 1, 3, 7, 17, 41, 101, 239, 1, 13, 1, 3, 7, 17, 41, 101, 239 };
inline constexpr size_t A2Head = 16;
inline constexpr size_t A2Channels[2] = { 3, 8 };    // Lite, Full

// A tensor of the base network, in .nam order
struct Tensor
{
    std::string name;
    size_t out = 0, rest = 0;    // rest = 1 for biases
    size_t fanIn = 0;            // inputs of each output, for the initial weights
    bool bias = false;
};

inline std::vector<Tensor> A2Tensors(size_t channels)
{
    const std::string array = "_layer_arrays.0.";
    std::vector<Tensor> tensors = { { array + "_rechannel.weight", channels, 1, 1, false } };
    for (size_t l = 0; l < 23; l++)
    {
        const std::string layer = array + "_layers." + std::to_string(l) + ".";
        const size_t fan = channels * A2Sizes[l];
        tensors.push_back({ layer + "_conv.weight", channels, fan, fan, false });
        tensors.push_back({ layer + "_conv.bias", channels, 1, fan, true });
        tensors.push_back({ layer + "_input_mixer.weight", channels, 1, 1, false });
        tensors.push_back({ layer + "_layer1x1.weight", channels, channels, channels, false });
        tensors.push_back({ layer + "_layer1x1.bias", channels, 1, channels, true });
    }
    tensors.push_back({ array + "_head_rechannel.weight", 1, channels * A2Head, channels * A2Head, false });
    tensors.push_back({ array + "_head_rechannel.bias", 1, 1, channels * A2Head, true });
    return tensors;
}

struct Hypernetwork
{
    std::vector<size_t> hidden;
    size_t rank = 4;
    std::string activation = "LeakyReLU";
    bool dilated = false;    // also modulates the dilated convolutions
};

struct Model
{
    Json payload;    // the .pnam with the initial weights
    Json shapes;     // hypernetwork tensors of each network, as in ParaNAM's template
};

// Same numbers on every compiler: the standard library's distributions do not guarantee that
class Random
{
public:
    explicit Random(uint32_t seed) : engine(seed) {}

    double Unit() { return (engine() >> 5) / 134217728.0; }    // [0, 1), 27 bits
    float Uniform(double bound) { return (float)(bound * (2 * Unit() - 1)); }
    float Normal(double deviation)
    {
        const double radius = std::sqrt(-2 * std::log(1 - Unit()));
        return (float)(deviation * radius * std::cos(6.283185307179586 * Unit()));
    }

private:
    std::mt19937 engine;
};

// The controls as they appear in the .pnam
inline Json ExportControls(const Json& controls)
{
    Json params = Json::array();
    for (const Json& control : controls)
    {
        Json p = { { "name", control.at("name") }, { "avoid_zero", false }, { "step", nullptr } };
        if (control.at("type") == "switch")
        {
            const Json& positions = control.at("positions");
            const Json& start = control.at("default");
            p["type"] = "switch";
            p["min"] = 0;
            p["max"] = positions.size() - 1;
            p["default"] = start.is_string() ? (size_t)(std::find(positions.begin(), positions.end(), start) - positions.begin())
                                             : start.get<size_t>();
            p["options"] = Json::array();
            for (size_t i = 0; i < positions.size(); i++)
                p["options"].push_back({ { "name", positions[i] }, { "value", i }, { "index_sw", i } });
        }
        else
        {
            p["type"] = "continuous";
            for (const char* key : { "min", "max", "default" })
                p[key] = control.at(key).get<double>();
            if (control.contains("step") && !control.at("step").is_null())
                p["step"] = control.at("step").get<double>();
            p["enum_names"] = nullptr;
        }
        if (control.contains("index"))
            p["index"] = control.at("index");
        params.push_back(std::move(p));
    }
    return params;
}

// The only layer array of an A2, as it is written in the .nam and in the .pnam
inline Json LayerConfig(size_t channels, bool fastTanh)
{
    const Json off = { { "active", false }, { "shift", true }, { "groups", 1 } };
    Json layer = { { "input_size", 1 }, { "condition_size", 1 },
        { "head", { { "out_channels", 1 }, { "kernel_size", A2Head }, { "bias", true } } }, { "channels", channels }, { "bottleneck", channels },
        { "kernel_sizes", A2Sizes }, { "dilations", A2Steps },
        { "activation", std::vector<Json>(23, fastTanh ? Json{ { "type", "Fasttanh" } } : Json{ { "type", "LeakyReLU" }, { "negative_slope", 0.01 } }) },
        { "head1x1", { { "active", false }, { "out_channels", 1 }, { "groups", 1 } } }, { "layer1x1", { { "active", true }, { "groups", 1 } } },
        { "groups_input", 1 }, { "groups_input_mixin", 1 }, { "gating_mode", std::vector<std::string>(23, "none") },
        { "secondary_activation", std::vector<Json>(23) }, { "slimmable", nullptr } };
    for (const char* film : { "conv_pre_film", "conv_post_film", "input_mixin_pre_film", "input_mixin_post_film", "activation_pre_film",
             "activation_post_film", "layer1x1_post_film", "head1x1_post_film" })
        layer[film] = off;
    return layer;
}

// Structure and initial weights. ParaNAM's rules: base and hidden layers uniform in +-1/sqrt(inputs) (like PyTorch), last
// hypernetwork layer at zero, normal anchor (0.01) on half of the low-rank components, so the product starts from zero
// but the gradient reaches both factors.
inline Model BuildModel(const Json& controls, const Json& metadata, const Hypernetwork& hyper, double headScale, int sampleRate, uint32_t seed,
    bool fastTanh = false)
{
    const Json params = ExportControls(controls);
    Json config = { { "hidden_sizes", hyper.hidden }, { "activation", hyper.activation }, { "mode", "low_rank" }, { "rank", hyper.rank },
        { "selector", Json::object() } };
    if (!hyper.dilated)
        config["selector"]["exclude_suffixes"] = { "_conv.weight" };

    size_t inputs = 0;
    for (const Json& p : params)
        inputs += p.at("type") == "switch" ? p.at("options").size() : 1;

    Random random(seed);
    Json submodels = Json::array(), shapes = Json::array(), weights = Json::array();
    for (size_t side = 0; side < 2; side++)
    {
        const size_t channels = A2Channels[side], offset = weights.size();
        Json map = Json::array();
        Vector anchor;
        size_t at = 0;

        for (const Tensor& tensor : A2Tensors(channels))
        {
            const size_t count = tensor.out * tensor.rest;
            for (size_t i = 0; i < count; i++)
                weights.push_back(random.Uniform(1 / std::sqrt((double)tensor.fanIn)));

            const bool convolution = tensor.name.ends_with("_conv.weight");
            if (!convolution || hyper.dilated)
            {
                Json target = { { "name", tensor.name }, { "mode", "full" }, { "numel", count }, { "export_offset", at } };
                if (tensor.out > 1 && tensor.rest > 1)
                {
                    const size_t rank = std::min({ hyper.rank, tensor.out, tensor.rest }), start = anchor.size();
                    target["mode"] = "low_rank";
                    target["rank"] = rank;
                    target["out_features"] = tensor.out;
                    target["rest_features"] = tensor.rest;
                    anchor.resize(start + rank * (tensor.out + tensor.rest), 0.0f);
                    float* u = anchor.data() + start;          // out x rank
                    float* v = u + tensor.out * rank;          // rank x rest
                    for (size_t r = 0; r < rank; r++)
                        for (size_t i = 0; i < (r % 2 ? tensor.rest : tensor.out); i++)
                            (r % 2 ? v[r * tensor.rest + i] : u[i * rank + r]) = random.Normal(0.01);
                }
                else
                    anchor.resize(anchor.size() + count, 0.0f);
                map.push_back(std::move(target));
            }
            at += count;
        }
        weights.push_back((float)headScale);
        const size_t base = at + 1;

        std::vector<size_t> widths = { inputs };
        widths.insert(widths.end(), hyper.hidden.begin(), hyper.hidden.end());
        widths.push_back(anchor.size());
        Json tensors = Json::array();
        for (size_t i = 0; i + 1 < widths.size(); i++)
        {
            const double bound = i + 2 == widths.size() ? 0.0 : 1 / std::sqrt((double)widths[i]);
            for (size_t n = 0; n < widths[i + 1] * (widths[i] + 1); n++)
                weights.push_back(bound == 0 ? 0.0f : random.Uniform(bound));
            tensors.push_back({ widths[i + 1], widths[i] });
            tensors.push_back(Json::array({ widths[i + 1] }));
        }
        for (float value : anchor)
            weights.push_back(value);
        shapes.push_back(std::move(tensors));

        Json layer = LayerConfig(channels, fastTanh);
        Json full = config;
        full["delta_map"] = std::move(map);
        submodels.push_back({ { "name", side ? "full" : "lite" }, { "max_value", side ? 1.0 : 0.5 }, { "architecture", "HyperWaveNet" },
            { "config", { { "layers", Json::array({ std::move(layer) }) }, { "head", nullptr }, { "head_scale", headScale },
                { "hypernet", std::move(full) }, { "params", params } } },
            { "weight_offset", offset }, { "weight_count", weights.size() - offset }, { "base_weight_count", base } });
    }

    Model model;
    model.shapes = std::move(shapes);
    model.payload = { { "version", "1.0.0" }, { "sample_rate", sampleRate }, { "metadata", metadata },
        { "architecture", "ParametricSlimmableContainer" }, { "weights", std::move(weights) },
        { "config", { { "size", "full" }, { "head_scale", headScale }, { "hypernet", std::move(config) }, { "submodels", std::move(submodels) },
            { "params", params } } } };
    return model;
}

// The same for a static model: no controls, so no hypernetwork, and each network with its own weights
inline Model BuildStaticModel(const Json& metadata, double headScale, int sampleRate, uint32_t seed, bool fastTanh)
{
    Random random(seed);
    Json submodels = Json::array();
    for (size_t side = 0; side < 2; side++)
    {
        Json weights = Json::array();
        for (const Tensor& tensor : A2Tensors(A2Channels[side]))
            for (size_t i = 0; i < tensor.out * tensor.rest; i++)
                weights.push_back(random.Uniform(1 / std::sqrt((double)tensor.fanIn)));
        weights.push_back((float)headScale);
        submodels.push_back({ { "max_value", side ? 1.0 : 0.5 },
            { "model", { { "version", "0.7.0" }, { "architecture", "WaveNet" }, { "metadata", metadata }, { "sample_rate", sampleRate },
                { "config", { { "layers", Json::array({ LayerConfig(A2Channels[side], fastTanh) }) }, { "head", nullptr }, { "head_scale", headScale } } },
                { "weights", std::move(weights) } } } });
    }
    Model model;
    model.shapes = Json::array();
    model.payload = { { "version", "0.7.0" }, { "sample_rate", sampleRate }, { "metadata", metadata }, { "weights", Json::array() },
        { "architecture", "SlimmableContainer" }, { "config", { { "submodels", std::move(submodels) } } } };
    return model;
}

// ---- job.json

inline uint64_t Fingerprint(const Json& value)
{
    uint64_t hash = 14695981039346656037ull;    // FNV-1a
    for (const unsigned char c : value.dump())
        hash = (hash ^ c) * 1099511628211ull;
    return hash ? hash : 1;
}

// The job folder, or the job.json file
inline bool IsBoltJob(const fs::path& path)
{
    return fs::is_regular_file(path) || fs::exists(path / "job.json");
}

inline fs::path JobDir(const fs::path& path)
{
    return fs::is_regular_file(path) ? fs::absolute(path).parent_path() : path;
}

class BoltJobReader
{
public:
    // Samples::Check looks at the header of the training WAVs, not at the samples
    static Job Load(const fs::path& path, const fs::path& dataDir, Samples samples, const LoadProgress& progress = {})
    {
        BoltJobReader reader(path, dataDir);
        reader.progress = progress;
        reader.Parse(samples);
        if (!reader.check.problems.empty())
            throw JobError(reader.check.problems);
        return std::move(reader.job);
    }

private:
    BoltJobReader(const fs::path& path, const fs::path& dataDir) :
        file(fs::is_regular_file(path) ? path : path / "job.json"), folder(dataDir)
    {
    }

    void Parse(Samples samples)
    {
        Json root;
        try
        {
            root = ReadJson(file);
        }
        catch (const std::exception& e)
        {
            check.Say("job.json", e.what());
            return;
        }
        if (!root.is_object() || root.value("format", Json()) != "bolt-job")
        {
            check.Say("format", "must be \"bolt-job\"");
            return;
        }
        if (root.value("version", Json()) != JobVersion)
        {
            check.Say("version", "this Bolt reads version " + std::to_string(JobVersion));
            return;
        }
        job.native = true;
        const Json type = root.contains("model") && root.at("model").is_object() ? root.at("model").value("type", Json()) : Json();
        if (type.is_string())
        {
            check.Text(root.at("model"), "type", "model", "", { "hyper-a2", "a2" });
            if (!check.problems.empty())
                return;
        }
        job.isStatic = type == "a2";    // no controls: a .nam
        if (!(job.isStatic ? check.Keys(root, "job", { "format", "version", "model", "data", "training" }, { "metadata" })
                : check.Keys(root, "job", { "format", "version", "model", "controls", "data", "training" }, { "metadata", "linear_volume" })))
            return;
        const Json controls = job.isStatic ? Json::array() : root.at("controls");

        ReadTraining(root.at("training"));
        if (!job.isStatic)
            ReadControls(controls);
        if (root.contains("linear_volume"))
            ReadLinearVolume(root.at("linear_volume"), controls);
        ReadModel(root.at("model"));
        job.metadata = root.value("metadata", Json::object());
        if (!job.metadata.is_object())
            check.Say("metadata", "must be an object");

        const bool sound = check.problems.empty();    // without valid controls the captures would only repeat the same errors
        if (sound)
            Assemble(root);
        if (samples == Samples::None)
        {
            const Json& data = root.at("data");
            for (const bool training : { true, false })
                if (const char* split = training ? "train" : "validation"; data.is_object() && data.contains(split))
                    (training ? job.train : job.validation).resize(data.at(split).size());
            return;
        }
        const bool read = samples == Samples::All;
        ReadData(root.at("data"), controls, read && sound, sound);
        if (!read || !check.problems.empty())
            return;
        if (job.isStatic)
        {
            NormalizeStatic(job);
            // The head scale in the checkpoint goes with the level of this capture: with another one it is another model
            job.signature = Fingerprint({ job.signature, job.normalization });
        }
        WeighCaptures(job);
    }

    void ReadModel(const Json& model)
    {
        if (!(job.isStatic ? check.Keys(model, "model", { "type", "widths" }, { "head_scale", "activation" })
                : check.Keys(model, "model", { "type", "widths", "hypernetwork" }, { "head_scale", "activation" })))
            return;
        check.Text(model, "type", "model", "hyper-a2", { "hyper-a2", "a2" });
        headScale = check.Number(model, "head_scale", "model", 0.01, 1e-6, 1000);
        job.fastTanh = check.Text(model, "activation", "model", "LeakyReLU", { "LeakyReLU", "Fasttanh" }) == "Fasttanh";

        std::set<std::string> widths;
        if (model.at("widths").is_array())
            for (const Json& width : model.at("widths"))
                widths.insert(width.is_string() ? width.get<std::string>() : "?");
        job.active[0] = widths.count("lite") != 0;
        job.active[1] = widths.count("full") != 0;
        if (widths.empty() || widths.size() != (size_t)job.active[0] + job.active[1])
            check.Say("model.widths", "must be a list with \"lite\", \"full\" or both");

        if (job.isStatic)
            return;
        const Json& h = model.at("hypernetwork");
        if (!check.Keys(h, "model.hypernetwork", { "hidden", "rank" }, { "activation", "dilated_convolutions" }))
            return;
        hyper.rank = check.Whole(h, "rank", "model.hypernetwork", 4, 1, 64);
        hyper.activation = check.Text(h, "activation", "model.hypernetwork", "LeakyReLU", { "LeakyReLU", "ReLU" });
        hyper.dilated = check.Flag(h, "dilated_convolutions", "model.hypernetwork", false);
        bool good = h.at("hidden").is_array();
        if (good)
            for (const Json& width : h.at("hidden"))
                if (width.is_number_integer() && width.get<int64_t>() >= 1 && width.get<int64_t>() <= 4096)
                    hyper.hidden.push_back(width.get<size_t>());
                else
                    good = false;
        if (!good)
            check.Say("model.hypernetwork.hidden", "must be a list of layer sizes (integers from 1 to 4096)");
    }

    void ReadControls(const Json& controls)
    {
        if (!controls.is_array() || controls.empty())
        {
            check.Say("controls", "must be a list with at least one control");
            return;
        }
        std::set<std::string> names;
        for (size_t i = 0; i < controls.size(); i++)
        {
            const Json& control = controls[i];
            std::string where = "controls[" + std::to_string(i) + "]";
            const std::string type = control.is_object() ? check.Text(control, "type", where, "", { "knob", "switch" }) : "";
            const bool isSwitch = type == "switch";
            if (type.empty() && control.is_object() && control.contains("type"))
                continue;
            if (!(isSwitch ? check.Keys(control, where, { "name", "type", "positions", "default" }, { "index" })
                           : check.Keys(control, where, { "name", "type", "min", "max", "default" }, { "step", "index" })))
                continue;
            const std::string name = check.Text(control, "name", where, "");
            if (!name.empty() && !names.insert(name).second)
                check.Say(where, "duplicate name \"" + name + "\"");
            if (!name.empty())
                where += " (" + name + ")";
            if (control.contains("index"))
                check.Whole(control, "index", where, 0, 0, 1000);

            if (isSwitch)
            {
                std::set<std::string> positions;
                if (control.at("positions").is_array())
                    for (const Json& position : control.at("positions"))
                        if (position.is_string())
                            positions.insert(position.get<std::string>());
                if (positions.size() < 2 || positions.size() != control.at("positions").size())
                    check.Say(where + ".positions", "at least two different names");
                else
                    Position(control.at("default"), control, where + ".default");
                continue;
            }
            const double low = check.Number(control, "min", where, 0, -1e9, 1e9), high = check.Number(control, "max", where, 1, -1e9, 1e9);
            if (!(low < high))
                check.Say(where, "min must be less than max");
            else
                check.Number(control, "default", where, low, low, high);
            if (control.contains("step") && !control.at("step").is_null())
                check.Number(control, "step", where, 1, 1e-9, 1e9);
        }
    }

    // A volume after the network, as ParaNAM Trainer measures it: copied into the .pnam, never trained
    void ReadLinearVolume(const Json& volume, const Json& controls)
    {
        const std::string where = "linear_volume";
        if (!check.Keys(volume, where, { "schema_version", "name", "min", "max", "default", "index", "reference", "interpolation",
                "points", "segments", "smoothing_ms" }))
            return;
        if (volume.at("schema_version") != 1)
            check.Say(where + ".schema_version", "this Bolt knows version 1");
        const std::string name = check.Text(volume, "name", where, "");
        if (controls.is_array())
            for (const Json& control : controls)
                if (control.is_object() && control.value("name", Json()) == name)
                    check.Say(where, "\"" + name + "\" is also in controls");
        check.Text(volume, "interpolation", where, "", { "pchip" });
        check.Whole(volume, "index", where, 0, 0, 1000);
        check.Number(volume, "smoothing_ms", where, 0, 0, 1000);
        const double low = check.Number(volume, "min", where, 0, -1e9, 1e9), high = check.Number(volume, "max", where, 1, -1e9, 1e9);
        if (!(low < high))
        {
            check.Say(where, "min must be less than max");
            return;
        }
        check.Number(volume, "default", where, low, low, high);
        check.Number(volume, "reference", where, low, low, high);

        const auto numbers = [](const Json& list, size_t count)
            {
                return list.is_array() && list.size() == count
                    && std::all_of(list.begin(), list.end(), [](const Json& v) { return v.is_number() && std::isfinite(v.get<double>()); });
            };
        const Json& points = volume.at("points");
        const Json& segments = volume.at("segments");
        bool good = points.is_array() && points.size() >= 2;
        for (size_t i = 0; good && i < points.size(); i++)
            good = numbers(points[i], 2) && points[i][1].get<double>() >= 0 && (i == 0 || points[i - 1][0].get<double>() < points[i][0].get<double>());
        if (!good || points.front()[0].get<double>() != low || points.back()[0].get<double>() != high)
        {
            check.Say(where + ".points", "must be [position, gain] pairs from min to max, with growing positions");
            return;
        }
        good = segments.is_array() && segments.size() + 1 == points.size();
        for (size_t i = 0; good && i < segments.size(); i++)
        {
            const Json& s = segments[i];
            good = s.is_object() && s.value("left", Json()) == points[i][0] && s.value("right", Json()) == points[i + 1][0]
                && numbers(s.value("coefficients", Json()), 4);
        }
        if (!good)
            check.Say(where + ".segments", "must be one per pair of points, with left, right and 4 coefficients");
    }

    // Name or number of a switch position
    void Position(const Json& value, const Json& control, const std::string& where)
    {
        const Json& positions = control.at("positions");
        const bool good = value.is_string() ? std::find(positions.begin(), positions.end(), value) != positions.end()
            : value.is_number() && value.get<double>() == std::floor(value.get<double>()) && value.get<double>() >= 0
                && value.get<double>() < (double)positions.size();
        if (!good)
            check.Say(where, value.dump() + " is not a position of the switch");
    }

    void ReadTraining(const Json& t)
    {
        if (!(job.isStatic ? check.Keys(t, "training", { "epochs", "batch", "window", "network_rate", "loss" },
                    { "seed", "half_precision", "weight_decay", "clip", "initial_weights", "modules" })
                : check.Keys(t, "training", { "epochs", "batch", "window", "network_rate", "hypernetwork_rate", "loss" },
                    { "seed", "half_precision", "weight_decay", "clip", "initial_weights", "modules" })))
            return;
        job.epochs = check.Whole(t, "epochs", "training", 1, 1, 1000000);
        job.batch = check.Whole(t, "batch", "training", 16, 1, 1024);
        job.frames = check.Whole(t, "window", "training", 8192, 64, 1 << 20);
        job.seed = (uint32_t)check.Whole(t, "seed", "training", 938, 0, UINT32_MAX);
        job.half = check.Flag(t, "half_precision", "training", false);
        job.decay = check.Number(t, "weight_decay", "training", 0, 0, 1);
        if (t.contains("clip") && !t.at("clip").is_null())
            job.clip = check.Number(t, "clip", "training", 0, 1e-9, 1e9);
        if (t.contains("initial_weights"))
            initialWeights = check.Text(t, "initial_weights", "training", "");
        if (t.contains("modules"))
            job.modules = ReadModules(t.at("modules"), job.isStatic, "training.modules",
                [&](const std::string& where, const std::string& what) { check.Say(where, what); });

        auto rate = [&](const char* key, double& start, double& gamma, double& every)
            {
                const std::string where = std::string("training.") + key;
                if (!check.Keys(t.at(key), where, { "start" }, { "factor", "every" }))
                    return;
                start = check.Number(t.at(key), "start", where, 0, 0, 1);
                gamma = check.Number(t.at(key), "factor", where, 1, 0, 1);
                every = check.Number(t.at(key), "every", where, 1, 1e-6, 1e12);
            };
        rate("network_rate", job.audioRate, job.audioGamma, job.audioStepSize);
        if (!job.isStatic)
            rate("hypernetwork_rate", job.hyperRate, job.hyperGamma, job.hyperStepSize);

        const Json& loss = t.at("loss");
        const std::string where = "training.loss";
        if (job.isStatic)
        {
            // One capture, brought to -18 dBFS: there are no levels to balance
            if (!check.Keys(loss, where, { "waveform", "spectral_weight" }, { "spectral_convergence" }))
                return;
            check.Text(loss, "waveform", where, "mse", { "mse" });
            job.waveform = "mse";
            CheckWaveform();
            ReadSpectral(loss, where);
            job.advanced = t;
            return;
        }
        const std::string waveform = loss.is_object() ? check.Text(loss, "waveform", where, "", { "mse", "dual_file_esr" }) : "";
        if (waveform.empty() && loss.is_object() && loss.contains("waveform"))
            return;
        const bool dual = waveform == "dual_file_esr";
        if (!(dual ? check.Keys(loss, where, { "waveform", "spectral_weight", "pre_emphasis", "raw_weight", "floor_db", "scale" },
                         { "spectral_convergence", "level_exponent", "mute_reference_level", "mute_weight" })
                   : check.Keys(loss, where, { "waveform", "spectral_weight" }, { "spectral_convergence", "level_exponent", "mute_reference_level", "mute_weight" })))
            return;
        job.waveform = waveform;
        ReadSpectral(loss, where);
        job.preEmphasis = check.Number(loss, "pre_emphasis", where, job.preEmphasis, 0, 1);
        job.rawWeight = check.Number(loss, "raw_weight", where, 1, 0, 1e6);
        job.floorDb = check.Number(loss, "floor_db", where, 30, 0, 300);
        job.lossScale = check.Number(loss, "scale", where, 1, 1e-12, 1e12);
        job.levelExponent = check.Number(loss, "level_exponent", where, 0, 0, 10);
        job.muteReference = check.Flag(loss, "mute_reference_level", where, false);
        if (loss.contains("mute_weight"))
            job.muteWeight = check.Number(loss, "mute_weight", where, 1, 0, 100);
        CheckWaveform();
        job.advanced = t;
    }

    void CheckWaveform()
    {
        if (const std::string problem = WaveformProblem(job); !problem.empty())
            check.Say("training.modules", problem);
    }

    void ReadSpectral(const Json& loss, const std::string& where)
    {
        job.mrstftWeight = check.Number(loss, "spectral_weight", where, 0, 0, 1e6);
        job.spectralConvergence = check.Flag(loss, "spectral_convergence", where, true);
        if (job.mrstftWeight > 0 && job.frames <= 1024)
            check.Say("training.window", "the spectral loss needs more than 1024 samples");
    }

    // The initial weights of the job, if it gives them
    bool GivenWeights(size_t count, Vector& values)
    {
        if (initialWeights.empty())
            return false;
        const fs::path path = JobDir(file) / fs::u8path(initialWeights);
        std::ifstream in(path, std::ios::binary);
        const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        if (bytes.size() != count * sizeof(float))
        {
            check.Say("training.initial_weights", path.string() + ": needs " + std::to_string(count) + " float32");
            return false;
        }
        values.resize(count);
        std::memcpy(values.data(), bytes.data(), bytes.size());
        return true;
    }

    void AssembleStatic()
    {
        Model model = BuildStaticModel(job.metadata, headScale, job.sampleRate, job.seed, job.fastTanh);
        Json& submodels = model.payload["config"]["submodels"];
        size_t total = 0, at = 0;
        for (const Json& sub : submodels)
            total += sub.at("model").at("weights").size();
        if (Vector given; GivenWeights(total, given))    // Lite, then Full, each with its head scale
            for (Json& sub : submodels)
            {
                Json& weights = sub["model"]["weights"];
                const size_t count = weights.size();
                weights = Vector(given.begin() + at, given.begin() + at + count);
                at += count;
            }
        const std::array<Vector, 2> filterWeights = AttachFilter(job, model.payload);
        for (size_t side = 0; side < 2; side++)
            LoadStaticBranch(job, side, submodels.at(side).at("model").at("weights"));
        // The last 1x1 convolution feeds no other layer: its weights do not affect the output
        for (size_t side = 0; side < 2; side++)
        {
            const size_t c = A2Channels[side], end = job.branches[side].params[0].size() - c * A2Head - 1;
            job.inactive[side] = { { end - c * c - c, end } };
        }
        AddFilterWeights(job, filterWeights);
        job.shapes = std::move(model.shapes);
        job.payload = std::move(model.payload);
        Json network = { { "type", "a2" }, { "head_scale", headScale }, { "widths", { job.active[0], job.active[1] } }, { "sample_rate", job.sampleRate } };
        if (job.fastTanh)    // the usual one is not named: the checkpoints made before this stay good
            network["activation"] = "Fasttanh";
        if (const ModuleChoice* choice = FilterChoice(job.modules))
            network["filter"] = { choice->name, choice->values };
        job.signature = Fingerprint(network);
    }

    // Model, weights and fingerprints, once the entries are checked
    void Assemble(const Json& root)
    {
        const Json& data = root.at("data");
        job.sampleRate = data.is_object() && data.contains("sample_rate")
            ? (int)check.Whole(data, "sample_rate", "data", 48000, 8000, 384000) : 48000;
        if (job.isStatic)
        {
            AssembleStatic();
            return;
        }
        Model model = BuildModel(root.at("controls"), job.metadata, hyper, headScale, job.sampleRate, job.seed, job.fastTanh);

        if (Vector given; GivenWeights(model.payload.at("weights").size(), given))
            model.payload["weights"] = given;
        for (size_t side = 0; side < 2; side++)
            job.branches[side] = LoadBranch(model.payload, side, model.shapes, job.headScale[side]);
        job.shapes = std::move(model.shapes);
        job.payload = std::move(model.payload);
        if (root.contains("linear_volume"))
            job.payload["extensions"] = { { "linear_volume", root.at("linear_volume") } };

        job.inputs = InputCount(job.payload.at("config").at("params"));
        AttachConditioner(job);

        // What resuming cannot change: the network with its inputs, always written the same way
        Json network = job.payload.at("config");
        for (Json& p : network["params"])
            p.erase("index"), p.erase("step"), p.erase("default");
        network.erase("submodels");
        network["widths"] = { job.active[0], job.active[1] };
        network["sample_rate"] = job.sampleRate;
        if (job.fastTanh)    // as for the static one
            network["activation"] = "Fasttanh";
        if (const ModuleChoice* choice = ConditionerChoice(job.modules))
            network["conditioner"] = { choice->name, choice->values };
        job.signature = Fingerprint(network);
    }

    void ReadData(const Json& data, const Json& controls, bool read, bool sound)
    {
        if (!check.Keys(data, "data", { "folder", "input", "train", "validation" }, { "sample_rate", "train_range", "validation_range" }))
            return;
        const std::string named = check.Text(data, "folder", "data", "."), input = check.Text(data, "input", "data", "");
        if (folder.empty())
            folder = JobDir(file) / fs::u8path(named);    // an absolute path stays as it is
        if (!fs::is_directory(folder))
        {
            check.Say("data.folder", "folder not found: " + folder.string());
            sound = false;
        }

        Json seen = Json::array();
        size_t useful = 0, done = 0;
        const size_t total = data.at("train").size() + data.at("validation").size();
        for (const bool training : { true, false })
        {
            const std::string split = training ? "train" : "validation";
            const Json common = Range(data, (split + "_range").c_str(), "data");
            const Json& rows = data.at(split);
            if (!rows.is_array() || rows.empty())
            {
                check.Say("data." + split, "must be a list with at least one capture");
                continue;
            }
            if (training && job.isStatic && rows.size() > 1)
            {
                check.Say("data.train", "a static model (\"a2\") is made from one capture, here there are " + std::to_string(rows.size()));
                continue;
            }
            for (size_t i = 0; i < rows.size(); i++)
            {
                const Json& item = rows[i];
                const std::string where = "data." + split + "[" + std::to_string(i) + "]";
                if (job.isStatic)
                {
                    if (!check.Keys(item, where, { "file" }, { "input", "range", "delay", "input_gain_db", "output_scale" }))
                        continue;
                }
                else if (!(training ? check.Keys(item, where, { "file", "controls" }, { "input", "range", "delay", "input_gain_db", "output_scale", "mute" })
                               : check.Keys(item, where, { "file", "controls" }, { "input", "range", "delay", "input_gain_db", "output_scale" })))
                    continue;
                const size_t before = check.problems.size();
                Json row = item.contains("range") ? Range(item, "range", where) : common;
                const std::string y = check.Text(item, "file", where, ""), x = check.Text(item, "input", where, input);
                row["x_path"] = Utf8Path(folder / fs::u8path(x));
                row["y_path"] = Utf8Path(folder / fs::u8path(y));
                row["params"] = job.isStatic ? Json::object() : item.at("controls");
                row["input_gain"] = check.Number(item, "input_gain_db", where, 0, -200, 200);
                row["y_scale"] = check.Number(item, "output_scale", where, 1, -1e6, 1e6);
                row["delay"] = check.Number(item, "delay", where, 0, -1e6, 1e6);
                if (row["delay"].get<double>() != std::floor(row["delay"].get<double>()))
                    check.Say(where + ".delay", "must be a whole number of samples");
                const bool mute = check.Flag(item, "mute", where, false);
                if (sound && !job.isStatic)
                    Settings(item.at("controls"), controls, where);
                if (!sound || check.problems.size() != before)
                    continue;
                try
                {
                    useful += Add(row, training, mute, read, where);
                }
                catch (const std::exception& e)
                {
                    check.Say(where, e.what());
                }
                if (progress)
                    progress(++done, total);
                if (!training)
                {
                    Json entry = item;
                    entry["input"] = x;
                    entry["bounds"] = { row["start_seconds"], row["stop_seconds"] };
                    seen.push_back(std::move(entry));
                }
            }
        }
        if (check.problems.empty() && useful == 0)
            check.Say("data.validation", "all silent: there is no ESR to measure, and without an ESR no model can be chosen");
        job.validationSignature = Fingerprint(seen);
    }

    // Checks a capture and, if read, loads it. Returns 1 for a validation that is not silent
    size_t Add(const Json& row, bool training, bool mute, bool read, const std::string& where)
    {
        const WavInfo x = ProbeWav(fs::u8path(row.at("x_path").get<std::string>())), y = ProbeWav(fs::u8path(row.at("y_path").get<std::string>()));
        const size_t before = check.problems.size();
        for (const WavInfo* info : { &x, &y })
        {
            const std::string which = info == &x ? "input: " : "capture: ";
            if (!info->Readable())
                check.Say(where, which + "needs a mono WAV, 16, 24, 32-bit or 32-bit float");
            if (info->rate != (uint32_t)job.sampleRate)
                check.Say(where, which + std::to_string(info->rate) + " Hz instead of " + std::to_string(job.sampleRate));
        }
        if (x.frames != y.frames)
            check.Say(where, "input and capture have different lengths (" + std::to_string(x.frames) + " and " + std::to_string(y.frames) + " samples)");
        if (check.problems.size() != before)
            return 0;

        const auto [start, stop] = Bounds(row, (long long)x.frames, job.sampleRate);
        const long long length = stop - start - std::llabs((long long)row.at("delay").get<double>());
        if (training)
        {
            const long long windows = std::max<long long>(0, length - (long long)(ReceptiveField + job.filterContext)) / (long long)job.frames;
            if (windows < (long long)job.batch)
            {
                check.Say(where, "too short: " + std::to_string(windows) + " windows, less than a batch (" + std::to_string(job.batch)
                    + "), it would never be used");
                return 0;
            }
        }
        else if (length <= (long long)(ReceptiveField + job.filterContext))
        {
            check.Say(where, "shorter than the receptive field (" + std::to_string(ReceptiveField + job.filterContext) + " samples)");
            return 0;
        }
        if (training && !read)
            return 0;

        Capture capture = LoadCapture(row, job.payload.at("config").value("params", Json::array()), job.sampleRate, {});
        capture.synthetic = mute;
        if (training)
        {
            job.train.push_back(std::move(capture));
            return 0;
        }
        const bool sounds = std::any_of(capture.target.begin() + ReceptiveField + job.filterContext, capture.target.end(), [](float v) { return v != 0; });
        job.validation.push_back(std::move(capture));
        return sounds ? 1 : 0;
    }

    Json Range(const Json& object, const char* key, const std::string& where)
    {
        Json row = { { "start_seconds", nullptr }, { "stop_seconds", nullptr } };
        if (!object.contains(key))
            return row;
        const Json& range = object.at(key);
        auto good = [](const Json& v) { return v.is_null() || (v.is_number() && std::isfinite(v.get<double>())); };
        if (!range.is_array() || range.size() != 2 || !good(range[0]) || !good(range[1]))
            check.Say(where + "." + key, "must be two values in seconds [start, end], or null");
        else
            row["start_seconds"] = range[0], row["stop_seconds"] = range[1];
        return row;
    }

    // One setting of the controls: all of them, no extra ones, within their ranges
    void Settings(const Json& values, const Json& controls, const std::string& where)
    {
        if (!values.is_object())
        {
            check.Say(where + ".controls", "must be an object");
            return;
        }
        size_t known = 0;
        for (const Json& control : controls)
        {
            const std::string name = control.at("name");
            if (!values.contains(name))
            {
                check.Say(where + ".controls", "missing \"" + name + "\"");
                continue;
            }
            known++;
            if (control.at("type") == "switch")
                Position(values.at(name), control, where + ".controls." + name);
            else
                check.Number(values, name.c_str(), where + ".controls", 0, control.at("min"), control.at("max"));
        }
        if (known != values.size())
            for (const auto& [name, value] : values.items())
                if (std::none_of(controls.begin(), controls.end(), [&, n = name](const Json& c) { return c.at("name") == n; }))
                    check.Say(where + ".controls", "unknown control \"" + name + "\"");
    }

    static std::string Utf8Path(const fs::path& path)
    {
        const std::u8string text = path.u8string();
        return std::string(text.begin(), text.end());
    }

    fs::path file, folder;
    Checker check;
    Hypernetwork hyper;
    double headScale = 0.01;
    LoadProgress progress;
    std::string initialWeights;
    Job job;
};

// The job in a folder: Bolt's if there is a job.json, otherwise ParaNAM Trainer's
inline Job LoadJob(const fs::path& path, const fs::path& dataDir, Samples samples = Samples::All, const LoadProgress& progress = {})
{
    return IsBoltJob(path) ? BoltJobReader::Load(path, dataDir, samples, progress) : LoadParanamJob(path, dataDir, samples, progress);
}
}
