// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// bolt new: writes job.json for a folder of captures (docs/job.md, "Making a job"). Three sources, in this order:
//   a ParaNAM Trainer project (capture_project.json for the controls, data.json for the captures), parametric or static
//   a ParaNAM capture dataset ("format": "paranam.capture-dataset", a public format)
//   input.wav and captures named after their settings: drive-4.5_tone-7.wav; with a single capture, a static model (.nam)
// The job is checked like bolt check does; if it cannot be trained nothing is written.
#pragma once

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "bolt_job.h"

namespace pnam
{
using OrderedJson = nlohmann::ordered_json;

struct NewOptions
{
    std::string name;
    size_t epochs = 100;
    long long delay = 0;    // samples, only for captures described by their names
    bool fullOnly = false, half = false, force = false;
    std::vector<std::pair<std::string, Json>> set;    // --set: recipe values, by their name in "training" (loss.spectral_weight)
    std::optional<double> skipStart;    // seconds of the input left out at the start; not given = the usual of each kind of job
};

struct NewResult
{
    fs::path file;
    std::string source;
    std::vector<std::string> notes;    // what was chosen, to be read by a person
};

class JobMaker
{
public:
    static NewResult Make(const fs::path& path, const NewOptions& options, const LoadProgress& progress)
    {
        JobMaker maker(path, options);
        maker.Read();
        maker.Listen(progress);
        maker.Write();
        return std::move(maker.result);
    }

    // bolt train INPUT.wav CAPTURE.wav: the job of a static model, in a folder named after the capture, next to it.
    // If the job is already there (same files) it is left as it is, and the training goes on from its checkpoint
    static NewResult MakePair(const fs::path& input, const fs::path& capture, const NewOptions& options, const LoadProgress& progress)
    {
        for (const fs::path& file : { input, capture })
        {
            Fail(Lower(Utf8(file.extension())) == ".wav", "two WAVs are needed, the input and the capture: " + Utf8(file));
            Fail(fs::is_regular_file(file), "not found: " + Utf8(file));
        }
        Fail(!fs::equivalent(input, capture), "the input and the capture are the same file: " + Utf8(input));
        const fs::path folder = capture.parent_path() / capture.stem();
        const bool fresh = !fs::exists(folder);
        if (!fresh)
        {
            Fail(fs::exists(folder / "job.json"), Utf8(folder) + " already exists and is not a Bolt job: rename it, or the capture");
            Fail(SameFiles(folder, input, capture), Utf8(folder) + " holds the job of other files: rename it, or the capture");
            Fail(options.name.empty() && !options.delay && !options.fullOnly && !options.half && options.set.empty() && !options.skipStart,
                Utf8(folder) + " already holds this job: only --epochs and --gpus can change (to start again, rename or delete the folder)");
            NewResult result;
            result.file = folder / "job.json";
            return result;
        }

        fs::create_directory(folder);
        try
        {
            JobMaker maker(folder, options);
            maker.result.source = "two WAVs";
            maker.Single(Utf8(fs::proximate(capture, folder)), Utf8(fs::proximate(input, folder)), Utf8(capture.stem()));
            maker.Listen(progress);
            Fail(!maker.train.front().mute, "the capture is silent: " + Utf8(capture));
            maker.Write();
            return std::move(maker.result);
        }
        catch (...)
        {
            std::error_code ignored;
            fs::remove(folder, ignored);    // only if empty
            throw;
        }
    }

private:
    struct Row
    {
        std::string file, input;
        Json controls;
        Json start, stop;    // seconds, null = the whole file
        long long delay = 0;
        double scale = 1;
        bool mute = false;
    };

    // Seconds of the input not used for training: NAM's inputs start with calibration signals, the end is for validation
    static constexpr double TrainStart = 10, TrainStop = -9;
    // Peaks below this are silence: under the last bit of a 16-bit file
    static constexpr float Silence = 3.16e-5f;    // -90 dBFS

    // Is the job in this folder the one of these two files?
    static bool SameFiles(const fs::path& folder, const fs::path& input, const fs::path& capture)
    {
        try
        {
            const Json job = Parse(folder / "job.json");
            const Json& data = job.at("data");
            const fs::path base = folder / fs::u8path(data.at("folder").get<std::string>());
            const auto same = [&](const Json& name, const fs::path& file) { return fs::equivalent(base / fs::u8path(name.get<std::string>()), file); };
            return data.at("train").size() == 1 && same(data.at("input"), input) && same(data.at("train")[0].at("file"), capture);
        }
        catch (const std::exception&)
        {
            return false;    // not a job we wrote, or files that are no longer there
        }
    }

    JobMaker(const fs::path& path, const NewOptions& options) : options(options)
    {
        Fail(fs::exists(path), "not found: " + Utf8(path));
        manifest = fs::is_regular_file(path) ? path : fs::path();
        folder = manifest.empty() ? path : fs::absolute(path).parent_path();
        result.file = folder / "job.json";
        Fail(options.force || !fs::exists(result.file), Utf8(result.file) + " already exists (--force replaces it)");
    }

    static void Fail(bool condition, const std::string& what)
    {
        if (!condition)
            throw JobError({ what });
    }

    static std::string Utf8(const fs::path& path)
    {
        const std::u8string text = path.generic_u8string();
        return std::string(text.begin(), text.end());
    }

    static std::string Lower(std::string text)
    {
        std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return (char)std::tolower(c); });
        return text;
    }

    static std::string Count(size_t n, const std::string& what) { return std::to_string(n) + " " + what + (n == 1 ? "" : "s"); }

    void Read()
    {
        if (manifest.empty() && fs::exists(folder / "capture_project.json"))
            manifest = folder / "capture_project.json";
        if (manifest.empty())
            for (const fs::path& file : Files(".json"))
                if (const Json json = Parse(file); json.is_object() && json.value("format", Json()) == "paranam.capture-dataset")
                {
                    Fail(manifest.empty(), "two capture datasets, choose one: " + Utf8(manifest.filename()) + ", " + Utf8(file.filename()));
                    manifest = file;
                }
        if (manifest.empty())
            ReadNames();
        else if (manifest.filename() == "capture_project.json")
            ReadProject();
        else
            ReadDataset();
        if (!check.problems.empty())
            throw JobError(check.problems);
    }

    std::vector<fs::path> Files(const std::string& extension) const
    {
        std::vector<fs::path> files;
        for (const auto& entry : fs::directory_iterator(folder))
            if (entry.is_regular_file() && Lower(Utf8(entry.path().extension())) == extension)
                files.push_back(entry.path());
        std::sort(files.begin(), files.end());
        return files;
    }

    // Not JSON = null: other files in the folder are none of our business
    static Json Parse(const fs::path& path)
    {
        std::ifstream file(path);
        return Json::parse(file, nullptr, false);
    }

    // ---- captures named after their settings

    struct Named
    {
        fs::path file;
        bool validation = false;
        std::vector<std::pair<std::string, std::string>> settings;
    };

    static bool Numeric(const std::string& text, double& value)
    {
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
        return error == std::errc() && end == text.data() + text.size() && std::isfinite(value);
    }

    // "drive-4.5", "mid-cut--3" (minus three), "mode-fat"; the name keeps its own dashes
    static bool Setting(const std::string& part, std::pair<std::string, std::string>& setting)
    {
        double ignored;
        for (size_t dash = part.find('-', 1); dash != std::string::npos; dash = part.find('-', dash + 1))
            if (Numeric(part.substr(dash + 1), ignored))
            {
                setting = { part.substr(0, dash), part.substr(dash + 1) };
                return true;
            }
        const size_t dash = part.rfind('-');
        if (dash == std::string::npos || dash == 0 || dash + 1 == part.size())
            return false;
        setting = { part.substr(0, dash), part.substr(dash + 1) };
        return true;
    }

    // v001, val, valid, validation3: a number and one letter may follow
    static bool ValidationMark(std::string text)
    {
        text = Lower(text);
        if (!text.empty() && std::isalpha((unsigned char)text.back()) && text.size() > 1 && std::isdigit((unsigned char)text[text.size() - 2]))
            text.pop_back();
        while (!text.empty() && std::isdigit((unsigned char)text.back()))
            text.pop_back();
        return text == "v" || text == "val" || text == "valid" || text == "validation";
    }

    // A single capture: a static model
    void Single(const std::string& capture, const std::string& input, const std::string& name)
    {
        isStatic = true;
        Row row;
        row.file = capture;
        row.input = input;
        row.controls = Json::object();
        row.delay = options.delay;
        row.stop = TrainStop;    // from the start of the input, unless it repeats the validation: see Write()
        train = { row };
        row.start = TrainStop, row.stop = Json();
        validation = { row };
        metadata["name"] = name;
    }

    void ReadNames()
    {
        result.source = "file names";
        std::vector<Named> captures;
        fs::path input;
        for (const fs::path& file : Files(".wav"))
        {
            const std::string stem = Utf8(file.stem());
            if (Lower(stem) == "input")
            {
                input = file;
                continue;
            }
            Named capture{ file };
            std::set<std::string> seen;
            for (size_t at = 0; at <= stem.size();)
            {
                const size_t end = std::min(stem.find('_', at), stem.size());
                const std::string part = stem.substr(at, end - at);
                std::pair<std::string, std::string> setting;
                if (Setting(part, setting))
                {
                    setting.first[0] = (char)std::toupper((unsigned char)setting.first[0]);
                    if (!seen.insert(setting.first).second)
                        check.Say(Utf8(file.filename()), "\"" + setting.first + "\" is there twice");
                    capture.settings.push_back(std::move(setting));
                }
                else if (at == 0)
                    capture.validation = ValidationMark(part);
                at = end + 1;
            }
            captures.push_back(std::move(capture));
        }
        isStatic = captures.size() == 1;    // nothing to turn
        for (const Named& capture : captures)
            if (!isStatic && capture.settings.empty())
                check.Say(Utf8(capture.file.filename()), "no settings in the name (expected something like drive-4.5_tone-7.wav)");
        if (input.empty())
            check.Say("input.wav", "missing: the signal that was played through the device");
        if (captures.empty())
            check.Say(Utf8(folder), "no captures (expected something like drive-4.5_tone-7.wav)");
        if (!check.problems.empty())
            return;

        if (isStatic)
        {
            Single(Utf8(captures.front().file.filename()), Utf8(input.filename()), Utf8(captures.front().file.stem()));
            return;
        }

        const std::vector<std::string> names = Names(captures.front());
        for (const Named& capture : captures)
        {
            std::vector<std::string> own = Names(capture), all = names;
            std::sort(own.begin(), own.end());
            std::sort(all.begin(), all.end());
            if (own != all)
                check.Say(Utf8(capture.file.filename()), "other controls than " + Utf8(captures.front().file.filename()));
        }
        if (!check.problems.empty())
            return;

        std::set<std::string> constant;
        for (const std::string& name : names)
            if (!AddControl(name, captures))
                constant.insert(name);
        if (controls.empty())
        {
            check.Say("controls", "none of them ever changes");
            return;
        }

        std::vector<Row> given;
        for (const Named& capture : captures)
        {
            Row row;
            row.file = Utf8(capture.file.filename());
            row.input = Utf8(input.filename());
            row.controls = Json::object();
            for (const auto& [name, text] : capture.settings)
            {
                double value;
                if (!constant.count(name))
                    row.controls[name] = Switch(name) ? Json(text) : (Numeric(text, value), Whole(value));
            }
            row.delay = options.delay;
            (capture.validation ? validation : given).push_back(std::move(row));
        }
        HoldOut(given);
        // The same input for all: the last seconds are never trained on
        for (Row& row : train)
            row.start = TrainStart, row.stop = TrainStop;
        for (Row& row : validation)
            row.start = TrainStop;
        metadata["name"] = Utf8(fs::weakly_canonical(folder).filename());
    }

    static std::vector<std::string> Names(const Named& capture)
    {
        std::vector<std::string> names;
        for (const auto& [name, value] : capture.settings)
            names.push_back(name);
        return names;
    }

    bool Switch(const std::string& name) const
    {
        return std::any_of(controls.begin(), controls.end(), [&](const OrderedJson& c) { return c.at("name") == name && c.at("type") == "switch"; });
    }

    // Numbers = knob, anything else = switch. False: always the same value, so there is nothing to learn
    bool AddControl(const std::string& name, const std::vector<Named>& captures)
    {
        std::set<std::string> texts;
        std::set<double> numbers;
        bool numeric = true;
        for (const Named& capture : captures)
            for (const auto& [own, text] : capture.settings)
                if (double value; own == name)
                {
                    texts.insert(text);
                    if (Numeric(text, value))
                        numbers.insert(value);
                    else
                        numeric = false;
                }
        if (numeric ? numbers.size() < 2 : texts.size() < 2)
        {
            result.notes.push_back(name + ": always " + *texts.begin() + ", left out");
            return false;
        }
        if (!numeric)
        {
            AddSwitch(name, Json(std::vector<std::string>(texts.begin(), texts.end())), 0);
            return true;
        }
        // The usual dials, or else what the captures cover
        double low = *numbers.begin(), high = *numbers.rbegin();
        if (low >= 0 && high <= 10)
            low = 0, high = high <= 1 ? 1 : 10;
        AddKnob(name, low, high, (low + high) / 2, (high - low) / 100);
        return true;
    }

    // Without validations in the names, one capture in eight, not at the ends of a knob: a few settings the network never sees
    void HoldOut(std::vector<Row>& given)
    {
        if (!validation.empty())
        {
            train = std::move(given);
            return;
        }
        std::vector<size_t> inner;
        for (size_t i = 0; i < given.size(); i++)
        {
            bool edge = false;
            for (const OrderedJson& control : controls)
                if (control.at("type") == "knob")
                {
                    const double value = given[i].controls.at(control.at("name").get<std::string>());
                    edge |= value <= control.at("min").get<double>() || value >= control.at("max").get<double>();
                }
            if (!edge)
                inner.push_back(i);
        }
        const size_t count = std::min(given.size() / 8, inner.size());
        if (count == 0)
        {
            validation = given;
            train = std::move(given);
            result.notes.push_back("validation: the last 9 seconds of every capture (too few captures to set some aside)");
            return;
        }
        std::set<size_t> chosen;
        for (size_t i = 0; i < count; i++)
            chosen.insert(inner[(2 * i + 1) * inner.size() / (2 * count)]);
        std::string list;
        for (size_t i = 0; i < given.size(); i++)
        {
            if (chosen.count(i))
                list += (list.empty() ? "" : ", ") + given[i].file;
            (chosen.count(i) ? validation : train).push_back(std::move(given[i]));
        }
        result.notes.push_back("validation: set aside " + list);
    }

    // ---- controls

    void AddKnob(const std::string& name, double low, double high, const Json& start, double step)
    {
        controls.push_back({ { "name", name }, { "type", "knob" }, { "min", Whole(low) }, { "max", Whole(high) },
            { "default", start.is_number() ? Whole(start) : start }, { "step", step },
            { "index", shown++ } });
    }

    void AddSwitch(const std::string& name, const Json& positions, const Json& start)
    {
        controls.push_back({ { "name", name }, { "type", "switch" }, { "positions", positions }, { "default", start }, { "index", shown++ } });
    }

    // null and absent are the same thing in ParaNAM's files
    static Json Get(const Json& object, const char* key, const Json& fallback = Json())
    {
        return object.contains(key) && !object.at(key).is_null() ? object.at(key) : fallback;
    }

    void KnobFrom(const Json& knob)
    {
        const double low = knob.at("min"), high = knob.at("max");
        AddKnob(knob.at("name"), low, high, Get(knob, "default", (low + high) / 2), Get(knob, "step", (high - low) / 100));
    }

    void MetadataFrom(const Json& source, const Json& own)
    {
        if (own.is_object())
            metadata.update(own);
        if (const Json name = Get(source, "name"); name.is_string() && !name.get<std::string>().empty())
            metadata["name"] = name;
        for (const char* level : { "input_level_dbu", "output_level_dbu" })
            if (const Json value = Get(source, level); value.is_number())
                metadata[level] = value;
    }

    // ---- ParaNAM Trainer

    void ReadProject()
    {
        result.source = "ParaNAM Trainer project";
        const Json project = Parse(manifest);
        Fail(project.is_object() && project.contains("knobs"), "capture_project.json: not a ParaNAM Trainer project");
        Fail(project.value("version", Json()) == 1, "capture_project.json: version " + project.value("version", Json()).dump() + ", Bolt reads version 1");
        const Json type = Get(project, "capture_type", "parametric");
        Fail(type == "parametric" || type == "static", "capture_project.json: capture_type " + type.dump() + " unknown");
        const Json data = Parse(folder / "data.json");
        Fail(data.is_object() && data.contains("train") && data.contains("validation"),
            "data.json: missing or not readable (ParaNAM Trainer writes it next to the project when a capture is recorded)");
        try
        {
            if (type == "static")
            {
                ReadStatic(project, data);
                return;
            }
            for (const Json& knob : project.at("knobs"))
            {
                if (Get(knob, "clean_volume", false) == true)
                {
                    // Not an input of the network: its measured curve goes into the model as it is, and the captures do not have it
                    const std::string name = knob.at("name");
                    linearVolume = Get(project, "output_gain");
                    Fail(linearVolume.is_object() && Get(linearVolume, "name") == name, "\"" + name
                        + "\" is a Linear Volume without its curve: finish its captures in ParaNAM Trainer");
                    linearVolume["index"] = shown++;
                }
                else if (Get(knob, "type", "knob") == "switch")
                    AddSwitch(knob.at("name"), knob.at("enum_names"), Get(knob, "default", 0));
                else
                    KnobFrom(knob);
            }
            const Json common = Get(data, "common", Json::object());
            for (const bool training : { true, false })
                for (const Json& item : data.at(training ? "train" : "validation"))
                {
                    Json entry = common;
                    entry.update(item);
                    Row row;
                    row.file = entry.at("y_path");
                    row.input = entry.at("x_path");
                    row.controls = entry.at("params");
                    row.delay = Get(entry, "delay", 0);
                    row.scale = Get(entry, "y_scale", 1.0);
                    const Json stop = Get(entry, "stop_seconds");
                    if (training)    // like its trainer, which keeps an earlier end but not a later one
                        row.start = TrainStart, row.stop = stop.is_number() && stop < TrainStop ? stop : Json(TrainStop);
                    else
                        row.start = Get(entry, "start_seconds"), row.stop = stop;
                    (training ? train : validation).push_back(std::move(row));
                }
            MetadataFrom(project, Get(project, "user_metadata"));
        }
        catch (const Json::exception& e)
        {
            Fail(false, std::string("ParaNAM Trainer project not understood: ") + e.what());
        }
    }

    // A static project: one capture, with its delay and its ranges. ParaNAM Trainer keeps the validation out of the training
    void ReadStatic(const Json& project, const Json& data)
    {
        isStatic = true;
        std::map<std::string, std::string> names;    // of the captures, by file
        for (const Json& entry : Get(project, "entries", Json::array()))
            if (const Json file = Get(entry, "y_path"), name = Get(entry, "capture_name"); file.is_string() && name.is_string())
                names[file] = name;
        const Json common = Get(data, "common", Json::object());
        for (const bool training : { true, false })
            for (const Json& item : data.at(training ? "train" : "validation"))
            {
                Json entry = common;
                entry.update(item);
                Row row;
                row.file = entry.at("y_path");
                row.input = entry.at("x_path");
                row.controls = Json::object();
                row.delay = Get(entry, "delay", 0);
                row.scale = Get(entry, "y_scale", 1.0);
                row.start = Get(entry, "start_seconds"), row.stop = Get(entry, "stop_seconds");
                if (training)    // the whole input: then as for parametric projects
                {
                    row.start = row.start.is_number() && row.start > 0 ? row.start : Json(TrainStart);
                    row.stop = row.stop.is_number() && row.stop < TrainStop ? row.stop : Json(TrainStop);
                }
                (training ? train : validation).push_back(std::move(row));
            }
        Fail(!train.empty(), "the project has no captures yet: record or import one in ParaNAM Trainer");
        if (train.size() > 1)    // each is a model of its own
        {
            std::string list;
            for (const Row& row : train)
                list += "\n      " + (names.count(row.file) ? names[row.file] : row.file) + ": bolt train \"" + row.input + "\" \"" + row.file + "\""
                    + (row.delay ? " --delay " + std::to_string(row.delay) : "");
            Fail(false, "the project has " + std::to_string(train.size()) + " captures, and a static model is made of one. To train them one at a time, from its folder:" + list);
        }
        MetadataFrom(project, Get(project, "user_metadata"));
        if (const auto name = names.find(train.front().file); name != names.end() && !name->second.empty())
            metadata["name"] = name->second;
    }

    void ReadDataset()
    {
        result.source = "ParaNAM capture dataset";
        const std::string file = Utf8(manifest.filename());
        const Json data = Parse(manifest);
        Fail(data.is_object() && data.value("format", Json()) == "paranam.capture-dataset", file + ": not a ParaNAM capture dataset");
        Fail(data.value("version", Json()) == 1, file + ": version " + data.value("version", Json()).dump() + ", Bolt reads version 1");
        if (!check.Keys(data, file, { "format", "version", "name", "controls", "captures" },
                { "sample_rate", "input_signal", "train_input", "validation_input", "metadata", "input_level_dbu", "output_level_dbu" }))
            return;
        try
        {
            for (const Json& control : data.at("controls"))
                if (control.at("type") == "switch")
                    AddSwitch(control.at("name"), control.at("positions"), Get(control, "default", 0));
                else
                    KnobFrom(control);

            const std::string input = TrainInput(data);
            const std::string other = Find("the dataset's validation input", Get(data, "validation_input"), { "validation.wav", "input_validation.wav" });
            size_t index = 0;
            for (const Json& item : data.at("captures"))
            {
                const std::string where = "captures[" + std::to_string(index++) + "]";
                if (!check.Keys(item, where, { "split", "params", "path" }, { "delay", "metadata" }))
                    continue;
                const bool training = item.at("split") == "train";
                if (!training && item.at("split") != "validation")
                    check.Say(where + ".split", "must be \"train\" or \"validation\"");
                Row row;
                row.file = item.at("path");
                row.input = training ? input : other;
                row.controls = item.at("params");
                row.delay = Get(item, "delay", 0);
                if (training)
                    row.start = TrainStart, row.stop = TrainStop;
                (training ? train : validation).push_back(std::move(row));
            }
            MetadataFrom(data, Get(data, "metadata"));
        }
        catch (const Json::exception& e)
        {
            Fail(false, file + " not understood: " + e.what());
        }
    }

    std::string TrainInput(const Json& data)
    {
        const Json signal = Get(data, "input_signal");
        if (!signal.is_string())
            return Find("the dataset's training input", Get(data, "train_input"), {});
        static const std::map<std::string, std::vector<const char*>> signals = {
            { "standard", { "standard.wav", "input_standard.wav" } }, { "trunc", { "input-trunc-with-validation.wav", "input_trunc.wav" } },
            { "tts", { "tts-input-v11.wav", "input_tts_v11.wav" } }, { "faverooo", { "faverooo-input-with-validation.wav", "input_faverooo.wav" } } };
        const auto found = signals.find(signal);
        Fail(found != signals.end(), "input_signal " + signal.dump() + " unknown");
        return Find("the training input " + signal.dump(), Json(), found->second);
    }

    // ParaNAM's own signals are not part of Bolt: they must be next to the dataset
    std::string Find(const std::string& what, const Json& given, const std::vector<const char*>& names)
    {
        if (given.is_string())
            return given;
        for (const char* name : names)
            if (fs::exists(folder / name))
                return name;
        check.Say(what, names.empty() ? "missing" : std::string("copy ParaNAM Trainer's ") + names.front() + " next to the dataset");
        return "";
    }

    // ---- from here on, the same for all sources

    // Silent captures: in training they are mutes, in validation there is no ESR to measure
    void Listen(const LoadProgress& progress)
    {
        size_t done = 0;
        const size_t total = train.size() + validation.size();
        const auto silent = [&](const Row& row)
            {
                bool quiet = false;
                try
                {
                    const fs::path path = folder / fs::u8path(row.file);
                    const WavInfo info = ProbeWav(path);
                    if (info.Readable())
                    {
                        const Vector samples = ReadWav(path, (int)info.rate);
                        quiet = std::none_of(samples.begin(), samples.end(), [](float v) { return !(std::fabs(v) < Silence); });
                    }
                }
                catch (const std::exception&)
                {
                    // the check of the finished job says it better
                }
                if (progress)
                    progress(++done, total);
                return quiet;
            };
        std::string list;
        size_t mutes = 0;
        for (Row& row : train)
            if ((row.mute = silent(row)))
                mutes++, list += (list.empty() ? "" : ", ") + row.file;
        if (mutes)
            result.notes.push_back(Count(mutes, "silent capture") + ", trained as mute (is that right?): " + list);
        const size_t before = validation.size();
        std::erase_if(validation, silent);
        if (validation.size() != before)
            result.notes.push_back(Count(before - validation.size(), "silent validation") + " left out: there is no ESR on silence");
    }

    // NAM's own inputs begin with the same signal as their last seconds, which are the validation: training on it would be
    // training on the validation. Is this input like that, and long enough to leave the start out?
    bool RepeatsValidation(const std::string& input) const
    {
        try
        {
            const fs::path path = folder / fs::u8path(input);
            const WavInfo info = ProbeWav(path);
            const size_t part = (size_t)(-TrainStop * info.rate);
            if (!info.Readable() || info.frames < (size_t)((TrainStart - TrainStop) * info.rate) + std::llabs(options.delay) + ReceptiveField + batch * window)
                return false;
            const Vector samples = ReadWav(path, (int)info.rate);
            return std::equal(samples.begin(), samples.begin() + part, samples.end() - part, [](float a, float b) { return std::fabs(a - b) < Silence; });
        }
        catch (const std::exception&)
        {
            return false;    // the check of the finished job says it better
        }
    }

    static Json Whole(double value) { return value == std::floor(value) && std::fabs(value) < 1e15 ? Json((long long)value) : Json(value); }

    static OrderedJson Range(const Row& row)
    {
        const auto end = [](const Json& v) { return v.is_number() ? Whole(v) : Json(); };
        return OrderedJson::array({ end(row.start), end(row.stop) });
    }

    OrderedJson Rows(const std::vector<Row>& rows, const std::string& input, const OrderedJson& range) const
    {
        OrderedJson list = OrderedJson::array();
        for (const Row& row : rows)
        {
            OrderedJson item = { { "file", row.file } };
            if (!isStatic)
                item["controls"] = OrderedJson::object();
            for (const OrderedJson& control : controls)    // in their order
                if (const std::string name = control.at("name"); row.controls.contains(name))
                    item["controls"][name] = row.controls.at(name);
            for (const auto& [name, value] : row.controls.items())    // unknown ones too: the check will say so
                item["controls"][name] = value;
            if (row.input != input)
                item["input"] = row.input;
            if (const OrderedJson own = Range(row); own != range)
                item["range"] = own;
            if (row.delay)
                item["delay"] = row.delay;
            if (row.scale != 1)
                item["output_scale"] = row.scale;
            if (row.mute)
                item["mute"] = true;
            list.push_back(std::move(item));
        }
        return list;
    }

    // Steps of an epoch: each capture gives its whole batches (a capture with less than one is a problem for the check)
    size_t Steps(int rate) const
    {
        size_t steps = 0;
        for (const Row& row : train)
        {
            const fs::path file = folder / fs::u8path(row.input);
            if (!fs::exists(file))
                continue;
            const auto [start, stop] = Bounds({ { "start_seconds", row.start }, { "stop_seconds", row.stop } }, (long long)ProbeWav(file).frames, rate);
            const long long length = stop - start - std::llabs(row.delay) - (long long)ReceptiveField + 1;
            steps += (size_t)std::max(0ll, length) / window / batch;
        }
        return std::max<size_t>(1, steps);
    }

    // A whole number given with --set, needed before the job is written. A wrong one is left to the check
    size_t Given(const std::string& name, size_t otherwise) const
    {
        for (const auto& [key, value] : options.set)
            if (key == name && value.is_number_unsigned() && value.get<size_t>() > 0)
                otherwise = value.get<size_t>();
        return otherwise;
    }

    // --set, over the recipe just written: the check of the job finds unknown names and wrong values
    void Apply(OrderedJson& training)
    {
        for (const auto& [name, value] : options.set)
            if (name == "loss.waveform" && value == "mse")    // these belong to dual_file_esr
                for (const char* key : { "pre_emphasis", "raw_weight", "floor_db", "scale" })
                    training["loss"].erase(key);
        for (const auto& [name, value] : options.set)
        {
            OrderedJson* place = &training;
            for (size_t at = 0; at <= name.size();)
            {
                const size_t end = std::min(name.find('.', at), name.size());
                Fail(place->is_object() || place->is_null(), "--set " + name + ": there is nothing inside \"" + name.substr(0, at ? at - 1 : 0) + "\"");
                place = &(*place)[name.substr(at, end - at)];
                at = end + 1;
            }
            *place = OrderedJson(value);
            result.notes.push_back("recipe: " + name + " = " + value.dump());
        }
    }

    void Write()
    {
        batch = Given("batch", batch);
        window = Given("window", window);
        if (train.empty() || validation.empty())
            throw JobError({ train.empty() ? "no training captures" : "no validation that is not silent: without an ESR no model can be chosen" });
        if (!options.name.empty())
            metadata["name"] = options.name;

        if (options.skipStart)
        {
            for (Row& row : train)
                row.start = *options.skipStart > 0 ? Whole(*options.skipStart) : Json();
            result.notes.push_back("training from second " + Whole(*options.skipStart).dump() + " of the input");
        }
        else if (isStatic && manifest.empty() && RepeatsValidation(train.front().input))    // a project has its own ranges
        {
            train.front().start = TrainStart;
            result.notes.push_back("training from second " + Whole(TrainStart).dump() + ": the input begins with the same signal as the validation");
        }

        int rate = 48000;
        if (const fs::path input = folder / fs::u8path(train.front().input); fs::exists(input))
            rate = (int)ProbeWav(input).rate;
        const size_t steps = Steps(rate);

        // The recipe: ParaNAM Trainer's Default, as used for the models we have already tried. The learning rate falls every
        // sqrt(62 * steps) steps: 62 is an epoch of a static A2 with the standard input
        const double every = 62 * std::sqrt((double)steps / 62);
        const auto rates = [&](double start) { return OrderedJson{ { "start", start }, { "factor", 0.994 }, { "every", Whole(every) } }; };
        const std::string input = train.front().input;
        const OrderedJson trainRange = Range(train.front()), validationRange = Range(validation.front());
        const std::vector<std::string> widths = options.fullOnly ? std::vector<std::string>{ "full" } : std::vector<std::string>{ "lite", "full" };

        OrderedJson job;
        job["format"] = "bolt-job";
        job["version"] = JobVersion;
        job["model"] = { { "type", "hyper-a2" }, { "widths", widths }, { "head_scale", 0.01 },
            { "hypernetwork", { { "hidden", std::vector<int>{ 16 } }, { "rank", 4 }, { "activation", "LeakyReLU" }, { "dilated_convolutions", false } } } };
        job["controls"] = controls;
        if (linearVolume.is_object())
            job["linear_volume"] = linearVolume;
        job["metadata"] = metadata;
        job["data"] = { { "sample_rate", rate }, { "folder", "." }, { "input", input }, { "train_range", trainRange },
            { "validation_range", validationRange }, { "train", Rows(train, input, trainRange) },
            { "validation", Rows(validation, input, validationRange) } };
        job["training"] = { { "epochs", options.epochs }, { "seed", 938 }, { "batch", batch }, { "window", window },
            { "half_precision", options.half }, { "network_rate", rates(0.004) }, { "hypernetwork_rate", rates(0.001) },
            { "weight_decay", 4e-5 }, { "clip", 1.0 },
            { "loss", { { "waveform", "dual_file_esr" }, { "pre_emphasis", 0.0 }, { "raw_weight", 1.0 }, { "floor_db", 80 }, { "scale", 1.0 },
                { "spectral_weight", 0.0005 } } } };
        if (isStatic)
        {
            // ParaNAM Trainer's recipe for static models: its learning rate falls once per epoch
            job["model"] = { { "type", "a2" }, { "widths", widths }, { "head_scale", 0.01 } };
            job.erase("controls");
            job["training"] = { { "epochs", options.epochs }, { "seed", 938 }, { "batch", batch }, { "window", window },
                { "half_precision", options.half }, { "network_rate", { { "start", 0.004 }, { "factor", 0.994 }, { "every", steps } } },
                { "weight_decay", 3.17e-7 }, { "loss", { { "waveform", "mse" }, { "spectral_weight", 0.0005 } } } };
        }

        Apply(job["training"]);

        const fs::path draft = folder / "job.json.new";
        try
        {
            std::ofstream file(draft, std::ios::binary);
            file << job.dump(1) << "\n";
            file.close();
            Fail(!file.fail(), "cannot write in " + Utf8(folder));
            BoltJobReader::Load(draft, {}, Samples::Check);
            fs::rename(draft, result.file);
        }
        catch (...)
        {
            std::error_code ignored;
            fs::remove(draft, ignored);
            throw;
        }

        std::vector<std::string> notes;
        for (const OrderedJson& control : controls)
        {
            std::string line = control.at("name").get<std::string>() + ": ";
            if (control.at("type") == "knob")
                line += "knob from " + Checker::Short(control.at("min")) + " to " + Checker::Short(control.at("max"));
            else
            {
                line += "switch,";
                for (const OrderedJson& position : control.at("positions"))
                    line += " " + position.get<std::string>();
            }
            notes.push_back(line);
        }
        if (linearVolume.is_object())
            notes.push_back(linearVolume.at("name").get<std::string>() + ": linear volume, copied from the project (not trained)");
        if (isStatic)
            notes.push_back(std::string("a single capture: static model (.nam), no knobs. ") + (manifest.empty() ? "Its last 9 seconds are the validation"
                : "Delay (" + std::to_string(train.front().delay) + " samples) and validation are those of the project"));
        notes.push_back(Count(train.size(), "training capture") + ", " + Count(validation.size(), "validation") + ", "
            + Count(steps, "step") + " per epoch, " + Count(options.epochs, "epoch"));
        result.notes.insert(result.notes.begin(), notes.begin(), notes.end());
    }

    size_t batch = 16, window = 8192;

    const NewOptions& options;
    fs::path folder, manifest;
    Checker check;
    OrderedJson controls = OrderedJson::array();
    size_t shown = 0;    // display position of the next control
    Json linearVolume;    // the curve measured by ParaNAM Trainer, if the project has one
    Json metadata = Json::object();
    std::vector<Row> train, validation;
    bool isStatic = false;    // a single capture
    NewResult result;
};
}
