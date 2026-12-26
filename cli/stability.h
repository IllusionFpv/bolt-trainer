// SPDX-License-Identifier: GPL-3.0-only
// bolt stability: does a finished .pnam blow up on signals it was not trained on? The highest output over many positions of the
// controls and several inputs, on the CPU. The targets of a training stay below 1: far above that, no real device can be.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <numbers>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "eval.h"

namespace pnam
{
inline constexpr double StabilityLimit = 2.0;    // highest output of a stable model
inline constexpr size_t StabilityCorners = 64, StabilityRandom = 40;

struct StabilityOptions
{
    fs::path model, loudness, input, json;
    size_t threads = std::max(1u, std::thread::hardware_concurrency());
};

struct Stimulus
{
    std::string name;
    Vector signal;
};

// The same numbers with every compiler (the distributions of <random> are not)
class StabilityRng
{
public:
    explicit StabilityRng(uint32_t seed) : engine(seed) {}
    double Uniform() { return ((double)engine() + 0.5) / 4294967296.0; }
    size_t Below(size_t count) { return std::min(count - 1, (size_t)(Uniform() * (double)count)); }
    double Normal()
    {
        const double radius = std::sqrt(-2 * std::log(Uniform()));
        return radius * std::cos(2 * std::numbers::pi * Uniform());
    }

private:
    std::mt19937 engine;
};

// White noise with the given RMS level
inline Vector Noise(StabilityRng& rng, size_t count, double dbfs)
{
    std::vector<double> x(count);
    double power = 0;
    for (double& v : x)
    {
        v = rng.Normal();
        power += v * v;
    }
    const double gain = std::pow(10, dbfs / 20) / std::sqrt(power / (double)count);
    Vector out(count);
    for (size_t i = 0; i < count; i++)
        out[i] = (float)(x[i] * gain);
    return out;
}

// Sine from 20 Hz to 20 kHz
inline Vector Sweep(double seconds, double dbfs, int rate)
{
    const double k = std::log(20000.0 / 20.0), gain = std::pow(10, dbfs / 20) * std::numbers::sqrt2;
    Vector out((size_t)(seconds * rate));
    for (size_t i = 0; i < out.size(); i++)
        out[i] = (float)(gain * std::sin(2 * std::numbers::pi * 20 * seconds / k * (std::exp((double)i / rate / seconds * k) - 1)));
    return out;
}

inline std::vector<Stimulus> Stimuli(const StabilityOptions& options, int rate)
{
    StabilityRng rng(7);
    std::vector<Stimulus> all;
    all.push_back({ "loudness test signal", ReadWav(options.loudness, rate) });
    if (!options.input.empty())
    {
        const Vector x = ReadWav(options.input, rate);    // two seconds of the training input, twice as loud
        const size_t length = std::min<size_t>(x.size(), rate * 2), start = std::min<size_t>(rate * 30, x.size() - length);
        Vector loud(x.begin() + start, x.begin() + start + length);
        for (float& v : loud)
            v = std::clamp(v * 2, -1.0f, 1.0f);
        all.push_back({ "training input +6 dB", std::move(loud) });
    }
    for (int db : { -30, -18, -9, -3 })
        all.push_back({ std::format("white noise {} dBFS", db), Noise(rng, rate, db) });
    for (int db : { -18, -3 })
        all.push_back({ std::format("sweep {} dBFS", db), Sweep(2, db, rate) });
    Vector burst(rate, 0.0f);
    const Vector noise = Noise(rng, rate / 4, -6);
    std::copy(noise.begin(), noise.end(), burst.begin() + rate / 4);
    all.push_back({ "burst after silence", std::move(burst) });
    return all;
}

// Default, corners (each knob at one end, each position of the switches) and random positions; a switch is the index of its position
inline std::vector<std::vector<double>> StabilitySettings(const Json& specs)
{
    StabilityRng rng(11);
    std::vector<std::vector<double>> choices;    // of each control, in a corner
    std::vector<double> defaults;
    double corners = 1;
    for (const Json& spec : specs)
    {
        const bool isSwitch = spec.value("type", "continuous") == "switch";
        std::vector<double> ends;
        double initial = 0;
        if (isSwitch)
        {
            const std::vector<std::string> names = Positions(spec);
            for (size_t i = 0; i < names.size(); i++)
                ends.push_back((double)i);
            if (spec.contains("default") && spec.at("default").is_string())
                initial = (double)(std::find(names.begin(), names.end(), spec.at("default").get<std::string>()) - names.begin());
            else if (spec.contains("default") && spec.at("default").is_number())
                initial = spec.at("default");
        }
        else
        {
            ends = { spec.at("min").get<double>(), spec.at("max").get<double>() };
            initial = spec.contains("default") && spec.at("default").is_number() ? spec.at("default").get<double>() : ends[0];
        }
        corners *= (double)ends.size();
        defaults.push_back(initial);
        choices.push_back(std::move(ends));
    }

    std::vector<std::vector<double>> settings = { defaults };
    std::set<std::vector<double>> seen;
    const size_t wanted = (size_t)std::min<double>(corners, (double)StabilityCorners);
    for (size_t n = 0; seen.size() < wanted; n++)
    {
        std::vector<double> corner;
        size_t rest = n;    // all of them in order when they are few, else drawn
        for (const std::vector<double>& ends : choices)
        {
            corner.push_back(ends[corners > (double)StabilityCorners ? rng.Below(ends.size()) : rest % ends.size()]);
            rest /= ends.size();
        }
        if (seen.insert(corner).second)
            settings.push_back(std::move(corner));
    }
    for (size_t n = 0; n < StabilityRandom; n++)
    {
        std::vector<double> random;
        for (size_t i = 0; i < choices.size(); i++)
            random.push_back(specs.at(i).value("type", "continuous") == "switch" ? (double)rng.Below(choices[i].size())
                : choices[i][0] + (choices[i][1] - choices[i][0]) * rng.Uniform());
        settings.push_back(std::move(random));
    }
    return settings;
}

inline int CheckStability(const StabilityOptions& options)
{
    const Json payload = ReadPnam(options.model);
    // What is played is the Full; a model with a single network has no choice
    std::string size = "full";
    if (payload.value("architecture", "") == "ParametricSlimmableContainer")
    {
        size = payload.at("config").at("submodels").back().value("name", "full");
        for (const Json& sub : payload.at("config").at("submodels"))
            if (sub.value("name", "") == "full")
                size = "full";
    }
    const EvalNetwork network = LoadNetwork(payload, size);
    const Json specs = ModelControls(payload);
    const std::vector<Stimulus> stimuli = Stimuli(options, ModelRate(payload));
    const std::vector<std::vector<double>> settings = StabilitySettings(specs);

    std::vector<std::vector<float>> peaks(settings.size(), std::vector<float>(stimuli.size()));    // NAN: output not finite
    std::mutex printing;
    size_t done = 0;
    InParallel(settings.size(), options.threads, [&](size_t at)
        {
            Json values = Json::object();
            for (size_t i = 0; i < specs.size(); i++)
                values[specs.at(i).at("name").get<std::string>()] = settings[at][i];
            Branch branch = network.branch;    // Forward() writes in it
            const Vector weights = branch.Forward(Controls(values, specs));
            for (size_t s = 0; s < stimuli.size(); s++)
            {
                float peak = 0;
                for (float v : EvalOutput(weights, network, stimuli[s].signal))
                    peak = std::isfinite(v) && !std::isnan(peak) ? std::max(peak, std::abs(v)) : NAN;
                peaks[at][s] = peak;
            }
            const std::lock_guard lock(printing);
            std::printf("position %zu/%zu\n", ++done, settings.size());
            std::fflush(stdout);
        });

    auto rank = [](float peak) { return std::isnan(peak) ? INFINITY : peak; };
    auto shown = [](float peak) { return std::isnan(peak) ? OrderedJson(nullptr) : OrderedJson(peak); };
    size_t unstable = 0, worstSetting = 0, worstStimulus = 0;
    OrderedJson inputs = OrderedJson::array(), positions = OrderedJson::array();
    for (size_t s = 0; s < stimuli.size(); s++)
    {
        size_t top = 0, over = 0;
        for (size_t at = 0; at < settings.size(); at++)
        {
            over += rank(peaks[at][s]) > StabilityLimit;
            if (rank(peaks[at][s]) > rank(peaks[top][s]))
                top = at;
        }
        inputs.push_back({ { "input", stimuli[s].name }, { "unstable", over }, { "peak", shown(peaks[top][s]) } });
        if (rank(peaks[top][s]) > rank(peaks[worstSetting][worstStimulus]))
            worstSetting = top, worstStimulus = s;
    }
    auto controls = [&](size_t at)
        {
            OrderedJson result = OrderedJson::object();
            for (size_t i = 0; i < specs.size(); i++)
                result[specs.at(i).at("name").get<std::string>()] = settings[at][i];
            return result;
        };
    for (size_t at = 0; at < settings.size(); at++)
    {
        OrderedJson row = OrderedJson::array();
        for (float peak : peaks[at])
            row.push_back(shown(peak));
        unstable += std::any_of(peaks[at].begin(), peaks[at].end(), [&](float p) { return rank(p) > StabilityLimit; });
        positions.push_back({ { "controls", controls(at) }, { "peaks", std::move(row) } });
    }

    const float worst = peaks[worstSetting][worstStimulus];
    const OrderedJson where = controls(worstSetting);
    if (!options.json.empty())
        WriteAtomic(options.json, OrderedJson({ { "stable", unstable == 0 }, { "limit", StabilityLimit }, { "tested", settings.size() },
            { "unstable", unstable }, { "peak", shown(worst) }, { "input", stimuli[worstStimulus].name }, { "controls", where },
            { "inputs", inputs }, { "positions", positions } }).dump(1));

    std::printf("%s", unstable ? std::format("UNSTABLE in {} positions out of {}", unstable, settings.size()).c_str() : "stable");
    std::printf(": %s (limit %g) with %s,", std::isnan(worst) ? "output not finite" : std::format("peak {:.3g}", worst).c_str(), StabilityLimit,
        stimuli[worstStimulus].name.c_str());
    for (const auto& [name, value] : where.items())
        std::printf(" %s %.3g", name.c_str(), value.get<double>());
    std::printf("\n");
    return 0;
}
}
