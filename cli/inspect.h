// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// bolt hypernetwork: how much of its hypernetwork a finished .pnam uses (too wide, too narrow, too many layers?).
// bolt loudness: loudness and gain of a finished .pnam, measured again. Both on the CPU.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "eval.h"
#include "export.h"

namespace pnam
{
struct HypernetworkOptions
{
    fs::path model, data, json;
    size_t points = 256;
};

using Table = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;    // a row for each position

// What the hypernetwork does at a position: output of each hidden layer, and change of every weight it drives
class Probe
{
public:
    explicit Probe(const Branch& source) : branch(source)
    {
        std::fill(branch.params[0].begin(), branch.params[0].end(), 0.0f);    // without the base only the change is left
        for (const Target& t : branch.targets)
            size += t.count;
    }

    size_t Size() const { return size; }

    template <typename Row>
    void Change(const Vector& controls, Row&& row)
    {
        const Vector& weights = branch.Forward(controls);
        Eigen::Index at = 0;
        for (const Target& t : branch.targets)
            for (size_t i = 0; i < t.count; i++)
                row[at++] = weights[t.offset + i];
    }

    // After Change(): 0 = first hidden layer
    const Vector& Layer(size_t layer) const { return branch.Inputs()[layer + 1]; }

private:
    Branch branch;
    size_t size = 0;
};

struct Directions
{
    size_t c99 = 0, c999 = 0;     // how many explain 99% and 99.9% of the variation
    std::vector<double> shares;    // of the first ones
    double variance = 0;
};

inline Directions CountDirections(Table table)
{
    table.rowwise() -= table.colwise().mean().eval();
    // Squared singular values, from the smaller of the two products
    const Eigen::MatrixXd gram = table.rows() < table.cols() ? Eigen::MatrixXd(table * table.transpose()) : Eigen::MatrixXd(table.transpose() * table);
    Eigen::VectorXd energy = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(gram, Eigen::EigenvaluesOnly).eigenvalues().reverse().cwiseMax(0.0);
    Directions result;
    result.variance = energy.sum();
    if (result.variance <= 0)
        return result;
    double sum = 0;
    size_t below99 = 0, below999 = 0;
    for (double e : energy)
    {
        sum += e / result.variance;
        below99 += sum < 0.99;
        below999 += sum < 0.999;
        if (result.shares.size() < 8)
            result.shares.push_back(e / result.variance);
    }
    result.c99 = below99 + 1;
    result.c999 = below999 + 1;
    return result;
}

// Part of y explained by a polynomial of x, cross terms included
inline double Explained(const Table& x, const Table& y, int degree)
{
    std::vector<Eigen::VectorXd> columns = { Eigen::VectorXd::Ones(x.rows()) };
    std::vector<std::pair<Eigen::VectorXd, Eigen::Index>> last = { { columns[0], 0 } };    // the terms of a degree, and their last factor
    for (int d = 0; d < degree; d++)
    {
        std::vector<std::pair<Eigen::VectorXd, Eigen::Index>> next;
        for (const auto& [term, from] : last)
            for (Eigen::Index k = from; k < x.cols(); k++)
                next.push_back({ term.cwiseProduct(x.col(k)), k });
        for (const auto& [term, k] : next)
            columns.push_back(term);
        last = std::move(next);
    }
    Eigen::MatrixXd a(x.rows(), (Eigen::Index)columns.size());
    for (size_t i = 0; i < columns.size(); i++)
        a.col((Eigen::Index)i) = columns[i];
    const Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(a);
    const Eigen::MatrixXd q = qr.householderQ() * Eigen::MatrixXd::Identity(a.rows(), qr.rank());
    const Eigen::MatrixXd rest = y - q * (q.transpose() * y);
    const double total = (y.rowwise() - y.colwise().mean()).squaredNorm();
    return total <= 0 ? 1.0 : 1 - rest.squaredNorm() / total;
}

inline int InspectHypernetwork(const HypernetworkOptions& options)
{
    const Json payload = ReadPnam(options.model);
    const std::string size = PlayedSize(payload);
    Require(!IsStaticModel(payload), "a static model has no hypernetwork");
    const EvalNetwork network = LoadNetwork(payload, size);
    Require(!network.conditioner, "this model has no hypernetwork: a module is in its place");
    const Json specs = ModelControls(payload);
    Json hypernet = payload.at("config");
    if (hypernet.contains("submodels"))
        for (const Json& sub : payload.at("config").at("submodels"))
            if (sub.value("name", "") == size)
                hypernet = sub.at("config");
    hypernet = Json(hypernet.at("hypernet"));

    const size_t count = specs.size();
    std::vector<size_t> knobs;
    std::vector<double> low(count), high(count), initial(count);
    std::vector<size_t> positions(count, 0);    // of a switch
    for (size_t i = 0; i < count; i++)
    {
        const Json& spec = specs.at(i);
        initial[i] = InitialValue(spec);
        if (spec.value("type", "continuous") == "switch")
            positions[i] = Positions(spec).size();
        else
        {
            knobs.push_back(i);
            low[i] = spec.at("min");
            high[i] = spec.at("max");
        }
    }
    auto encode = [&](const std::vector<double>& values)
        {
            Json named = Json::object();
            for (size_t i = 0; i < count; i++)
                named[specs.at(i).at("name").get<std::string>()] = values[i];
            return Controls(named, specs);
        };

    // Grid: one control = regular steps; more = a sequence that fills the box evenly (additive recurrence, "R" sequence)
    double root = 2;
    for (int i = 0; i < 60; i++)
        root = std::pow(1 + root, 1.0 / (double)(count + 1));
    const size_t points = count == 1 ? std::max<size_t>(options.points, 2) : std::max<size_t>(options.points, 256);
    Probe probe(network.branch);
    const size_t hidden = network.branch.widths.size() - 2;
    Table changes(points, probe.Size()), x(points, knobs.size());
    std::vector<Table> outputs;
    for (size_t i = 0; i < hidden; i++)
        outputs.emplace_back(points, network.branch.widths[i + 1]);
    for (size_t n = 0; n < points; n++)
    {
        std::vector<double> values(count);
        for (size_t i = 0; i < count; i++)
        {
            double at = 0.5 + (double)(n + 1) * std::pow(root, -(double)(i + 1));
            at = count == 1 ? (double)n / (double)(points - 1) : at - std::floor(at);
            values[i] = positions[i] ? std::min((double)positions[i] - 1, std::floor(at * (double)positions[i])) : low[i] + at * (high[i] - low[i]);
        }
        probe.Change(encode(values), changes.row(n));
        for (size_t i = 0; i < knobs.size(); i++)
            x(n, i) = 2 * (values[knobs[i]] - low[knobs[i]]) / (high[knobs[i]] - low[knobs[i]]) - 1;
        for (size_t i = 0; i < hidden; i++)
            for (size_t j = 0; j < probe.Layer(i).size(); j++)
                outputs[i](n, j) = probe.Layer(i)[j];
    }

    auto rounded = [](double v, double digits) { return std::round(v * digits) / digits; };
    auto directions = [&](const Directions& d)
        {
            OrderedJson result = { { "c99", d.c99 }, { "c999", d.c999 }, { "shares", OrderedJson::array() } };
            for (double share : d.shares)
                result["shares"].push_back(rounded(share, 1e5));
            return result;
        };

    OrderedJson layers = OrderedJson::array();
    for (size_t i = 0; i < hidden; i++)
    {
        const Directions d = CountDirections(outputs[i]);
        const Eigen::RowVectorXd spread = (outputs[i].rowwise() - outputs[i].colwise().mean()).colwise().norm();
        size_t still = 0;    // neurons that move less than 1% of the most mobile one
        for (double s : spread)
            still += spread.maxCoeff() <= 0 || s < 0.01 * spread.maxCoeff();
        OrderedJson layer = { { "layer", i + 1 }, { "width", outputs[i].cols() } };
        layer.update(directions(d));
        layer["variance"] = d.variance;
        layer["still_neurons"] = still;
        layers.push_back(std::move(layer));
        std::printf("Layer %zu: %zu directions out of %zu for 99.9%% of the variation, %zu neurons almost still\n", i + 1, d.c999,
            (size_t)outputs[i].cols(), still);
    }

    const Directions all = CountDirections(changes);
    OrderedJson corrections = { { "weights", probe.Size() } };
    corrections.update(directions(all));
    std::printf("Changes of the weights: %zu directions for 99%%, %zu for 99.9%%\n", all.c99, all.c999);

    OrderedJson explained;
    for (int degree = 1; degree <= 3; degree++)
        explained[std::format("degree{}", degree)] = rounded(knobs.empty() ? 0.0 : Explained(x, changes, degree), 1e6);
    std::printf("Explained by a polynomial of the knobs: degree 1 %.4f, 2 %.4f, 3 %.4f\n", explained["degree1"].get<double>(),
        explained["degree2"].get<double>(), explained["degree3"].get<double>());

    double base = 0;
    for (const Target& t : network.branch.targets)
        for (size_t i = 0; i < t.count; i++)
            base += std::pow((double)network.branch.params[0][t.offset + i], 2);
    base = std::sqrt(base);
    const double variation = std::sqrt((changes.rowwise() - changes.colwise().mean()).squaredNorm() / (double)points);
    const double mean = changes.colwise().mean().norm();
    std::printf("Size against the base weights: variation %.4f, mean %.4f\n", base > 0 ? variation / base : 0, base > 0 ? mean / base : 0);

    // Along each knob, the others at their default: length of the path over that of the straight lines between training positions
    const std::vector<EvalRow> rows = EvalRows(options.data, {}, true);
    std::vector<OrderedJson> train;
    for (const EvalRow& row : rows)
        if (row.split == "train")
            train.push_back(row.controls);
    Require(!train.empty(), "no training captures in the data");
    OrderedJson smoothness = OrderedJson::object();
    for (size_t knob : knobs)
    {
        const std::string name = specs.at(knob).at("name");
        const double from = low[knob], range = high[knob] - low[knob];
        constexpr size_t Fine = 1001;
        std::set<size_t> stops;
        auto stop = [&](double value) { stops.insert((size_t)std::clamp(std::nearbyint((value - from) / range * (Fine - 1)), 0.0, (double)(Fine - 1))); };
        if (count == 1)
        {
            stop(from);
            stop(high[knob]);
            for (const OrderedJson& row : train)
                stop(row.at(name).get<double>());
        }
        else    // positions scattered in several dimensions: equal stretches, as many as the positions for each knob
        {
            const int k = std::max(2, (int)std::nearbyint(std::pow((double)train.size(), 1.0 / (double)knobs.size())));
            for (int j = 0; j <= k; j++)
                stop(from + j * range / k);
        }

        std::vector<double> values = initial;
        Eigen::RowVectorXd previous(probe.Size()), now(probe.Size()), start;
        double path = 0, paths = 0, chords = 0, worst = 0;
        size_t startAt = 0, stretches = 0;
        OrderedJson worstJson;
        for (size_t n = 0; n < Fine; n++)
        {
            values[knob] = from + range * (double)n / (Fine - 1);
            probe.Change(encode(values), now);
            if (n == 0)
                start = now;
            else
                path += (now - previous).norm();
            previous = now;
            if (n == 0 || !stops.count(n))
                continue;
            const double chord = (now - start).norm();
            stretches++;
            if (chord > 0)
            {
                paths += path;
                chords += chord;
                if (path / chord > worst)
                {
                    worst = path / chord;
                    worstJson = { { "from", rounded(from + range * (double)startAt / (Fine - 1), 1e3) }, { "to", rounded(values[knob], 1e3) },
                        { "ratio", rounded(worst, 1e3) } };
                }
            }
            start = now;
            startAt = n;
            path = 0;
        }
        smoothness[name] = { { "ratio", chords > 0 ? OrderedJson(rounded(paths / chords, 1e3)) : OrderedJson() }, { "stretches", stretches },
            { "worst", worstJson } };
        std::printf("%s: path over straight lines %.3f\n", name.c_str(), chords > 0 ? paths / chords : 0);
    }

    if (!options.json.empty())
    {
        OrderedJson names = OrderedJson::array();
        for (const Json& spec : specs)
            names.push_back(spec.at("name").get<std::string>());
        size_t parameters = 0;
        for (size_t i = 1; i < network.branch.params.size(); i++)
            parameters += network.branch.params[i].size();
        bool dilated = true;
        if (hypernet.contains("selector") && hypernet.at("selector").is_object())
            for (const Json& suffix : hypernet.at("selector").value("exclude_suffixes", Json::array()))
                dilated = dilated && suffix.get<std::string>().find("_conv.weight") == std::string::npos;
        WriteAtomic(options.json, OrderedJson({ { "controls", names }, { "points", points },
            { "hypernetwork", { { "hidden", hypernet.at("hidden_sizes") }, { "rank", hypernet.value("rank", Json()) }, { "mode", hypernet.value("mode", Json()) },
                { "dilated_convolutions", dilated }, { "parameters", parameters }, { "tensors", network.branch.targets.size() } } },
            { "layers", layers }, { "corrections", corrections }, { "explained", explained },
            { "size", { { "variation", base > 0 ? OrderedJson(rounded(variation / base, 1e5)) : OrderedJson() },
                { "mean", base > 0 ? OrderedJson(rounded(mean / base, 1e5)) : OrderedJson() } } },
            { "smoothness", smoothness } }).dump(1));
    }
    return 0;
}

struct LoudnessOptions
{
    std::vector<fs::path> models;
    fs::path stimulus, out;    // out: folder for the copies with the new numbers
};

inline int MeasureLoudness(const LoudnessOptions& options)
{
    for (const fs::path& path : options.models)
    {
        const Json payload = ReadPnam(path);
        const Json specs = ModelControls(payload);
        const Vector stimulus = ReadWav(options.stimulus, ModelRate(payload));
        const std::string played = PlayedSize(payload);
        std::vector<std::string> sizes = Sizes(payload);
        if (sizes.empty())
            sizes = { played };

        std::map<std::string, Level> levels;
        for (const std::string& size : sizes)
        {
            const EvalNetwork network = LoadNetwork(payload, size);
            const Vector weights = network.Weights(NominalControls(specs));
            levels[size] = Measure(stimulus, [&](const Vector& x) { return EvalOutput(weights, network, x); });
        }

        std::ifstream in(path, std::ios::binary);
        OrderedJson document = OrderedJson::parse(in);    // the order of the file stays
        std::printf("%s:", Utf8(path.filename()).c_str());
        const OrderedJson old = document.contains("metadata") && document.at("metadata").is_object() ? document.at("metadata") : OrderedJson::object();
        if (old.contains("loudness") && old.at("loudness").is_number())
            std::printf(" in the file %.4f dB;", old.at("loudness").get<double>());
        for (const std::string& size : sizes)
            std::printf(" %s %.4f dB, gain %.4f%s", payload.at("config").contains("submodels") ? size.c_str() : "measured", levels[size].loudness,
                levels[size].gain, size == sizes.back() ? "\n" : ";");
        if (options.out.empty())
            continue;

        const fs::path target = options.out / path.filename();
        Require(!fs::exists(target) || !fs::equivalent(target, path), "the output folder is the one of " + Utf8(path));
        auto write = [](OrderedJson& metadata, const Level& level)
            {
                if (!metadata.is_object())
                    metadata = OrderedJson::object();
                metadata.erase("loudness");
                if (std::isfinite(level.loudness))
                    metadata["loudness"] = level.loudness;
                metadata["gain"] = level.gain;
            };
        write(document["metadata"], levels[played]);
        if (document["config"].contains("submodels"))
            for (size_t i = 0; i < sizes.size(); i++)
            {
                OrderedJson& sub = document["config"]["submodels"][i];
                write((sub.contains("model") ? sub["model"] : sub)["metadata"], levels[sizes[i]]);
            }
        fs::create_directories(options.out);
        WriteAtomic(target, document.dump());
    }
    return 0;
}
}
