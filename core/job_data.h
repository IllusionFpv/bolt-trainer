// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// What a training needs to know: the captures and the recipe. Filled by the readers of the jobs (job.h, bolt_job.h).
#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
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

struct Capture
{
    fs::path inputPath;
    Vector input, target;    // already trimmed and aligned
    Vector controls;
    double mseScale = 1;     // times 2/(samples in the batch): the waveform error
    double emphScale = 0;    // ESR: the weight of the pre-emphasized error (0 = MSE)
    bool synthetic = false;
    std::optional<double> noise;    // power of the noise in the recording: with it the capture weighs less (core/loss.h)
    double spectralScale = 1;       // times the weight of the MRSTFT
};

namespace modules { struct Module; class ConditionerModule; class FilterModule; }

// A module the job asks for, with a value for each of its options (core/modules.h)
struct ModuleChoice
{
    std::string name;
    const modules::Module* module;
    std::vector<double> values;
};

// How the epoch that becomes the model is chosen (core/selection.h)
enum class Selection { Validation, Tolerance, Combined };
constexpr const char* SelectionNames[] = { "validation", "tolerance", "combined" };

struct Job
{
    // Bolt's job (job.json): its own output file names; false = ParaNAM Trainer's job, with the files its followers look for
    bool native = false;
    std::vector<std::string> unknown;    // settings of a ParaNAM Trainer job that Bolt has never heard of: left out, and said
    // Fingerprints of network and controls, and of the validations: resuming compares them with the checkpoint (0 = unknown)
    uint64_t signature = 0, validationSignature = 0;
    std::vector<Capture> train, validation;
    // The end of the training captures, which no step sees: their ESR is measured too, every so many epochs. Empty: never
    std::vector<Capture> trainCheck;
    size_t trainCheckEvery = 1;
    Selection selection = Selection::Validation;    // the others need trainCheck
    double selectionAlpha = 0.75;                   // Combined: how much the validations count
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
    size_t inputs = 0;       // numbers that come from the controls
    // A module in place of the hypernetwork: the branches are empty, and both widths come from its parameters (core/conditioner.h)
    std::shared_ptr<modules::ConditionerModule> conditioner;
    // A module after the network: its weights are the last ones of params[0], and it needs filterContext samples more (core/filter.h)
    std::shared_ptr<const modules::FilterModule> filter;
    size_t filterContext = 0;
    float headScale[2];
    size_t batch = 16, frames = 8192, epochs = 100;
    double audioRate = 0.004, hyperRate = 0.001, decay = 0, clip = 0, mrstftWeight = 0;
    bool spectralConvergence = true;    // in the MRSTFT, besides the log magnitude
    double spectralFloor = -300;        // dBFS: below it the log magnitude fades out (-300 = no floor)
    bool deterministic = false;         // asked by the job. Every training is: it only goes in the metadata
    double audioGamma = 1, hyperGamma = 1;    // learning rate decay, every stepSize updates
    double audioStepSize = 1, hyperStepSize = 1;    // may be fractional
    bool audioByEpoch = false, hyperByEpoch = false;    // the step sizes count epochs instead of updates
    bool adamW = false;      // the decay on the weights, not in the gradient
    double lossFactor = 1;   // of each network: 0.5 = the mean of Lite and Full instead of the sum
    std::string waveform = "mse";
    double preEmphasis = 0.85, rawWeight = 1, floorDb = 30, lossScale = 1;    // dual_file_esr only
    double levelExponent = 0;    // weight of each capture for its level (0 = none)
    bool muteReference = false;  // synthetic silent captures count as if they were at -18 dBFS
    std::vector<ModuleChoice> modules;    // only those that are on
    // Synthetic silent captures: with a value they are weighed like ParaNAM Trainer 0.11 does (core/loss.h), without one as before it
    std::optional<double> muteWeight;
    uint32_t seed = 938;
    bool fastTanh = false;    // the activation of the layers: NAM's Fasttanh instead of LeakyReLU
    bool half = false;    // 16-bit activations and layer gradients
};
}
