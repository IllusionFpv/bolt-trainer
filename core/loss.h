// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// How much each capture weighs in the loss. All of it is decided once, before the training: a step only reads the numbers.
#pragma once

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include "job_data.h"

namespace pnam
{
// Like the worker's file_energies + waveform_gradient: each real capture divided by its energy (whole and
// pre-emphasized), with a floor at floor_db below the median. A synthetic silent capture has no energy to divide by: with muteWeight it
// takes the median of the real ones (before the floor) times that weight, whatever the level exponent; without, it stays unweighted MSE
inline void DualFileEsr(Job& job)
{
    const float pre = (float)job.preEmphasis;
    std::vector<std::pair<double, double>> energies(job.train.size());
    std::vector<double> raw, emph;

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
        emph.push_back(energies[c].second);
    }
    std::sort(raw.begin(), raw.end());
    std::sort(emph.begin(), emph.end());
    Require(!raw.empty(), "dual_file_esr without real captures");
    const auto median = [](const std::vector<double>& sorted) { return (sorted[(sorted.size() - 1) / 2] + sorted[sorted.size() / 2]) / 2; };
    const double floor = raw[(raw.size() - 1) / 2] * std::pow(10.0, -job.floorDb / 10.0);

    for (size_t c = 0; c < job.train.size(); c++)
    {
        Capture& capture = job.train[c];
        if (capture.synthetic)
        {
            const double scale = job.lossScale * job.muteWeight.value_or(0);
            capture.mseScale = job.muteWeight ? job.rawWeight * scale / median(raw) : 1;
            capture.emphScale = job.muteWeight ? scale / median(emph) : 0;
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
    // Noisy recordings count less, down to a tenth: ParaNAM Trainer's capture_loss_scales. Silent captures have no recording
    for (Capture& capture : job.train)
        if (capture.noise && !capture.synthetic)
        {
            double total = 0;
            for (float value : capture.target)
                total += (double)value * value;
            total /= (double)capture.target.size();
            const double clean = total > 0 ? std::max(0.0, 1 - *capture.noise / total) : *capture.noise > 0 ? 0.0 : 1.0;
            capture.mseScale *= std::max(0.1, clean);
            capture.spectralScale = std::max(0.2, std::sqrt(clean));
        }
    if (job.waveform == "dual_file_esr")
        DualFileEsr(job);
    else if (job.muteWeight)
        for (Capture& capture : job.train)
            if (capture.synthetic)
                capture.mseScale *= *job.muteWeight;
}
}
