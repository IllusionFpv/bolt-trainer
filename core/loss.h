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
// pre-emphasized), with a floor at floor_db below the median; synthetic silent captures stay unweighted MSE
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
        Require(energies[c].first > 0 && energies[c].second > 0, "dual_file_esr: a real capture is silent");
        raw.push_back(energies[c].first);
    }
    std::sort(raw.begin(), raw.end());
    Require(!raw.empty(), "dual_file_esr without real captures");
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
    if (job.waveform == "dual_file_esr")
        DualFileEsr(job);
}
}
