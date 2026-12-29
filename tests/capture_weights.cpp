// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// How much each capture weighs in the loss (core/loss.h), against numbers worked out by hand. No GPU. Exit code 1 if they differ.
#include <cstdio>

#include "loss.h"

static int failed = 0;

static void Check(const char* what, double found, double wanted)
{
    const bool good = std::abs(found - wanted) <= 1e-6 * std::abs(wanted);
    failed += !good;
    std::printf("%s  %s: %.9g, expected %.9g\n", good ? "ok  " : "FAIL", what, found, wanted);
}

// Square waves of amplitude 0.5, 1, 2 and 4 (energy 0.25, 1, 4, 16) and a silent capture. Every sample changes sign, so with a
// pre-emphasis of 1 the difference is twice the amplitude: 4 times the energy
static pnam::Job Make(const char* waveform, std::optional<double> muteWeight)
{
    pnam::Job job;
    job.waveform = waveform;
    job.muteWeight = muteWeight;
    job.preEmphasis = 1;
    job.rawWeight = 3;
    job.lossScale = 0.5;
    job.floorDb = 0;    // the floor is the lower of the two middle energies: 1
    for (const float amplitude : { 0.5f, 1.0f, 2.0f, 4.0f, 0.0f })
    {
        pnam::Capture capture;
        for (int i = 0; i < 1000; i++)
            capture.target.push_back(i % 2 ? amplitude : -amplitude);
        capture.synthetic = amplitude == 0;
        job.train.push_back(std::move(capture));
    }
    return job;
}

int main()
{
    for (const std::optional<double> weight : { std::optional<double>(), std::optional<double>(1), std::optional<double>(2), std::optional<double>(0) })
    {
        std::printf("weight of the silent captures: %s\n", weight ? std::to_string(*weight).c_str() : "none");
        pnam::Job job = Make("dual_file_esr", weight);
        job.levelExponent = weight ? 1 : 0;    // it must not count for the silent capture
        pnam::WeighCaptures(job);
        const double level = weight ? std::pow(std::pow(10.0, -1.8) / 4, 0.5) : 1;    // of the capture with energy 4
        Check("  ESR, energy 4", job.train[2].mseScale, 3 * 0.5 * level / 4);
        Check("  ESR, energy 4, pre-emphasized", job.train[2].emphScale, 0.5 * level / 16);
        // the median of 0.25, 1, 4, 16 is 2.5: the mean of the two in the middle, without the floor
        Check("  ESR, silent", job.train[4].mseScale, weight ? 3 * 0.5 * *weight / 2.5 : 1);
        Check("  ESR, silent, pre-emphasized", job.train[4].emphScale, weight ? 0.5 * *weight / 10 : 0);

        job = Make("mse", weight);
        job.levelExponent = 2;
        job.muteReference = true;
        pnam::WeighCaptures(job);
        Check("  MSE, energy 4", job.train[2].mseScale, std::pow(10.0, -1.8) / 4);
        Check("  MSE, silent", job.train[4].mseScale, weight.value_or(1));
    }

    // Energy 4, noise 1: three quarters are clean. Energy 1, all noise: the least. The others are not measured, or silent
    std::printf("noise\n");
    pnam::Job job = Make("mse", {});
    job.train[2].noise = 1;
    job.train[1].noise = 5;
    job.train[4].noise = 1;
    pnam::WeighCaptures(job);
    const double wanted[5][2] = { { 1, 1 }, { 0.1, 0.2 }, { 0.75, std::sqrt(0.75) }, { 1, 1 }, { 1, 1 } };
    for (int c = 0; c < 5; c++)
    {
        Check("  waveform", job.train[c].mseScale, wanted[c][0]);
        Check("  MRSTFT", job.train[c].spectralScale, wanted[c][1]);
    }
    return failed != 0;
}
