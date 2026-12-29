// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// Two steps of Adam and AdamW (core/optimizer.h) against the same formulas written out in double. No GPU. Exit code 1 if they differ.
#include <cstdio>

#include "optimizer.h"

int main()
{
    int failed = 0;
    constexpr double Rate = 0.01, Decay = 0.5, Clip = 1;    // a large decay, to see it
    const double steps[2][3] = { { 3, -4, 0 }, { 0.1, 0.2, -0.3 } };    // the norm of the first is 5: clipped
    for (const bool adamW : { false, true })
    {
        pnam::Vector weights = { 1, -2, 3 };
        double w[3] = { 1, -2, 3 }, m[3] = {}, v[3] = {};
        pnam::Adam adam;
        for (int n = 0; n < 2; n++)
        {
            const pnam::Vector gradient(steps[n], steps[n] + 3);
            adam.Update({ &weights }, { &gradient }, { Rate }, Decay, Clip, adamW);
            const double factor = n == 0 ? Clip / (5 + 1e-6) : 1;
            for (int i = 0; i < 3; i++)
            {
                const double g = steps[n][i] * factor + (adamW ? 0 : Decay * w[i]);
                if (adamW)
                    w[i] -= Rate * Decay * w[i];
                m[i] = 0.9 * m[i] + 0.1 * g;
                v[i] = 0.999 * v[i] + 0.001 * g * g;
                w[i] -= Rate * m[i] / (1 - std::pow(0.9, n + 1)) / (std::sqrt(v[i] / (1 - std::pow(0.999, n + 1))) + 1e-8);
                const bool good = std::abs(weights[i] - w[i]) < 1e-6;
                failed += !good;
                std::printf("%s  %s, step %d, weight %d: %.7f, expected %.7f\n", good ? "ok  " : "FAIL", adamW ? "AdamW" : "Adam", n + 1, i, weights[i], w[i]);
            }
        }
    }
    return failed != 0;
}
