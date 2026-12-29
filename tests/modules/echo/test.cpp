// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// Backward() on the processor against the derivative of sum(gradient * output), and Join() against Split().
#include <cmath>
#include <cstdio>
#include <random>

#include "echo.h"

int main()
{
    using namespace pnam::modules::echo;
    constexpr size_t Frames = 50, Delay = 7;
    std::mt19937 random(1);
    std::normal_distribution<float> normal;
    std::vector<float> x(Frames + Delay), g(Frames), y(Frames), dx(Frames + Delay), weight = { 0.3f }, dw(1);
    for (std::vector<float>* v : { &x, &g })
        for (float& value : *v)
            value = normal(random);

    const nlohmann::json network = { { "version", "0.7.0" }, { "architecture", "WaveNet" }, { "sample_rate", 48000 }, { "metadata", { { "name", "a" } } } };
    const Echo echo(Delay, network);
    auto total = [&]
        {
            echo.Forward(weight, x.data(), y.data(), Frames);
            double sum = 0;
            for (size_t t = 0; t < Frames; t++)
                sum += (double)y[t] * g[t];
            return sum;
        };
    echo.Backward(weight, x.data(), g.data(), dx.data(), dw, Frames);
    bool good = true;
    auto check = [&](float& value, double given)    // the output is linear in each value: any step is good
        {
            const float kept = value;
            value = kept + 1;
            const double up = total();
            value = kept - 1;
            const double wanted = (up - total()) / 2;
            value = kept;
            good &= std::abs(given - wanted) < 1e-5 * (1 + std::abs(wanted));
        };
    for (size_t t = 0; t < x.size(); t++)
        check(x[t], dx[t]);
    check(weight[0], dw[0]);

    nlohmann::json back;
    const nlohmann::json model = echo.Join(network, weight);
    good &= Echo(100, model).Split(model, back) == weight && back == network && Echo(100, model).Context() == Delay;
    std::printf(good ? "ok\n" : "FAIL\n");
    return good ? 0 : 1;
}
