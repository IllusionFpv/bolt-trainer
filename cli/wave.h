// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// The A2's output computed on the CPU, from the weights in .nam order: to draw it on the screen and for bolt eval, without
// touching the GPU.
#pragma once

#include <cstddef>
#include <vector>

#include <Eigen/Dense>

#include "Activation.h"

namespace pnam
{
inline constexpr int WaveKernels[23] = { 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 15, 15, 6, 6, 6, 6, 6, 6, 6 };
inline constexpr int WaveDilations[23] = { 1, 3, 7, 17, 41, 101, 239, 1, 3, 7, 17, 41, 101, 239, 1, 13, 1, 3, 7, 17, 41, 101, 239 };

// The output for count samples, without the first warmup ones (they only fill the receptive field)
inline std::vector<float> WaveAfter(const std::vector<float>& weights, int channels, float headScale, const float* x, size_t count,
    size_t warmup, bool fastTanh = false)
{
    using Rows = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    using Map = Eigen::Map<const Rows>;
    const Eigen::Index n = (Eigen::Index)count, c = channels;
    const Eigen::Map<const Eigen::RowVectorXf> in(x, n);
    const float* w = weights.data();

    Eigen::MatrixXf state = Map(w, c, 1) * in, head = Eigen::MatrixXf::Zero(c, n), z(c, n);
    w += c;
    Rows tap(c, c);

    for (size_t layer = 0; layer < 23; layer++)
    {
        const int kernel = WaveKernels[layer], dilation = WaveDilations[layer];
        const float* conv = w;    // (output, input, k): k = kernel - 1 is the current sample
        w += c * c * kernel;
        const Eigen::Map<const Eigen::VectorXf> bias(w, c);
        w += c;
        z = bias.replicate(1, n);
        for (int k = 0; k < kernel; k++)
        {
            const Eigen::Index delay = (Eigen::Index)(kernel - 1 - k) * dilation;
            if (delay >= n)
                continue;
            for (Eigen::Index i = 0; i < c; i++)
                for (Eigen::Index j = 0; j < c; j++)
                    tap(i, j) = conv[(i * c + j) * kernel + k];
            z.rightCols(n - delay).noalias() += tap * state.leftCols(n - delay);
        }
        z.noalias() += Map(w, c, 1) * in;
        w += c;
        if (fastTanh)
            z = z.unaryExpr([](float v) { return cpugrad::FastTanhT<float, 1>::Value(v); }).eval();
        else
            z = (z.array() < 0).select(z * 0.01f, z);
        head += z;
        const Map mix(w, c, c);
        w += c * c;
        const Eigen::Map<const Eigen::VectorXf> mixBias(w, c);
        w += c;
        state.noalias() += mix * z;
        state.colwise() += mixBias;
    }

    std::vector<float> out(count - warmup);
    const float* bias = w + c * 16;
    for (Eigen::Index t = (Eigen::Index)warmup; t < n; t++)
    {
        float sum = *bias;
        for (int k = 0; k < 16; k++)
        {
            const Eigen::Index at = t - (15 - k);
            if (at >= 0)
                sum += Map(w, c, 16).col(k).dot(head.col(at));
        }
        out[(size_t)t - warmup] = sum * headScale;
    }
    return out;
}

// Before the signal there is silence, and the network settles on it (with the biases, the response to zero is not zero), as on the GPU
inline std::vector<float> Wave(const std::vector<float>& weights, int channels, float headScale, const std::vector<float>& signal, bool fastTanh = false)
{
    constexpr size_t Warmup = 6346;    // the receptive field
    std::vector<float> x(Warmup, 0.0f);
    x.insert(x.end(), signal.begin(), signal.end());
    return WaveAfter(weights, channels, headScale, x.data(), x.size(), Warmup, fastTanh);
}
}
