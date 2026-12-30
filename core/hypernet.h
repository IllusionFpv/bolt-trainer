// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// HyperA2's hypernetwork, as in ParaNAM Trainer's native worker (fast_cpu_model.py: Conditioner, HyperBranch), in float32
// on the CPU.
#pragma once

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include <Eigen/Dense>

namespace pnam
{
using Vector = std::vector<float>;

using Matrix = Eigen::Map<Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;
using ConstMatrix = Eigen::Map<const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;
using Column = Eigen::Map<Eigen::VectorXf>;
using ConstColumn = Eigen::Map<const Eigen::VectorXf>;

struct Target
{
    bool lowRank = false;
    size_t offset = 0, count = 0;            // into the base weights (.nam order)
    size_t out = 0, rank = 0, rest = 0;      // low rank only: delta = u (out x rank) @ v (rank x rest)
};

// Weights of a branch (Lite or Full) from the controls: base + deltas computed by an MLP (LeakyReLU between layers).
// The trained parameters are, in order: base, W0, b0, W1, b1, ... The anchor is not trained.
class Branch
{
public:
    std::vector<Vector> params;    // [0] = base
    std::vector<size_t> widths;    // inputs, hidden layers..., outputs of the MLP
    Vector anchor;
    std::vector<Target> targets;
    float slope = 0.01f;

    const Vector& Forward(const Vector& controls)
    {
        if (widths.empty())    // static: base only, no hypernetwork
            return params[0];

        const size_t layers = widths.size() - 1;
        inputs.assign(layers, {});
        Vector x = controls;

        for (size_t layer = 0; layer < layers; layer++)
        {
            inputs[layer] = x;
            const Vector& w = params[1 + 2 * layer];
            const Vector& b = params[2 + 2 * layer];
            const size_t in = widths[layer], out = widths[layer + 1];
            Vector y(out);
            Column result(y.data(), out);
            result.noalias() = ConstMatrix(w.data(), out, in) * ConstColumn(x.data(), in);
            result += ConstColumn(b.data(), out);
            if (layer + 1 < layers)
                result = (result.array() < 0).select(result * slope, result);
            x = std::move(y);
        }

        delta = std::move(x);
        anchored.resize(delta.size());
        for (size_t i = 0; i < delta.size(); i++)
            anchored[i] = delta[i] + anchor[i];

        weights = params[0];
        size_t pos = 0;

        for (const Target& t : targets)
        {
            if (!t.lowRank)
            {
                for (size_t i = 0; i < t.count; i++)
                    weights[t.offset + i] += delta[pos + i];
                pos += t.count;
                continue;
            }

            const float* u = anchored.data() + pos;
            const float* v = u + t.out * t.rank;
            Matrix(weights.data() + t.offset, t.out, t.rest).noalias() += ConstMatrix(u, t.out, t.rank) * ConstMatrix(v, t.rank, t.rest);
            pos += t.rank * (t.out + t.rest);
        }

        return weights;
    }

    // From the gradient of the weights to that of the parameters (same order as params). After Forward().
    std::vector<Vector> Backward(const Vector& gradient) const
    {
        if (widths.empty())
            return { gradient };

        Vector d(delta.size(), 0.0f);
        size_t pos = 0;

        for (const Target& t : targets)
        {
            const float* g = gradient.data() + t.offset;
            if (!t.lowRank)
            {
                for (size_t i = 0; i < t.count; i++)
                    d[pos + i] = g[i];
                pos += t.count;
                continue;
            }

            const float* u = anchored.data() + pos;
            const float* v = u + t.out * t.rank;
            float* du = d.data() + pos;
            float* dv = du + t.out * t.rank;

            const ConstMatrix G(g, t.out, t.rest);
            Matrix(du, t.out, t.rank).noalias() = G * ConstMatrix(v, t.rank, t.rest).transpose();
            Matrix(dv, t.rank, t.rest).noalias() = ConstMatrix(u, t.out, t.rank).transpose() * G;
            pos += t.rank * (t.out + t.rest);
        }

        std::vector<Vector> result(params.size());
        result[0] = gradient;
        Vector g = std::move(d);

        for (size_t layer = widths.size() - 1; layer-- > 0;)
        {
            const Vector& x = inputs[layer];
            const Vector& w = params[1 + 2 * layer];
            const size_t in = widths[layer], out = widths[layer + 1];
            Vector& dw = result[1 + 2 * layer];
            dw.resize(w.size());
            Matrix(dw.data(), out, in).noalias() = ConstColumn(g.data(), out) * ConstColumn(x.data(), in).transpose();
            result[2 + 2 * layer] = g;

            if (layer == 0)
                break;

            Vector previous(in);
            Column back(previous.data(), in);
            back.noalias() = ConstMatrix(w.data(), out, in).transpose() * ConstColumn(g.data(), out);
            // x is the output of the previous layer: same sign
            back = (ConstColumn(x.data(), in).array() > 0).select(back, back * slope);
            g = std::move(previous);
        }

        return result;
    }

    // After Forward(): the input of each MLP layer (for the screen)
    const std::vector<Vector>& Inputs() const { return inputs; }

    size_t Positions() const
    {
        size_t pos = 0;
        for (const Target& t : targets)
            pos += t.lowRank ? t.rank * (t.out + t.rest) : t.count;
        return pos;
    }

private:
    std::vector<Vector> inputs;
    Vector delta, anchored, weights;
};
}
