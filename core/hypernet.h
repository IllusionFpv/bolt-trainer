// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// HyperA2's hypernetwork and Adam, as in ParaNAM Trainer's native worker (fast_cpu_model.py: Conditioner,
// HyperBranch; fast_cpu_training.py: optimize), in float32 on the CPU.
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

// Adam (beta 0.9 / 0.999) with weight decay added to the gradient and clipping by global norm
class Adam
{
public:
    // False, with nothing changed, if the gradient is not made of finite numbers: a single one of those would ruin the weights
    // and the moments for good
    bool Update(const std::vector<Vector*>& params, const std::vector<const Vector*>& gradients, const std::vector<double>& rates,
        double decay, double clip)
    {
        if (moments.empty())
            for (const Vector* p : params)
                moments.push_back({ Vector(p->size(), 0.0f), Vector(p->size(), 0.0f) });

        double total = 0;    // finite floats cannot overflow it
        for (const Vector* g : gradients)
            total += ConstColumn(g->data(), g->size()).cast<double>().squaredNorm();
        if (!std::isfinite(total))
            return false;
        step++;
        const double factor = clip > 0 ? std::min(1.0, clip / (std::sqrt(total) + 1e-6)) : 1.0;

        const float bias2 = (float)(1 - std::pow(0.999, (double)step));

        for (size_t i = 0; i < params.size(); i++)
        {
            const Eigen::Index n = (Eigen::Index)params[i]->size();
            Column w(params[i]->data(), n), m(moments[i].first.data(), n), v(moments[i].second.data(), n);
            const float rate = (float)(rates[i] / (1 - std::pow(0.9, (double)step)));

            value = ConstColumn(gradients[i]->data(), n) * (float)factor;
            if (decay != 0)
                value += (float)decay * w;
            m = m * 0.9f + 0.1f * value;
            v = (v.array() * 0.999f + 0.001f * value.array().square()).matrix();
            w.array() -= rate * m.array() / ((v.array() / bias2).sqrt() + 1e-8f);
        }
        return true;
    }

    // State to put in the checkpoint; after Load() (on a new Adam) the expected sizes are passed to Prepare()
    std::vector<std::pair<Vector, Vector>> moments;
    size_t step = 0;

private:
    Eigen::VectorXf value;    // clipped gradient, with the decay
};
}
