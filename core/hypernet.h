// SPDX-License-Identifier: GPL-3.0-only
// L'ipernetwork di HyperA2 e Adam, come nel worker nativo del ParaNAM Trainer (fast_cpu_model.py: Conditioner,
// HyperBranch; fast_cpu_training.py: optimize), in float32 sulla CPU.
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
    size_t offset = 0, count = 0;            // nei pesi di base (ordine .nam)
    size_t out = 0, rank = 0, rest = 0;      // solo basso rango: delta = u (out x rank) @ v (rank x rest)
};

// Pesi di un ramo (Lite o Full) dalle manopole: base + delta calcolati da una MLP (LeakyReLU fra gli strati).
// I parametri addestrati sono, nell'ordine: base, W0, b0, W1, b1, ... L'ancora non si addestra.
class Branch
{
public:
    std::vector<Vector> params;    // [0] = base
    std::vector<size_t> widths;    // ingressi, strati nascosti..., uscite della MLP
    Vector anchor;
    std::vector<Target> targets;
    float slope = 0.01f;

    const Vector& Forward(const Vector& controls)
    {
        if (widths.empty())    // statico: solo la base, niente ipernetwork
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

    // Dal gradiente dei pesi a quello dei parametri (stesso ordine di params). Dopo Forward().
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
            // x e' l'uscita dello strato prima: stesso segno
            back = (ConstColumn(x.data(), in).array() > 0).select(back, back * slope);
            g = std::move(previous);
        }

        return result;
    }

    // Dopo Forward(): l'ingresso di ogni strato della MLP (per la schermata)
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

// Adam (beta 0,9 / 0,999) con decadimento dei pesi aggiunto al gradiente e taglio per norma globale
class Adam
{
public:
    void Update(const std::vector<Vector*>& params, const std::vector<const Vector*>& gradients, const std::vector<double>& rates,
        double decay, double clip)
    {
        if (moments.empty())
            for (const Vector* p : params)
                moments.push_back({ Vector(p->size(), 0.0f), Vector(p->size(), 0.0f) });

        step++;

        double factor = 1;
        if (clip > 0)
        {
            double total = 0;
            for (const Vector* g : gradients)
                total += ConstColumn(g->data(), g->size()).cast<double>().squaredNorm();
            factor = std::min(1.0, clip / (std::sqrt(total) + 1e-6));
        }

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
    }

    // Stato da mettere nel checkpoint; dopo Load() (su un Adam nuovo) si passano le dimensioni attese in Prepare()
    std::vector<std::pair<Vector, Vector>> moments;
    size_t step = 0;

private:
    Eigen::VectorXf value;    // gradiente tagliato, col decadimento
};
}
