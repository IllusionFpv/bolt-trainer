// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// Adam, as in ParaNAM Trainer's native worker (fast_cpu_training.py: optimize), in float32 on the CPU.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

#include "hypernet.h"

namespace pnam
{
// Adam (beta 0.9 / 0.999) with clipping by global norm. The weight decay is added to the gradient or, for AdamW, taken from the weights
class Adam
{
public:
    // False, with nothing changed, if the gradient is not made of finite numbers: a single one of those would ruin the weights
    // and the moments for good
    bool Update(const std::vector<Vector*>& params, const std::vector<const Vector*>& gradients, const std::vector<double>& rates,
        double decay, double clip, bool adamW = false)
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
            if (adamW)
                w *= (float)(1 - rates[i] * decay);
            else if (decay != 0)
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
