// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-FileCopyrightText: 2026 DLC86
// SPDX-License-Identifier: GPL-3.0-only
// Which epoch becomes the model, besides the usual lowest ESR of the validations. The rules are those of ParaNAM Trainer
// (paranam/checkpoint_selection.py, MIT: see THIRD_PARTY.md); they also look at the ESR on the end of the training captures.
#pragma once

#include <algorithm>
#include <cmath>
#include <tuple>
#include <vector>

#include "export.h"
#include "job_data.h"

namespace pnam
{
// Validation ESR up to this much above the lowest one is as good
constexpr double SelectionTolerance = 0.05;

inline double SelectionLimit(double lowest) { return lowest * (1 + SelectionTolerance) + 1e-12; }

// The best of the candidates, which are never empty
inline const Best& Select(const std::vector<Best>& candidates, Selection method, double alpha)
{
    double limit = INFINITY;
    if (method == Selection::Tolerance)
        limit = SelectionLimit(std::min_element(candidates.begin(), candidates.end(), [](const Best& a, const Best& b) { return a.esr < b.esr; })->esr);
    auto rank = [&](const Best& c)
        {
            const double score = method == Selection::Combined ? alpha * c.esr + (1 - alpha) * c.train : method == Selection::Tolerance ? c.train : c.esr;
            return std::tuple(!(c.esr <= limit), score, c.esr, c.epoch);
        };
    return *std::min_element(candidates.begin(), candidates.end(), [&](const Best& a, const Best& b) { return rank(a) < rank(b); });
}

// Adds a candidate, unless it can no longer win; false: nothing changed. With Tolerance the band is the one around the lowest ESR of
// the whole training, known only at the end: until then every candidate stays that no other beats on both ESRs
inline bool AddCandidate(std::vector<Best>& candidates, Best candidate, Selection method, double alpha)
{
    const uint64_t epoch = candidate.epoch;
    if (method == Selection::Combined)
    {
        candidates.push_back(std::move(candidate));
        candidates = { Best(Select(candidates, method, alpha)) };
        return candidates[0].epoch == epoch;
    }
    for (const Best& old : candidates)
        if (old.esr <= candidate.esr && old.train <= candidate.train)
            return false;
    std::erase_if(candidates, [&](const Best& old) { return candidate.esr <= old.esr && candidate.train <= old.train; });
    candidates.push_back(std::move(candidate));
    double lowest = INFINITY;
    for (const Best& c : candidates)
        lowest = std::min(lowest, c.esr);
    std::erase_if(candidates, [&](const Best& c) { return !(c.esr <= SelectionLimit(lowest)); });
    return true;    // also when only the band moved
}
}
