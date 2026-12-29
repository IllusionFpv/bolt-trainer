// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// The modules (modules/README.md) that a job asks for.
#pragma once

#include <memory>
#include <vector>

#include "../modules/rms_level/rms_level.h"
#include "job_data.h"

namespace pnam
{
inline std::vector<std::unique_ptr<modules::LossModule>> LossModules(const Job& job)
{
    std::vector<std::unique_ptr<modules::LossModule>> found;
    if (job.rmsLevelWeight > 0)
        found.push_back(std::make_unique<modules::RmsLevel>(job.rmsLevelWeight, job.rmsLevelMinimum));
    return found;
}
}
