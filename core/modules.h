// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// The modules (modules/README.md) inside this Bolt, and those that a job asks for. No module is named here: the list is written by
// CMake from the folders it finds.
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "bolt_modules.inc"    // in the build folder: the headers of the modules, and BOLT_MODULES(X)
#include "job_data.h"
#include "module.h"

namespace pnam
{
struct ListedModule
{
    const char* name;
    const modules::Module* module;
};

inline const std::vector<ListedModule>& AllModules()
{
#define BOLT_LISTED(name) { #name, &modules::name::Declared },
    static const std::vector<ListedModule> all = { BOLT_MODULES(BOLT_LISTED) };
#undef BOLT_LISTED
    return all;
}

// { "NAME": { "OPTION": number, ... }, ... }: a module that is there is on. Every problem goes to say(where, what)
inline std::vector<ModuleChoice> ReadModules(const Json& wanted, bool isStatic, const std::string& where,
    const std::function<void(const std::string&, const std::string&)>& say)
{
    std::vector<ModuleChoice> choices;
    if (!wanted.is_object())
    {
        say(where, "must be an object");
        return choices;
    }
    for (const auto& [name, values] : wanted.items())
    {
        const std::string here = where + "." + name;
        const modules::Module* module = nullptr;
        std::string known;
        for (const ListedModule& listed : AllModules())
        {
            known += (known.empty() ? "" : ", ") + std::string(listed.name);
            if (name == listed.name)
                module = listed.module;
        }
        if (!module)
        {
            say(where, "this Bolt has no module \"" + name + "\" (it has: " + (known.empty() ? "none" : known) + ")");
            continue;
        }
        if (isStatic && !module->forStatic)
            say(here, "only for parametric models");
        if (!isStatic && module->makeFilter)
            say(here, "only for static models");
        if (!values.is_object())
        {
            say(here, "must be an object");
            continue;
        }
        ModuleChoice choice = { name, module, {} };
        for (const modules::Option& option : module->options)
        {
            double value = option.standard;
            if (values.contains(option.name))
            {
                const Json& given = values.at(option.name);
                value = given.is_number() ? given.get<double>() : NAN;
                if (!(value >= option.low && value <= option.high))
                {
                    char text[96];
                    std::snprintf(text, sizeof text, "must be a number between %g and %g", option.low, option.high);
                    say(here + "." + option.name, text);
                }
            }
            choice.values.push_back(value);
        }
        for (const auto& [key, ignored] : values.items())
        {
            bool found = false;
            for (const modules::Option& option : module->options)
                found |= key == option.name;
            if (!found)
                say(here, "unknown key \"" + key + "\"");
        }
        choices.push_back(std::move(choice));
    }
    return choices;
}

// The same object back, with every value: for the metadata of the model
inline Json ModulesJson(const Job& job)
{
    Json all = Json::object();
    for (const ModuleChoice& choice : job.modules)
    {
        Json& values = all[choice.name] = Json::object();
        for (size_t i = 0; i < choice.values.size(); i++)
            values[choice.module->options[i].name] = choice.values[i];
    }
    return all;
}

// The module that takes the place of the waveform loss, if there is one
inline const ModuleChoice* WaveformModule(const Job& job)
{
    for (const ModuleChoice& choice : job.modules)
        if (choice.module->replacesWaveform)
            return &choice;
    return nullptr;
}

inline std::string WaveformName(const Job& job)
{
    const ModuleChoice* choice = WaveformModule(job);
    return choice ? choice->name : job.waveform;
}

// Why the job cannot have the module it asks for in place of the waveform loss; empty: it can
inline std::string WaveformProblem(const Job& job)
{
    const ModuleChoice* choice = WaveformModule(job);
    if (!choice)
        return "";
    const std::string what = "the module " + choice->name + " takes the place of the waveform loss: ";
    for (const ModuleChoice& other : job.modules)
        if (other.module->replacesWaveform && &other != choice)
            return what + "not together with " + other.name;
    return job.waveform != "mse" ? what + "the job must ask for mse, not " + job.waveform : "";
}

inline std::vector<std::unique_ptr<modules::LossModule>> LossModules(const Job& job)
{
    // The one in place of the waveform loss first, where the waveform loss would be: the order changes the rounding
    std::vector<std::unique_ptr<modules::LossModule>> found;
    for (const bool waveform : { true, false })
        for (const ModuleChoice& choice : job.modules)
            if (choice.module->makeLoss && choice.module->replacesWaveform == waveform)
                found.push_back(choice.module->makeLoss(choice.values));
    return found;
}
}
