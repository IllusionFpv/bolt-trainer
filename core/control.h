// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// Progress and commands in the job folder, with the same files as the ParaNAM Trainer worker, so whoever follows one of
// its trainings (vulkan_job.py, vforge) can follow this one too: progress.json, resume-0.json, command.json.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <string>

#include "export.h"
#include "job.h"

namespace pnam
{
inline std::string Utf8(const fs::path& path)
{
    const std::u8string text = path.u8string();
    return std::string(text.begin(), text.end());
}

class Control
{
public:
    // Changes only if whoever reads progress.json today would misread it; new keys do not count
    static constexpr int ProgressVersion = 1;

    // A request left over from the previous run would stop the new one right away. To be called before loading the captures:
    // from then on a request is for this run, and is carried out at the first step
    static void Clear(const fs::path& dir) { fs::remove(dir / "command.json"); }

    // device: the name of the card, or of the processor with onCpu
    Control(const fs::path& dir, const std::string& device, bool onCpu, bool uniformWeights) : dir(dir)
    {
        progress = Read("progress.json");
        progress["version"] = ProgressVersion;
        progress["device"] = onCpu ? "cpu" : "vulkan";
        progress["device_name"] = device;
        progress["uniform_weights"] = uniformWeights;    // UniformWeights() in gpu_a2.h
        progress.erase("error");
        progress.erase("on_hold");    // left there by a run closed during a pause from the keyboard
        started = std::chrono::steady_clock::now() - std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(progress.value("elapsed", 0.0)));
    }

    Json History() const { return progress.value("esr_history", Json::array()); }

    // The history up to the epoch of the checkpoint we resume from (the rest is done again)
    void Resume(size_t epoch)
    {
        Json history = Json::array();
        if (progress.contains("esr_history"))
            for (const Json& record : progress["esr_history"])
                if (record.value("epoch", (size_t)0) <= epoch)
                    history.push_back(record);
        progress["esr_history"] = std::move(history);
        progress["completed_epoch"] = epoch;
        if (!epoch)    // from the start: the time of an earlier training does not count
            started = std::chrono::steady_clock::now();
    }

    // Settings of the job left out because Bolt does not know them; the key is there only if there are some
    void Unknown(const std::vector<std::string>& settings)
    {
        progress.erase("unknown_settings");
        if (!settings.empty())
            progress["unknown_settings"] = settings;
    }

    // Seconds of training, all runs together; without the pauses
    double Elapsed() const { return std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(); }

    // A pause just ended: it does not count
    void Skip(std::chrono::steady_clock::duration pause) { started += pause; }

    // full or lite: null if that width is not trained. best: the best ESR of Full (of Lite if it is the only one)
    // trainFull, trainLite: the ESR on the training captures, null if it was not measured at this epoch
    void Epoch(size_t epoch, const Json& full, const Json& lite, double bestFull, const Json& trainFull = {}, const Json& trainLite = {})
    {
        const double mean = full.is_null() ? lite.get<double>() : lite.is_null() ? full.get<double>() : (full.get<double>() + lite.get<double>()) / 2;
        progress["esr_history"].push_back({ { "epoch", epoch }, { "full", full }, { "lite", lite }, { "mean", mean } });
        TrainEsr(epoch, trainFull, trainLite);
        progress["completed_epoch"] = epoch;
        progress["epoch"] = epoch;
        progress["best_esr"] = bestFull;
        progress["resume_available"] = true;
    }

    // The ESR on the training captures at an epoch of the history; the last one said is also outside of it, with the best of them
    void TrainEsr(size_t epoch, const Json& full, const Json& lite)
    {
        if (full.is_null() && lite.is_null())
            return;
        double lowest = INFINITY;
        for (Json& record : progress["esr_history"])
        {
            if (record.value("epoch", (size_t)0) == epoch)
            {
                if (!full.is_null())
                    record["train_full"] = full;
                if (!lite.is_null())
                    record["train_lite"] = lite;
            }
            const Json value = record.value("train_full", record.value("train_lite", Json()));
            if (value.is_number())
                lowest = std::min(lowest, value.get<double>());
        }
        if (!full.is_null())
            progress["train_esr_full"] = full;
        if (!lite.is_null())
            progress["train_esr_lite"] = lite;
        progress["best_train_esr"] = std::isfinite(lowest) ? Json(lowest) : Json();
    }

    // A reader may be holding the file open: a progress update that cannot be written must not stop the training. While it runs it is
    // not tried again either, the next one comes soon; the last word (completed, paused, stopped) is
    void Write(const Json& changes)
    {
        progress.update(changes);
        progress["elapsed"] = Elapsed();
        Save("progress.json", progress, std::chrono::seconds(progress.value("status", "") == "running" ? 0 : 5));
    }

    void Save(const std::string& name, const Json& value, std::chrono::milliseconds patience = std::chrono::seconds(5)) const
    {
        try
        {
            WriteAtomic(dir / name, value.dump(), patience);
        }
        catch (const std::exception&)
        {
        }
    }

    // An error during training: whoever is watching must not believe it is still running
    static void Failed(const fs::path& dir, const std::string& error)
    {
        try
        {
            std::ifstream file(dir / "progress.json", std::ios::binary);
            Json progress = file ? Json::parse(file, nullptr, false) : Json();
            file.close();
            if (!progress.is_object())
                progress = Json::object();
            progress["status"] = "failed";
            progress["error"] = error;
            progress["eta"] = nullptr;
            progress["version"] = ProgressVersion;
            progress.erase("on_hold");
            WriteAtomic(dir / "progress.json", progress.dump(-1, ' ', false, Json::error_handler_t::replace));
        }
        catch (const std::exception&)
        {
        }
    }

    // "pause", "stop" or "" (also when the file is half written: it is read again on the next round)
    std::string Request() const
    {
        const std::string action = Read("command.json").value("action", "");
        return action == "pause" || action == "stop" ? action : "";
    }

private:
    Json Read(const std::string& name) const
    {
        std::ifstream file(dir / name, std::ios::binary);
        const Json value = file ? Json::parse(file, nullptr, false) : Json();
        return value.is_object() ? value : Json::object();
    }

    fs::path dir;
    Json progress;
    std::chrono::steady_clock::time_point started;
};
}
