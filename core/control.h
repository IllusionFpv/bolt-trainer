// SPDX-License-Identifier: GPL-3.0-only
// Avanzamento e comandi nella cartella del job, con gli stessi file del worker del ParaNAM Trainer, così chi segue un suo
// addestramento (vulkan_job.py, vforge) segue anche questo: progress.json, resume-0.json, command.json.
#pragma once

#include <chrono>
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
    Control(const fs::path& dir, const std::string& device) : dir(dir)
    {
        fs::remove(dir / "command.json");    // una richiesta rimasta dal giro prima fermerebbe subito questo
        progress = Read("progress.json");
        progress["device"] = "vulkan";
        progress["device_name"] = device;
        progress.erase("error");
        started = std::chrono::steady_clock::now() - std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(progress.value("elapsed", 0.0)));
    }

    Json History() const { return progress.value("esr_history", Json::array()); }

    // La cronologia fino all'epoca del checkpoint da cui si riparte (il resto si rifà)
    void Resume(size_t epoch)
    {
        Json history = Json::array();
        if (progress.contains("esr_history"))
            for (const Json& record : progress["esr_history"])
                if (record.value("epoch", (size_t)0) <= epoch)
                    history.push_back(record);
        progress["esr_history"] = std::move(history);
        progress["completed_epoch"] = epoch;
    }

    // full o lite: null se quella larghezza non si addestra. best: l'ESR migliore di Full (di Lite se c'è solo lei)
    void Epoch(size_t epoch, const Json& full, const Json& lite, double bestFull)
    {
        const double mean = full.is_null() ? lite.get<double>() : lite.is_null() ? full.get<double>() : (full.get<double>() + lite.get<double>()) / 2;
        progress["esr_history"].push_back({ { "epoch", epoch }, { "full", full }, { "lite", lite }, { "mean", mean } });
        progress["completed_epoch"] = epoch;
        progress["epoch"] = epoch;
        progress["best_esr"] = bestFull;
        progress["resume_available"] = true;
    }

    // Chi legge può tenere aperto il file: un avanzamento non scritto non deve fermare l'addestramento
    void Write(const Json& changes)
    {
        progress.update(changes);
        progress["elapsed"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        Save("progress.json", progress);
    }

    void Save(const std::string& name, const Json& value) const
    {
        try
        {
            WriteAtomic(dir / name, value.dump());
        }
        catch (const std::exception&)
        {
        }
    }

    // Un errore durante l'addestramento: chi guarda non deve credere che stia ancora girando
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
            WriteAtomic(dir / "progress.json", progress.dump(-1, ' ', false, Json::error_handler_t::replace));
        }
        catch (const std::exception&)
        {
        }
    }

    // "pause", "stop" oppure "" (anche se il file è a metà: si rilegge al giro dopo)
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
