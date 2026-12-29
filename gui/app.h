// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// The GUI computes nothing: it runs bolt and reads the files described in docs/job.md (job.json, progress.json, command.json).
#pragma once

#include <chrono>
#include <memory>
#include <string>
#include <vector>

#include "system.h"

struct ImGuiStyle;

namespace gui
{
void Style(ImGuiStyle& style);

class App
{
public:
    void Dropped(const fs::path& path);    // a folder, a job.json or a WAV
    void Update();
    void Draw();
    bool MayClose();                       // no: it asks first, a training is running
    bool WantsToClose() const { return closing; }

private:
    enum class Task { None, Prepare, Check, Train, Stability };

    struct Job
    {
        bool isStatic = false, half = false, lite = false, full = false;
        int epochs = 0, train = 0, mutes = 0, validation = 0;
        std::string name;
        std::vector<std::string> controls;
    };

    struct Point
    {
        int epoch = 0;
        double esr[2] = { -1, -1 };    // Full, Lite; below zero: not trained
    };

    struct Progress
    {
        std::string status, error, device, model;
        int epoch = 0, epochs = 0, completed = 0, skipped = 0;
        double fraction = 0, speed = 0, eta = -1, elapsed = 0;
        bool onHold = false;
        std::vector<Point> history;
    };

    void Open(fs::path path);              // a copy: it may be our own folder, and Home() empties it
    void OpenPair();
    void Home();
    void ReadJob();
    void ReadProgress();
    void Run(Task what, const std::vector<std::string>& args, const fs::path& log);
    void Finished();
    void Prepare(bool force);
    void Check();
    void Train();
    void Pause();
    void StartOver();
    bool Training() const { return task == Task::Train || followed; }

    void DrawHome();
    void DrawOptions();
    void DrawJob();
    void DrawTraining();
    void DrawChart(float height);
    void DrawResult();
    void DrawPopups();

    fs::path folder, input, capture;    // folder: the job. input and capture: a static model, before its job exists
    bool hasJob = false, hasCheckpoint = false;
    bool fromFolder = false;            // bolt new can make the job again: not one made from two WAVs elsewhere
    Job job;
    Progress progress;
    double steadySpeed = 0;             // it/s over the last seconds: bolt starts counting again at every epoch, and short ones make it jump
    int speeds = 0;
    fs::file_time_type progressTime{};
    bool progressFresh = false;         // written by the run in progress, not left by an earlier one

    Task task = Task::None;
    std::unique_ptr<Process> process;
    fs::path log;
    bool followed = false;              // a training started by someone else
    bool pausing = false;

    int epochs = 100, delay = 0;        // delay: samples, only for two WAVs chosen by hand
    bool half = false, fullOnly = false;    // like bolt new
    char name[128] = "";

    std::string message;                // the last error
    std::vector<std::string> notes, problems;
    bool checked = false;
    std::string stability;
    int stable = -1;                    // -1: not tried
    bool askReplace = false, askOver = false, askClose = false, closing = false;
    std::chrono::steady_clock::time_point looked{};
};
}
