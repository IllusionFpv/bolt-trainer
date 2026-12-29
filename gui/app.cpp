// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
#include "app.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>

#include "imgui.h"
#include "json.hpp"

namespace gui
{
namespace
{
using Json = nlohmann::json;

// Full blue, Lite orange: never red against green
constexpr ImU32 Colors[2] = { IM_COL32(86, 160, 240, 255), IM_COL32(245, 165, 60, 255) };
constexpr const char* Names[2] = { "Full", "Lite" };
const ImVec4 Warning = { 0.96f, 0.65f, 0.24f, 1 }, Good = { 0.40f, 0.68f, 0.97f, 1 };

Json Parse(const std::string& text)
{
    Json value = Json::parse(text, nullptr, false);
    return value.is_object() ? value : Json::object();
}

const Json& At(const Json& object, const char* key)
{
    static const Json nothing;
    const auto found = object.is_object() ? object.find(key) : object.end();
    return object.is_object() && found != object.end() ? *found : nothing;
}

double Number(const Json& object, const char* key, double otherwise = 0)
{
    const Json& value = At(object, key);
    return value.is_number() ? value.get<double>() : otherwise;
}

std::string Text(const Json& object, const char* key)
{
    const Json& value = At(object, key);
    return value.is_string() ? value.get<std::string>() : std::string();
}

bool Flag(const Json& object, const char* key)
{
    const Json& value = At(object, key);
    return value.is_boolean() && value.get<bool>();
}

std::vector<std::string> Lines(const std::string& text)
{
    std::vector<std::string> lines;
    std::istringstream in(text);
    for (std::string line; std::getline(in, line);)
    {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' '))
            line.pop_back();
        line.erase(0, line.find_first_not_of(' '));
        if (!line.empty())
            lines.push_back(line);
    }
    return lines;
}

// What went wrong, from the output of bolt: from "error:" on, or the last lines
std::string Error(const std::string& output)
{
    if (const size_t at = output.rfind("error: "); at != std::string::npos)
        return output.substr(at + 7);
    const std::vector<std::string> lines = Lines(output);
    std::string text;
    for (size_t i = lines.size() > 4 ? lines.size() - 4 : 0; i < lines.size(); i++)
        text += lines[i] + "\n";
    return text.empty() ? "bolt closed without saying why" : text;
}

std::string Duration(double seconds)
{
    char text[32];
    const int s = (int)std::max(0.0, seconds);
    if (s >= 3600)
        std::snprintf(text, sizeof(text), "%d h %02d min", s / 3600, s / 60 % 60);
    else if (s >= 60)
        std::snprintf(text, sizeof(text), "%d min %02d s", s / 60, s % 60);
    else
        std::snprintf(text, sizeof(text), "%d s", s);
    return text;
}

// The folder itself, or the only one inside it with something to train: projects are often zipped with a folder around
fs::path WithProject(const fs::path& folder)
{
    const auto has = [](const fs::path& place)
        {
            std::error_code error;
            return fs::exists(place / "job.json", error) || fs::exists(place / "capture_project.json", error) || fs::exists(place / "input.wav", error);
        };
    if (has(folder))
        return folder;
    fs::path found;
    std::error_code error;
    for (fs::directory_iterator at(folder, error), end; !error && at != end; at.increment(error))
        if (std::error_code ignored; at->is_directory(ignored) && has(at->path()))
        {
            if (!found.empty())    // more than one: it is not for us to choose
                return folder;
            found = at->path();
        }
    return found.empty() ? folder : found;
}

float Em(float n) { return ImGui::GetFontSize() * n; }

bool BigButton(const char* label) { return ImGui::Button(label, ImVec2(Em(11), Em(2.2f))); }

void Title(const char* text)
{
    ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 1.35f);
    ImGui::TextUnformatted(text);
    ImGui::PopFont();
}

void Colored(const ImVec4& color, const std::string& text)
{
    ImGui::PushStyleColor(ImGuiCol_Text, color);
    ImGui::TextWrapped("%s", text.c_str());
    ImGui::PopStyleColor();
}
}

void Style(ImGuiStyle& style)
{
    ImGui::StyleColorsDark(&style);
    style.FontSizeBase = 17;
    style.WindowPadding = { 20, 16 };
    style.FramePadding = { 10, 5 };
    style.ItemSpacing = { 10, 9 };
    style.FrameRounding = 5;
    style.PopupRounding = 6;
    style.WindowBorderSize = 0;
    ImVec4* c = style.Colors;
    c[ImGuiCol_WindowBg] = { 0.085f, 0.09f, 0.11f, 1 };
    c[ImGuiCol_PopupBg] = { 0.13f, 0.14f, 0.17f, 1 };
    c[ImGuiCol_FrameBg] = { 0.16f, 0.17f, 0.21f, 1 };
    c[ImGuiCol_FrameBgHovered] = { 0.20f, 0.22f, 0.27f, 1 };
    c[ImGuiCol_Button] = { 0.17f, 0.30f, 0.47f, 1 };
    c[ImGuiCol_ButtonHovered] = { 0.22f, 0.39f, 0.60f, 1 };
    c[ImGuiCol_ButtonActive] = { 0.26f, 0.46f, 0.70f, 1 };
    c[ImGuiCol_PlotHistogram] = { 0.34f, 0.63f, 0.94f, 1 };
    c[ImGuiCol_ModalWindowDimBg] = { 0, 0, 0, 0.55f };
    c[ImGuiCol_TextDisabled] = { 0.62f, 0.65f, 0.71f, 1 };
}

// ---- What is open

void App::Home()
{
    if (task != Task::None)
        return;
    *this = App();
}

void App::Dropped(const fs::path& path)
{
    if (task != Task::None)    // one thing at a time
    {
        message = "Bolt is still working on this job: drop it again when it has finished";
        return;
    }
    std::error_code error;
    std::string extension = Utf8(path.extension());
    std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    if (extension == ".wav" && fs::is_regular_file(path, error))
    {
        const fs::path first = folder.empty() && capture.empty() ? input : fs::path();
        Home();
        (first.empty() ? input : capture) = path;
        if (!first.empty())
            input = first, OpenPair();
    }
    else if (fs::is_directory(path, error))
        Open(WithProject(path));
    else if (path.filename() == "job.json" || path.filename() == "capture_project.json")
        Open(path.parent_path());
    else
        message = "Not a folder, a job.json, a ParaNAM Trainer project or a WAV: " + Utf8(path);
}

void App::Open(fs::path path)
{
    Home();
    folder = fs::absolute(path);
    if (folder.filename().empty())    // "folder\"
        folder = folder.parent_path();
    ReadJob();
    ReadProgress();
    if (hasJob && !followed)
        Check();
}

// The job of a pair goes where bolt train INPUT.wav CAPTURE.wav puts it. If it is already there, that is the one to open
void App::OpenPair()
{
    const fs::path place = capture.parent_path() / capture.stem();
    if (fs::exists(place / "job.json"))
        Open(place);
}

void App::ReadJob()
{
    std::error_code error;
    hasJob = !folder.empty() && fs::exists(folder / "job.json", error);
    hasCheckpoint = !folder.empty() && fs::exists(folder / "checkpoint.bin", error);
    if (!hasJob)
        return;
    const Json json = Parse(ReadShared(folder / "job.json"));
    const std::string wavs = Text(At(json, "data"), "folder");    // elsewhere: a training put aside by StartOver()
    fromFolder = (wavs.empty() || wavs == ".") && (Text(At(json, "model"), "type") != "a2" || fs::exists(folder / "capture_project.json", error) || fs::exists(folder / "input.wav", error));
    const Json &model = At(json, "model"), &data = At(json, "data"), &training = At(json, "training");
    job = Job();
    job.isStatic = Text(model, "type") == "a2";
    for (const Json& width : At(model, "widths"))
    {
        job.full = job.full || width == "full";
        job.lite = job.lite || width == "lite";
    }
    for (const Json& control : At(json, "controls"))
    {
        char range[64] = "";
        if (Text(control, "type") == "switch")
            std::snprintf(range, sizeof(range), "  switch, %zu positions", At(control, "positions").size());
        else
            std::snprintf(range, sizeof(range), "  %g to %g", Number(control, "min"), Number(control, "max"));
        job.controls.push_back(Text(control, "name") + range);
    }
    for (const Json& row : At(data, "train"))
        job.mutes += Flag(row, "mute");
    job.train = (int)At(data, "train").size();
    job.validation = (int)At(data, "validation").size();
    job.epochs = (int)Number(training, "epochs");
    job.half = Flag(training, "half_precision");
    job.name = Text(At(json, "metadata"), "name");
    epochs = job.epochs;
}

void App::ReadProgress()
{
    std::error_code error;
    const fs::path path = folder / "progress.json";
    const fs::file_time_type time = fs::last_write_time(path, error);
    if (folder.empty() || error || time == progressTime)
        return;
    const Json json = Parse(ReadShared(path));
    if (json.empty())    // caught while it was being replaced: at the next round
        return;
    progressFresh = progressTime != fs::file_time_type{} || task != Task::Train;
    progressTime = time;
    progress = Progress();
    progress.status = Text(json, "status");
    progress.error = Text(json, "error");
    progress.device = Text(json, "device_name");
    progress.model = Text(json, "export");
    progress.epoch = (int)Number(json, "epoch");
    progress.epochs = (int)Number(json, "epochs");
    progress.completed = (int)Number(json, "completed_epoch");
    progress.skipped = (int)Number(json, "skipped_steps");
    progress.fraction = Number(json, "batch_fraction");
    progress.speed = Number(json, "iterations_per_second");
    progress.eta = Number(json, "eta", -1);
    if (Training() && progressFresh && progress.speed > 0)
    {
        steadySpeed += (progress.speed - steadySpeed) * std::max(0.08, 1.0 / ++speeds);
        if (progress.eta >= 0)
            progress.eta = (progress.epochs - progress.epoch + 1 - progress.fraction) * Number(json, "train_batches") / steadySpeed;
        progress.speed = steadySpeed;
    }
    progress.elapsed = Number(json, "elapsed");
    progress.onHold = Flag(json, "on_hold");
    for (const Json& row : At(json, "esr_history"))
        progress.history.push_back({ (int)Number(row, "epoch"), { Number(row, "full", -1), Number(row, "lite", -1) } });
    if (!Training() && progress.epochs > epochs)    // it had been told to go further than the job says
        epochs = progress.epochs;
}

// ---- Running bolt

void App::Run(Task what, const std::vector<std::string>& args, const fs::path& output)
{
    message.clear();
    try
    {
        log = output;
        process = std::make_unique<Process>(args, output);
        task = what;
    }
    catch (const std::exception& e)
    {
        message = e.what();
    }
}

void App::Prepare(bool force)
{
    std::vector<std::string> args = { "new", Utf8(folder), "--epochs", std::to_string(epochs) };
    if (half)
        args.push_back("--16bit");
    if (fullOnly)
        args.push_back("--full-only");
    if (name[0])
        args.insert(args.end(), { "--name", name });
    if (force)
        args.push_back("--force");
    notes.clear();
    Run(Task::Prepare, args, TemporaryFile("new.log"));
}

void App::Check()
{
    checked = false;
    problems.clear();
    Run(Task::Check, { "check", Utf8(folder), "--json" }, TemporaryFile("check.log"));
}

void App::Train()
{
    std::vector<std::string> args = { "train" };
    if (hasJob)
        args.insert(args.end(), { Utf8(folder), "--epochs", std::to_string(epochs) });
    else
    {
        folder = capture.parent_path() / capture.stem();
        args.insert(args.end(), { Utf8(input), Utf8(capture), "--epochs", std::to_string(epochs) });
        if (half)
            args.push_back("--16bit");
        if (fullOnly)
            args.push_back("--full-only");
        if (name[0])
            args.insert(args.end(), { "--name", name });
        if (delay)
            args.insert(args.end(), { "--delay", std::to_string(delay) });
    }
    stability.clear();
    stable = -1;
    pausing = false;
    progressFresh = false;
    steadySpeed = speeds = 0;
    std::error_code error;
    Run(Task::Train, args, fs::is_directory(folder, error) ? folder / "bolt-gui.log" : TemporaryFile("train.log"));
    if (task != Task::Train && !hasJob)
        folder.clear();
}

void App::Pause()
{
    const fs::path path = folder / "command.json", part = folder / "command.json.part";
    std::ofstream(part, std::ios::binary) << "{\"action\": \"pause\"}";
    std::error_code error;
    fs::rename(part, path, error);
    if (error)
        message = "Cannot write in the folder of the job: " + error.message();
    else
        pausing = true;
}

// The next training begins from nothing. What there was is not deleted: it goes in a folder of its own, with the job it came from
void App::StartOver()
{
    message.clear();
    if (JobLocked(folder))
    {
        message = "This job is being trained by another program";
        return;
    }
    std::error_code error;
    fs::path place;
    for (int i = 1; place.empty() || fs::exists(place, error); i++)
        place = folder / ("previous-" + std::to_string(i));
    fs::create_directory(place, error);
    if (!error)
    {
        // the same job one folder further in: opened from there, it still finds its WAVs
        nlohmann::ordered_json old = nlohmann::ordered_json::parse(ReadShared(folder / "job.json"), nullptr, false);
        if (old.is_object() && old.contains("data") && old["data"].is_object())
        {
            const auto data = old["data"].find("folder");
            const std::string wavs = data != old["data"].end() && data->is_string() ? data->get<std::string>() : ".";
            if (!FromUtf8(wavs).is_absolute())
                old["data"]["folder"] = wavs == "." ? ".." : "../" + wavs;
        }
        std::ofstream(place / "job.json", std::ios::binary) << old.dump(1, ' ', false, Json::error_handler_t::replace) << "\n";
    }
    for (const char* file : { "checkpoint.bin", "progress.json", "model.nam", "model.pnam", "bolt-gui.log" })
        if (std::error_code ignored; !error && fs::exists(folder / file, ignored))
            fs::rename(folder / file, place / file, error);
    const std::string kept = Utf8(place.filename()), problem = error ? error.message() : "";
    const int asked = epochs;
    Open(folder);
    epochs = asked;
    if (problem.empty())
        notes = { "The training of before is in the folder " + kept + ". Train starts from nothing" };
    else
        message = "Not everything could be moved to " + kept + ": " + problem;
}

void App::Finished()
{
    const Task done = task;
    const int code = process->ExitCode();
    const std::string output = ReadShared(log);
    process.reset();
    task = Task::None;
    std::error_code error;
    if (done != Task::Train || log.parent_path() != folder)    // the log of a training stays in its folder
        fs::remove(log, error);

    if (done == Task::Prepare)
    {
        if (code)
            message = Error(output);
        else
        {
            notes = Lines(output);
            std::erase_if(notes, [](const std::string& line) { return line.starts_with("To train it") || line.starts_with("32-bit training"); });
            ReadJob();
            Check();
        }
    }
    else if (done == Task::Check)
    {
        const Json json = Parse(output);
        checked = Flag(json, "ok");
        for (const Json& problem : At(json, "problems"))
            if (problem.is_string())
                problems.push_back(problem.get<std::string>());
        if (!checked && problems.empty())
            problems.push_back(Error(output));
    }
    else if (done == Task::Train)
    {
        pausing = false;
        ReadProgress();
        const int asked = epochs;
        ReadJob();
        epochs = asked;
        if (code)
        {
            message = Error(output);
            if (!hasJob)    // the pair did not become a job: back to the two files
                folder.clear();
        }
        else
            checked = true;
    }
    else if (done == Task::Stability)
    {
        const fs::path report = TemporaryFile("stability.json");
        const Json json = Parse(ReadShared(report));
        fs::remove(report, error);
        if (code || !At(json, "stable").is_boolean())
            message = Error(output);
        else
        {
            stable = Flag(json, "stable");
            char text[160];
            std::snprintf(text, sizeof(text), stable ? "Stable: the highest output on loud and unusual signals is %.2f"
                : "! Unstable: on loud or unusual signals the output reaches %.2f (it should stay below 2)", Number(json, "peak", NAN));
            stability = text;
        }
    }
}

void App::Update()
{
    const auto now = std::chrono::steady_clock::now();
    if (now - looked < std::chrono::milliseconds(200))
        return;
    looked = now;
    if (process && !process->Running())
        Finished();
    if (task == Task::Train)
    {
        if (!hasJob)
        {
            ReadJob();    // bolt has just written it, from the two WAVs
            if (progress.epochs)
                epochs = progress.epochs;
        }
        ReadProgress();
    }
    else if (hasJob)
    {
        const bool was = followed;
        followed = task == Task::None && JobLocked(folder);
        if (followed || was)
            ReadProgress();
        if (was && !followed)
            pausing = false, ReadJob(), epochs = std::max(epochs, progress.epochs);
    }
}

bool App::MayClose()
{
    if (task != Task::Train)
        return true;
    askClose = true;
    return false;
}

// ---- Drawing

void App::Draw()
{
    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(viewport->WorkPos);
    ImGui::SetNextWindowSize(viewport->WorkSize);
    ImGui::Begin("Bolt", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings);

    if (folder.empty() && capture.empty())
        DrawHome();
    else
    {
        ImGui::BeginDisabled(task != Task::None);
        if (ImGui::Button("< Back"))
            Home();
        ImGui::EndDisabled();
        if (!folder.empty() || !capture.empty())
        {
            const fs::path& shown = folder.empty() ? capture : folder;
            ImGui::SameLine();
            Title((job.name.empty() || !hasJob ? Utf8(shown.filename()) : job.name).c_str());
            ImGui::TextDisabled("%s", Utf8(shown).c_str());
            ImGui::Separator();
        }
        if (Training())
            DrawTraining();
        else if (hasJob)
            DrawJob();
        else if (!folder.empty() || !capture.empty())
            DrawOptions();
    }
    if (!message.empty())
    {
        ImGui::Spacing();
        Colored(Warning, "! " + message);
    }
    DrawPopups();
    ImGui::End();
}

void App::DrawHome()
{
    Title("Bolt");
    ImGui::TextWrapped("From the captures of a pedal or an amp to a NAM model. You can also drop here a folder, a ParaNAM Trainer project or the WAVs.");
    ImGui::Dummy({ 0, Em(0.6f) });

    ImGui::SeparatorText("A model with knobs (.pnam)");
    if (ImGui::Button("Open a folder...", { Em(14), Em(2.2f) }))
        if (const fs::path picked = PickFolder(); !picked.empty())
        {
            Open(WithProject(picked));
            return;
        }
    ImGui::TextDisabled("A ParaNAM Trainer project, or input.wav and the captures named after their knobs:");
    ImGui::TextDisabled("drive-0_tone-5.wav, drive-4.5_tone-7.wav... A job already made, too: with or without knobs.");
    ImGui::Dummy({ 0, Em(0.6f) });

    ImGui::SeparatorText("A model of one capture (.nam)");
    fs::path* files[2] = { &input, &capture };
    const char* labels[2] = { "Input...", "Capture..." };
    const char* titles[2] = { "The signal played through the device", "The recording of the device" };
    for (int i = 0; i < 2; i++)
    {
        if (ImGui::Button(labels[i], { Em(7), 0 }))
            if (const fs::path picked = PickWav(titles[i]); !picked.empty())
            {
                message.clear();
                *files[i] = picked;
                if (!input.empty() && !capture.empty())
                    OpenPair();
            }
        ImGui::SameLine();
        ImGui::TextDisabled("%s", files[i]->empty() ? titles[i] : Utf8(*files[i]).c_str());
        if (input.empty() && !capture.empty())    // the input comes first: without it there is nothing to show yet
            ImGui::SetItemTooltip("Choose the input too");
    }
}

// Before the job exists: the few choices that matter. The rest of the recipe is in job.json
void App::DrawOptions()
{
    const bool pair = !capture.empty();
    ImGui::BeginDisabled(task != Task::None);
    if (pair)
    {
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Input:");
        ImGui::SameLine();
        if (ImGui::Button(input.empty() ? "Choose the input..." : Utf8(input.filename()).c_str()))
            if (const fs::path picked = PickWav("The signal played through the device"); !picked.empty())
                input = picked;
    }
    else
        ImGui::TextWrapped("There is no job here yet. Bolt looks for the knobs, sets some captures aside for the validation and writes job.json.");

    ImGui::SeparatorText("Settings");
    const float column = Em(8);
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Name");
    ImGui::SameLine(column);
    ImGui::SetNextItemWidth(Em(18));
    ImGui::InputTextWithHint("##name", "of the model (optional)", name, sizeof(name));
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Epochs");
    ImGui::SameLine(column);
    ImGui::SetNextItemWidth(Em(8));
    if (ImGui::InputInt("##epochs", &epochs, 10, 100))
        epochs = std::clamp(epochs, 1, 100000);
    if (pair)
    {
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Delay");
        ImGui::SameLine(column);
        ImGui::SetNextItemWidth(Em(8));
        if (ImGui::InputInt("##delay", &delay, 1, 100))
            delay = std::clamp(delay, -1000000, 1000000);
        ImGui::SameLine();
        ImGui::TextDisabled("samples: how late the capture is. 0 if they are already aligned");
    }
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Networks");
    ImGui::SameLine(column);
    if (ImGui::RadioButton("Full + Lite", !fullOnly))
        fullOnly = false;
    ImGui::SameLine();
    if (ImGui::RadioButton("Full only", fullOnly))
        fullOnly = true;
    ImGui::SameLine();
    ImGui::TextDisabled("Lite is lighter to play, and less precise");
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Precision");
    ImGui::SameLine(column);
    ImGui::Checkbox("16-bit", &half);
    ImGui::SameLine();
    ImGui::TextDisabled("usually faster");
    ImGui::Spacing();
    if (pair)
    {
        ImGui::BeginDisabled(input.empty());
        if (BigButton("Train"))
            Train();
        ImGui::EndDisabled();
    }
    else if (BigButton("Prepare the job"))
        Prepare(false);
    ImGui::EndDisabled();
    if (task == Task::Prepare)
        ImGui::SameLine(), ImGui::TextDisabled("listening to the captures...");
}

void App::DrawJob()
{
    std::string networks = job.full && job.lite ? "Full + Lite" : job.full ? "Full only" : "Lite only";
    if (job.isStatic)
        ImGui::Text("One capture, no knobs  |  %s  |  %s", networks.c_str(), job.half ? "16-bit" : "32-bit");
    else
    {
        ImGui::Text("%d captures (%d silent), %d for the validation  |  %s  |  %s", job.train, job.mutes, job.validation, networks.c_str(),
            job.half ? "16-bit" : "32-bit");
        std::string controls;
        for (const std::string& control : job.controls)
            controls += (controls.empty() ? "" : "   |   ") + control;
        ImGui::TextWrapped("%s", controls.c_str());
    }
    if (!notes.empty() && ImGui::CollapsingHeader("What Bolt found", ImGuiTreeNodeFlags_DefaultOpen))
    {
        ImGui::BeginChild("notes", { 0, std::min(Em(9), (float)notes.size() * ImGui::GetTextLineHeightWithSpacing() + Em(1)) });
        for (const std::string& note : notes)
            ImGui::TextWrapped("%s", note.c_str());
        ImGui::EndChild();
    }

    if (task == Task::Check)
        ImGui::TextDisabled("Checking...");
    else if (!problems.empty())
    {
        Colored(Warning, "! It cannot be trained:");
        for (const std::string& problem : problems)
            ImGui::Bullet(), ImGui::TextWrapped("%s", problem.c_str());
    }

    const bool trained = !progress.history.empty();
    if (trained)
        DrawResult();

    ImGui::SeparatorText(hasCheckpoint ? "Go on" : "Train");
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Epochs in all");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(Em(8));
    if (ImGui::InputInt("##epochs", &epochs, 10, 100))
        epochs = std::clamp(epochs, 1, 100000);
    const bool enough = hasCheckpoint && progress.completed >= epochs;
    if (enough)
        ImGui::SameLine(), ImGui::TextDisabled("already done: raise them to train longer");
    ImGui::BeginDisabled(task != Task::None || !checked || enough);
    if (BigButton(hasCheckpoint ? "Resume" : "Train"))
        Train();
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(task != Task::None);
    if (ImGui::Button("Check again", { 0, Em(2.2f) }))
        ReadJob(), Check();
    if (fromFolder && !hasCheckpoint)    // with a checkpoint another job could not go on from it
    {
        ImGui::SameLine();
        if (ImGui::Button("Other settings...", { 0, Em(2.2f) }))
            askReplace = true, half = job.half, fullOnly = !job.lite;
    }
    if (hasCheckpoint)
    {
        ImGui::SameLine();
        if (ImGui::Button("Start over...", { 0, Em(2.2f) }))
            askOver = true;
    }
    ImGui::SameLine();
    if (ImGui::Button("Open the folder", { 0, Em(2.2f) }))
        ShowInFolder(folder / "job.json");
    ImGui::EndDisabled();
}

void App::DrawResult()
{
    const Point& last = progress.history.back();
    const std::string status = progress.status == "completed" ? "Finished" : progress.status == "failed" ? "! Failed"
        : progress.status == "running" ? "! Interrupted" : "Paused";
    ImGui::Text("%s after epoch %d, %s of training", status.c_str(), last.epoch, Duration(progress.elapsed).c_str());
    if (progress.status == "failed" && !progress.error.empty() && message.empty())
        Colored(Warning, progress.error);
    DrawChart(std::max(Em(9), ImGui::GetContentRegionAvail().y - Em(10.5f)));

    const fs::path model = folder / (job.isStatic ? "model.nam" : "model.pnam");
    std::error_code error;
    if (!fs::exists(model, error))
        return;
    if (ImGui::Button("Show the model"))
        ShowInFolder(model);
    ImGui::SameLine();
    ImGui::BeginDisabled(task != Task::None);
    if (ImGui::Button("Is it stable?"))
    {
        stability.clear();
        stable = -1;
        Run(Task::Stability, { "stability", Utf8(model), "--json", Utf8(TemporaryFile("stability.json")) }, TemporaryFile("stability.log"));
    }
    ImGui::EndDisabled();
    ImGui::SetItemTooltip("Tries loud and unusual signals, on the processor: it can take a minute");
    if (task == Task::Stability)
        ImGui::SameLine(), ImGui::TextDisabled("trying loud and unusual signals...");
    else if (stable >= 0)
        ImGui::SameLine(), Colored(stable ? Good : Warning, stability);
}

void App::DrawTraining()
{
    if (!progressFresh)
    {
        ImGui::Spacing();
        ImGui::TextUnformatted("Loading the captures...");
        return;
    }
    const double done = progress.epochs ? std::clamp((progress.epoch - 1 + progress.fraction) / progress.epochs, 0.0, 1.0) : 0;
    char text[96];
    std::snprintf(text, sizeof(text), "epoch %d of %d", progress.epoch, progress.epochs);
    ImGui::ProgressBar((float)done, { -FLT_MIN, Em(1.6f) }, text);
    std::string line = progress.device;
    if (progress.speed > 0)
        std::snprintf(text, sizeof(text), "   |   %.0f it/s", progress.speed), line += text;
    line += "   |   " + Duration(progress.elapsed) + " so far";
    if (progress.eta >= 0)
        line += ", " + Duration(progress.eta) + " left";
    ImGui::TextUnformatted(line.c_str());
    if (progress.onHold)
        Colored(Warning, "On hold, from the terminal where it was started");
    if (progress.skipped)
        std::snprintf(text, sizeof(text), "! %d steps skipped: their gradient was not finite", progress.skipped), Colored(Warning, text);

    DrawChart(std::max(Em(9), ImGui::GetContentRegionAvail().y - Em(message.empty() ? 3.4f : 6)));

    ImGui::BeginDisabled(pausing);
    if (BigButton(pausing ? "Pausing..." : "Pause"))
        Pause();
    ImGui::EndDisabled();
    ImGui::SetItemTooltip("Stops at once: the epoch in progress will be done again. Resume when you want, also after closing Bolt");
    ImGui::SameLine();
    if (ImGui::Button("Open the folder", { 0, Em(2.2f) }))
        ShowInFolder(folder / "job.json");
}

// The ESR of every epoch, on a logarithmic scale: lower is better
void App::DrawChart(float height)
{
    const std::vector<Point>& points = progress.history;
    int best[2] = { -1, -1 };
    for (size_t i = 0; i < points.size(); i++)
        for (int side = 0; side < 2; side++)
            if (const double esr = points[i].esr[side]; esr > 0 && std::isfinite(esr))
            {
                if (best[side] < 0 || esr < points[(size_t)best[side]].esr[side])
                    best[side] = (int)i;
            }

    // the legend, with the best of each
    ImDrawList* draw = ImGui::GetWindowDrawList();
    const auto mark = [&](ImVec2 at, int side, float size)
        {
            draw->AddCircleFilled(at, size, Colors[side]);
        };
    ImGui::TextDisabled("ESR, lower is better");
    for (int side = 0; side < 2; side++)
        if (best[side] >= 0)
        {
            ImGui::SameLine(0, Em(1.6f));
            const ImVec2 at = ImGui::GetCursorScreenPos();
            mark({ at.x + Em(0.4f), at.y + ImGui::GetTextLineHeight() / 2 }, side, Em(0.28f));
            ImGui::Dummy({ Em(0.9f), ImGui::GetTextLineHeight() });
            ImGui::SameLine(0, 0);
            ImGui::Text("%s: best %.5f, epoch %d", Names[side], points[(size_t)best[side]].esr[side], points[(size_t)best[side]].epoch);
        }

    const ImVec2 size(ImGui::GetContentRegionAvail().x, std::max(height - ImGui::GetTextLineHeightWithSpacing(), Em(5)));
    const ImVec2 corner = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton("chart", size);
    draw->AddRectFilled(corner, { corner.x + size.x, corner.y + size.y }, IM_COL32(16, 17, 21, 255), Em(0.3f));
    if (best[0] < 0 && best[1] < 0)
    {
        draw->AddText({ corner.x + Em(1), corner.y + Em(1) }, ImGui::GetColorU32(ImGuiCol_TextDisabled), "The curve starts at the end of the first epoch");
        return;
    }
    const float left = corner.x + Em(4), right = corner.x + size.x - Em(1), top = corner.y + Em(0.7f), bottom = corner.y + size.y - Em(1.7f);
    constexpr int from = -4, to = 0;    // ESR from 0.0001 to 1, always: the curves of two jobs can be compared at a glance
    const int first = points.front().epoch, lastEpoch = std::max({ points.back().epoch, Training() ? progress.epochs : 0, first + 1 });
    const auto x = [&](int epoch) { return left + (right - left) * (float)(epoch - first) / (float)(lastEpoch - first); };
    const auto y = [&](double esr) { return bottom - (bottom - top) * (float)((std::clamp(std::log10(esr), (double)from, (double)to) - from) / (to - from)); };

    const ImU32 grid = IM_COL32(255, 255, 255, 26), gray = ImGui::GetColorU32(ImGuiCol_TextDisabled);
    const bool roomy = (bottom - top) / (to - from) > Em(4);    // else only the powers of ten
    for (int decade = from; decade <= to; decade++)
        for (const int digit : { 1, 2, 5 })
        {
            if (digit > 1 && (!roomy || decade == to))
                break;
            const double value = digit * std::pow(10.0, decade);
            const float at = y(value);
            char label[32];
            std::snprintf(label, sizeof(label), "%.*f", -decade, value);
            draw->AddLine({ left, at }, { right, at }, grid);
            draw->AddText({ left - ImGui::CalcTextSize(label).x - Em(0.4f), at - ImGui::GetFontSize() / 2 }, gray, label);
        }
    for (int i = 0; i <= 4; i++)
    {
        const int epoch = first + (lastEpoch - first) * i / 4;
        const std::string label = std::to_string(epoch);
        const float width = ImGui::CalcTextSize(label.c_str()).x;
        draw->AddText({ std::min(x(epoch) - width / 2, right - width), bottom + Em(0.3f) }, gray, label.c_str());
        if (epoch == lastEpoch)
            break;
    }

    draw->PushClipRect(corner, { corner.x + size.x, corner.y + size.y }, true);
    for (int side = 1; side >= 0; side--)
    {
        ImVec2 before;
        bool any = false;
        for (const Point& point : points)
        {
            const double esr = point.esr[side];
            if (!(esr > 0) || !std::isfinite(esr))
                continue;
            const ImVec2 at(x(point.epoch), y(esr));
            if (any)
                draw->AddLine(before, at, Colors[side], Em(0.11f));
            before = at;
            any = true;
        }
        if (best[side] >= 0)
            mark({ x(points[(size_t)best[side]].epoch), y(points[(size_t)best[side]].esr[side]) }, side, Em(0.28f));
    }
    draw->PopClipRect();

    if (const ImVec2 mouse = ImGui::GetMousePos(); ImGui::IsItemHovered() && mouse.x >= left && mouse.x <= right)
    {
        const Point& near = *std::min_element(points.begin(), points.end(),
            [&](const Point& a, const Point& b) { return std::abs(x(a.epoch) - mouse.x) < std::abs(x(b.epoch) - mouse.x); });
        draw->AddLine({ x(near.epoch), top }, { x(near.epoch), bottom }, IM_COL32(255, 255, 255, 70));
        ImGui::BeginTooltip();
        ImGui::Text("Epoch %d", near.epoch);
        for (int side = 0; side < 2; side++)
            if (near.esr[side] >= 0)
                ImGui::Text("%s  %.5f", Names[side], near.esr[side]);
        ImGui::EndTooltip();
    }
}

void App::DrawPopups()
{
    if (askReplace)
        ImGui::OpenPopup("Other settings"), askReplace = false;
    if (askOver)
        ImGui::OpenPopup("Start over"), askOver = false;
    if (askClose)
        ImGui::OpenPopup("A training is running"), askClose = false;
    const ImVec2 center = ImGui::GetMainViewport()->GetCenter();
    ImGui::SetNextWindowPos(center, ImGuiCond_Appearing, { 0.5f, 0.5f });
    if (ImGui::BeginPopupModal("Other settings", nullptr, ImGuiWindowFlags_AlwaysAutoResize))
    {
        ImGui::TextUnformatted("The job is made again from the captures.\nWhat was changed by hand in job.json is lost.");
        ImGui::SetNextItemWidth(Em(8));
        if (ImGui::InputInt("Epochs", &epochs, 10, 100))
            epochs = std::clamp(epochs, 1, 100000);
        ImGui::Checkbox("16-bit", &half);
        ImGui::Checkbox("Full only", &fullOnly);
        if (ImGui::Button("Make it again"))
            Prepare(true), ImGui::CloseCurrentPopup();
        ImGui::SameLine();
        if (ImGui::Button("Cancel"))
            ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
    ImGui::SetNextWindowPos(center, ImGuiCond_Appearing, { 0.5f, 0.5f });
    bool over = false, again = false;
    if (ImGui::BeginPopupModal("Start over", nullptr, ImGuiWindowFlags_AlwaysAutoResize))
    {
        ImGui::TextUnformatted("The next training will begin from nothing.\nThe model and the training of now are kept, in a folder inside this one.");
        if (ImGui::Button("Same settings"))
            over = true, ImGui::CloseCurrentPopup();
        if (fromFolder)
        {
            ImGui::SameLine();
            if (ImGui::Button("Read the captures again..."))
                over = again = true, ImGui::CloseCurrentPopup();
            ImGui::SetItemTooltip("If they changed, or to choose other settings");
        }
        ImGui::SameLine();
        if (ImGui::Button("Cancel"))
            ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
    if (over)
    {
        StartOver();
        if (again && message.empty())
            askReplace = true, half = job.half, fullOnly = !job.lite;
    }
    ImGui::SetNextWindowPos(center, ImGuiCond_Appearing, { 0.5f, 0.5f });
    if (ImGui::BeginPopupModal("A training is running", nullptr, ImGuiWindowFlags_AlwaysAutoResize))
    {
        ImGui::TextUnformatted("It can go on without this window: open the same folder again to follow it.");
        if (ImGui::Button("Close, keep training"))
            closing = true;
        ImGui::SameLine();
        if (ImGui::Button("Pause and close"))
            Pause(), closing = pausing;
        ImGui::SameLine();
        if (ImGui::Button("Cancel"))
            ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
}
}
