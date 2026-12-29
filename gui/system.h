// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// What bolt-gui asks to the system: running bolt, choosing files, reading files that bolt is writing. The rest of the GUI
// does not know Windows: another system needs its own system_*.cpp and main_*.cpp.
#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace gui
{
namespace fs = std::filesystem;

std::string Utf8(const fs::path& path);
fs::path FromUtf8(const std::string& text);

// A run of bolt, next to this program. It never opens a console, and goes on if the GUI is closed
class Process
{
public:
    // Output and errors go to the log, which is replaced. Throws std::runtime_error if it cannot start
    Process(const std::vector<std::string>& args, const fs::path& log);
    ~Process();
    Process(const Process&) = delete;
    Process& operator=(const Process&) = delete;

    bool Running();
    int ExitCode() const { return exitCode; }

private:
    struct Handle;
    std::unique_ptr<Handle> handle;
    int exitCode = -1;
};

// The whole file, also while another program replaces it; empty if it is not there
std::string ReadShared(const fs::path& path);

// Is a bolt training this job, started by anyone?
bool JobLocked(const fs::path& job);

fs::path PickFolder();                       // empty: cancelled
fs::path PickWav(const char* title);
void ShowInFolder(const fs::path& path);     // opens the file manager with the file selected
fs::path TemporaryFile(const std::string& name);
}
