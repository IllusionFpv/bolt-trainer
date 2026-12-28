// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// The sounds of the screen: a new best ESR, the end of the training, and the riff of the pedal that turns on. Off unless the user turns them on. They are WAVs next to
// the program (resources/sound_*.wav). Without them, or without a way to play them, there is just no sound.
#pragma once

#include <filesystem>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <mmsystem.h>
#pragma comment(lib, "winmm")
#else
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
extern char** environ;
#endif

namespace pnam
{
// Where the WAVs are: the folder of the program, set by main
inline std::filesystem::path& SoundFolder()
{
    static std::filesystem::path folder;
    return folder;
}

// Starts a sound and returns at once
inline void PlaySoundFile(const char* name)
{
    const std::filesystem::path file = SoundFolder() / name;
    std::error_code error;
    if (!std::filesystem::exists(file, error))
        return;
#ifdef _WIN32
    PlaySoundW(file.c_str(), nullptr, SND_FILENAME | SND_ASYNC | SND_NODEFAULT);
#else
    static pid_t playing = 0;
    if (playing > 0)
        waitpid(playing, nullptr, WNOHANG);
    playing = 0;
    posix_spawn_file_actions_t quiet;
    posix_spawn_file_actions_init(&quiet);
    posix_spawn_file_actions_addopen(&quiet, 0, "/dev/null", O_RDONLY, 0);
    posix_spawn_file_actions_addopen(&quiet, 1, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_addopen(&quiet, 2, "/dev/null", O_WRONLY, 0);
    std::string path = file.string();
    for (const char* player : { "paplay", "pw-play", "aplay", "afplay" })    // the first that is installed
    {
        char* const arguments[] = { const_cast<char*>(player), path.data(), nullptr };
        if (posix_spawnp(&playing, player, &quiet, nullptr, arguments, environ) == 0)
            break;
        playing = 0;
    }
    posix_spawn_file_actions_destroy(&quiet);
#endif
}
}
