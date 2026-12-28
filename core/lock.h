// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// One training at a time in a job folder: bolt.lock, held by the system for as long as the process lives. After a crash
// it is free again, even if the file is still there.
#pragma once

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <stdexcept>

#include "job.h"

namespace pnam
{
class JobLock
{
public:
    // Throws if another process is training this job. Where files cannot be locked (some network disks) it goes on without
    explicit JobLock(const fs::path& dir) : path(dir / "bolt.lock")
    {
#ifdef _WIN32
        file = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
        if (file == INVALID_HANDLE_VALUE && GetLastError() == ERROR_SHARING_VIOLATION)
            Busy();
#else
        for (;;)
        {
            file = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
            if (file < 0)
                return;
            if (::flock(file, LOCK_EX | LOCK_NB) != 0)
            {
                const bool busy = errno == EWOULDBLOCK;
                ::close(file);
                file = -1;
                if (busy)
                    Busy();
                return;
            }
            // whoever held it may have deleted the file between our open and our lock: then ours is no longer the one in the folder
            struct stat ours{}, there{};
            if (::fstat(file, &ours) == 0 && ::stat(path.c_str(), &there) == 0 && ours.st_ino == there.st_ino && ours.st_dev == there.st_dev)
                return;
            ::close(file);
        }
#endif
    }

    ~JobLock()
    {
#ifdef _WIN32
        if (file != INVALID_HANDLE_VALUE)
            CloseHandle(file);    // deletes it too
#else
        if (file >= 0)
        {
            ::unlink(path.c_str());
            ::close(file);
        }
#endif
    }

    JobLock(const JobLock&) = delete;
    JobLock& operator=(const JobLock&) = delete;

private:
    [[noreturn]] static void Busy() { throw std::runtime_error("another Bolt is already training this job"); }

    fs::path path;
#ifdef _WIN32
    HANDLE file = INVALID_HANDLE_VALUE;
#else
    int file = -1;
#endif
};
}
