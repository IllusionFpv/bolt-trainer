// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// macOS: which Vulkan driver trains. There are two, both on top of Metal: KosmicKrisp (Apple processors with macOS 26 or later)
// and MoltenVK (every Mac). The zip has both, with the Vulkan loader, in the folder vulkan/ next to the program. As in ParaNAM
// Trainer (paranam/vulkan_driver.py), KosmicKrisp comes first, and MoltenVK is there if it does not start.
//   BOLT_VULKAN_DRIVER=kosmickrisp|moltenvk    only that one
//   VK_DRIVER_FILES, VK_ICD_FILENAMES or GPUGRAD_VULKAN_LIBRARY    whoever starts Bolt has already chosen: nothing changes
// Without the folder vulkan/ the Vulkan installed on the Mac is used. On other systems this file does nothing.
#pragma once

#if defined(__APPLE__)
#include <sys/sysctl.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "GpuDevice.h"
#endif

namespace pnam
{
#if defined(__APPLE__)
// Darwin 25 is macOS 26
inline bool SupportsKosmicKrisp()
{
#if defined(__arm64__)
    char release[64] = {};
    size_t size = sizeof release - 1;
    return sysctlbyname("kern.osrelease", release, &size, nullptr, 0) == 0 && std::atoi(release) >= 25;
#else
    return false;
#endif
}

// Only one driver is left visible: with both, the same card would be there twice
inline void ChooseMacDriver()
{
    namespace fs = std::filesystem;
    const char* asked = std::getenv("BOLT_VULKAN_DRIVER");
    const std::string choice = asked && *asked ? asked : "auto";
    if (choice != "auto" && choice != "kosmickrisp" && choice != "moltenvk")
        throw std::runtime_error("BOLT_VULKAN_DRIVER must be auto, kosmickrisp or moltenvk");
    for (const char* name : { "VK_DRIVER_FILES", "VK_ICD_FILENAMES", "GPUGRAD_VULKAN_LIBRARY" })
        if (std::getenv(name))
            return;

    const fs::path folder = fs::path(gpugrad::ExecutableFolder()) / "vulkan";
    const fs::path loader = folder / "libvulkan.1.dylib";
    std::vector<fs::path> drivers;
    for (const char* name : { "kosmickrisp", "moltenvk" })
        if (const fs::path file = folder / (std::string(name) + ".json");
            fs::exists(file) && (choice == name || (choice == "auto" && (std::string(name) == "moltenvk" || SupportsKosmicKrisp()))))
            drivers.push_back(file);
    if (drivers.empty() || !fs::exists(loader))
    {
        if (choice != "auto")
            throw std::runtime_error("BOLT_VULKAN_DRIVER=" + choice + ": the driver is not in " + folder.string());
        return;
    }
    setenv("GPUGRAD_VULKAN_LIBRARY", loader.c_str(), 1);
    for (size_t i = 0; i < drivers.size(); i++)
    {
        setenv("VK_DRIVER_FILES", drivers[i].c_str(), 1);
        if (i + 1 == drivers.size())
            return;    // the last one says its own error
        try
        {
            gpugrad::GpuDevice device;
            return;
        }
        catch (const std::exception& e)
        {
            std::fprintf(stderr, "KosmicKrisp does not start (%s): using MoltenVK\n", e.what());
        }
    }
}
#else
inline void ChooseMacDriver() {}
#endif
}
