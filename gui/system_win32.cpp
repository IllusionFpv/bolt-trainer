// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
#include "system.h"

#include <stdexcept>

#define NOMINMAX
#include <windows.h>
#include <shlobj.h>
#include <shobjidl.h>

namespace gui
{
namespace
{
std::wstring Wide(const std::string& text, UINT page = CP_UTF8)
{
    const int size = MultiByteToWideChar(page, 0, text.data(), (int)text.size(), nullptr, 0);
    std::wstring wide((size_t)size, L'\0');
    MultiByteToWideChar(page, 0, text.data(), (int)text.size(), wide.data(), size);
    return wide;
}

std::string Narrow(const std::wstring& wide)
{
    const int size = WideCharToMultiByte(CP_UTF8, 0, wide.data(), (int)wide.size(), nullptr, 0, nullptr, nullptr);
    std::string text((size_t)size, '\0');
    WideCharToMultiByte(CP_UTF8, 0, wide.data(), (int)wide.size(), text.data(), size, nullptr, nullptr);
    return text;
}

fs::path ProgramFolder()
{
    std::wstring path(32768, L'\0');
    path.resize(GetModuleFileNameW(nullptr, path.data(), (DWORD)path.size()));
    return fs::path(path).parent_path();
}

// The rules of CommandLineToArgvW: backslashes count only before a quote
std::wstring Quoted(const std::wstring& arg)
{
    std::wstring out = L"\"";
    size_t slashes = 0;
    for (const wchar_t c : arg)
    {
        if (c == L'\\')
        {
            slashes++;
            continue;
        }
        out.append(c == L'"' ? slashes * 2 + 1 : slashes, L'\\');
        slashes = 0;
        out += c;
    }
    out.append(slashes * 2, L'\\');
    return out + L'"';
}

fs::path Pick(const wchar_t* title, bool folder)
{
    IFileOpenDialog* dialog = nullptr;
    if (FAILED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&dialog))))
        return {};
    fs::path picked;
    const COMDLG_FILTERSPEC wav = { L"WAV", L"*.wav" };
    DWORD options = 0;
    dialog->GetOptions(&options);
    dialog->SetOptions(options | FOS_FORCEFILESYSTEM | (folder ? FOS_PICKFOLDERS : 0));
    dialog->SetTitle(title);
    if (!folder)
        dialog->SetFileTypes(1, &wav);
    IShellItem* item = nullptr;
    if (SUCCEEDED(dialog->Show(GetActiveWindow())) && SUCCEEDED(dialog->GetResult(&item)))
    {
        PWSTR name = nullptr;
        if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &name)))
        {
            picked = name;
            CoTaskMemFree(name);
        }
        item->Release();
    }
    dialog->Release();
    return picked;
}
}

std::string Utf8(const fs::path& path) { return Narrow(path.wstring()); }
fs::path FromUtf8(const std::string& text) { return Wide(text); }

struct Process::Handle
{
    HANDLE process = nullptr;
    ~Handle()
    {
        if (process)
            CloseHandle(process);
    }
};

Process::Process(const std::vector<std::string>& args, const fs::path& log) : handle(std::make_unique<Handle>())
{
    const fs::path program = ProgramFolder() / L"bolt.exe";
    if (!fs::exists(program))
        throw std::runtime_error("bolt.exe is not next to this program: keep the two in the same folder");
    std::wstring line = Quoted(program.wstring());
    for (const std::string& arg : args)
    {
        const std::wstring wide = Wide(arg);
        // bolt reads its command line in the code page of Windows: a path that does not fit would become another path
        BOOL lost = FALSE;
        if (GetACP() != CP_UTF8)
            WideCharToMultiByte(CP_ACP, WC_NO_BEST_FIT_CHARS, wide.data(), (int)wide.size(), nullptr, 0, nullptr, &lost);
        if (lost)
            throw std::runtime_error("Bolt cannot open this path, because of some of its letters: move or rename it\n" + arg);
        line += L' ' + Quoted(wide);
    }

    SECURITY_ATTRIBUTES inherit = { sizeof(inherit), nullptr, TRUE };
    const HANDLE out = CreateFileW(log.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, &inherit, CREATE_ALWAYS,
        FILE_ATTRIBUTE_NORMAL, nullptr);
    if (out == INVALID_HANDLE_VALUE)
        throw std::runtime_error("cannot write " + Utf8(log));
    const HANDLE in = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit, OPEN_EXISTING, 0, nullptr);
    STARTUPINFOW start = { sizeof(start) };
    start.dwFlags = STARTF_USESTDHANDLES;
    start.hStdInput = in;
    start.hStdOutput = start.hStdError = out;
    PROCESS_INFORMATION info = {};
    const BOOL ok = CreateProcessW(program.c_str(), line.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &start, &info);
    CloseHandle(in);
    CloseHandle(out);
    if (!ok)
        throw std::runtime_error("bolt.exe does not start");
    CloseHandle(info.hThread);
    handle->process = info.hProcess;
}

Process::~Process() = default;

bool Process::Running()
{
    if (!handle->process)
        return false;
    if (WaitForSingleObject(handle->process, 0) == WAIT_TIMEOUT)
        return true;
    DWORD code = 1;
    GetExitCodeProcess(handle->process, &code);
    exitCode = (int)code;
    CloseHandle(handle->process);
    handle->process = nullptr;
    return false;
}

std::string ReadShared(const fs::path& path)
{
    const HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (file == INVALID_HANDLE_VALUE)
        return {};
    std::string text, block(65536, '\0');
    DWORD read = 0;
    while (ReadFile(file, block.data(), (DWORD)block.size(), &read, nullptr) && read)
        text.append(block, 0, read);
    CloseHandle(file);
    // bolt writes paths as it got them, in the code page of Windows
    if (!text.empty() && !MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), (int)text.size(), nullptr, 0))
        return Narrow(Wide(text, CP_ACP));
    return text;
}

bool JobLocked(const fs::path& job)
{
    // bolt keeps the file open without sharing it
    const HANDLE file = CreateFileW((job / "bolt.lock").c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
        OPEN_EXISTING, 0, nullptr);
    if (file == INVALID_HANDLE_VALUE)
        return GetLastError() == ERROR_SHARING_VIOLATION;
    CloseHandle(file);
    return false;
}

fs::path PickFolder() { return Pick(L"The folder with the captures, or a ParaNAM Trainer project", true); }
fs::path PickWav(const char* title) { return Pick(Wide(title).c_str(), false); }

void ShowInFolder(const fs::path& path)
{
    if (PIDLIST_ABSOLUTE item = ILCreateFromPathW(path.c_str()))
    {
        SHOpenFolderAndSelectItems(item, 0, nullptr, 0);
        ILFree(item);
    }
}

fs::path TemporaryFile(const std::string& name)
{
    return fs::temp_directory_path() / ("bolt-gui-" + std::to_string(GetCurrentProcessId()) + "-" + name);
}
}
