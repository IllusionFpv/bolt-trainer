// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// The window of bolt-gui on Windows: Win32 and Direct3D 11, which every Windows 10 has. It draws only when something happens
// and four times a second otherwise: the graphics card is for the training.
#include "app.h"

#include <algorithm>
#include <string>

#define NOMINMAX
#include <windows.h>
#include <d3d11.h>
#include <dwmapi.h>
#include <shellapi.h>

#include "imgui.h"
#include "imgui_impl_dx11.h"
#include "imgui_impl_win32.h"

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND window, UINT message, WPARAM w, LPARAM l);

namespace
{
ID3D11Device* device = nullptr;
ID3D11DeviceContext* context = nullptr;
IDXGISwapChain* chain = nullptr;
ID3D11RenderTargetView* target = nullptr;
gui::App* app = nullptr;
float scale = 1;

void MakeTarget()
{
    ID3D11Texture2D* buffer = nullptr;
    if (SUCCEEDED(chain->GetBuffer(0, IID_PPV_ARGS(&buffer))))
    {
        device->CreateRenderTargetView(buffer, nullptr, &target);
        buffer->Release();
    }
}

void FreeTarget()
{
    if (target)
        target->Release();
    target = nullptr;
}

bool MakeDevice(HWND window)
{
    DXGI_SWAP_CHAIN_DESC desc = {};
    desc.BufferCount = 2;
    desc.BufferDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    desc.OutputWindow = window;
    desc.SampleDesc.Count = 1;
    desc.Windowed = TRUE;
    desc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    const D3D_FEATURE_LEVEL levels[] = { D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_10_0 };
    for (const D3D_DRIVER_TYPE type : { D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP })
        if (SUCCEEDED(D3D11CreateDeviceAndSwapChain(nullptr, type, nullptr, 0, levels, 2, D3D11_SDK_VERSION, &desc, &chain, &device, nullptr, &context)))
        {
            MakeTarget();
            return true;
        }
    return false;
}

void Scale(float value)
{
    scale = value;
    ImGuiStyle style;
    gui::Style(style);
    style.ScaleAllSizes(scale);
    style.FontScaleDpi = scale;
    ImGui::GetStyle() = style;
}

LRESULT CALLBACK Procedure(HWND window, UINT message, WPARAM w, LPARAM l)
{
    if (ImGui::GetCurrentContext() && ImGui_ImplWin32_WndProcHandler(window, message, w, l))
        return 1;
    switch (message)
    {
    case WM_SIZE:
        if (chain && w != SIZE_MINIMIZED)
        {
            FreeTarget();
            chain->ResizeBuffers(0, LOWORD(l), HIWORD(l), DXGI_FORMAT_UNKNOWN, 0);
            MakeTarget();
        }
        return 0;
    case WM_GETMINMAXINFO:
        ((MINMAXINFO*)l)->ptMinTrackSize = { (LONG)(720 * scale), (LONG)(520 * scale) };
        return 0;
    case WM_DPICHANGED:
    {
        const RECT& r = *(const RECT*)l;
        Scale(HIWORD(w) / 96.0f);
        SetWindowPos(window, nullptr, r.left, r.top, r.right - r.left, r.bottom - r.top, SWP_NOZORDER | SWP_NOACTIVATE);
        return 0;
    }
    case WM_DROPFILES:
    {
        const HDROP drop = (HDROP)w;
        std::wstring name(DragQueryFileW(drop, 0, nullptr, 0) + 1, L'\0');
        name.resize(DragQueryFileW(drop, 0, name.data(), (UINT)name.size()));
        DragFinish(drop);
        if (app && !name.empty())
            app->Dropped(name);
        return 0;
    }
    case WM_CLOSE:
        if (!app || app->MayClose())
            DestroyWindow(window);
        return 0;
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(window, message, w, l);
}
}

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int show)
{
    (void)CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    ImGui_ImplWin32_EnableDpiAwareness();
    scale = ImGui_ImplWin32_GetDpiScaleForMonitor(MonitorFromPoint({ 0, 0 }, MONITOR_DEFAULTTOPRIMARY));

    WNDCLASSEXW type = { sizeof(type) };
    type.style = CS_CLASSDC;
    type.lpfnWndProc = Procedure;
    type.hInstance = instance;
    type.hCursor = LoadCursor(nullptr, IDC_ARROW);
    type.hIcon = (HICON)LoadImageW(instance, MAKEINTRESOURCEW(1), IMAGE_ICON, GetSystemMetrics(SM_CXICON), GetSystemMetrics(SM_CYICON), 0);
    type.hIconSm = (HICON)LoadImageW(instance, MAKEINTRESOURCEW(1), IMAGE_ICON, GetSystemMetrics(SM_CXSMICON), GetSystemMetrics(SM_CYSMICON), 0);
    type.lpszClassName = L"BoltGui";
    RegisterClassExW(&type);
    const HWND window = CreateWindowW(type.lpszClassName, L"Bolt", WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT, (int)(960 * scale),
        (int)(700 * scale), nullptr, nullptr, instance, nullptr);
    const BOOL dark = TRUE;
    DwmSetWindowAttribute(window, 20 /* DWMWA_USE_IMMERSIVE_DARK_MODE */, &dark, sizeof(dark));
    if (!MakeDevice(window))
    {
        MessageBoxW(window, L"Direct3D 11 does not start", L"Bolt", MB_ICONERROR);
        return 1;
    }
    DragAcceptFiles(window, TRUE);

    ImGui::CreateContext();
    ImGui::GetIO().IniFilename = nullptr;
    wchar_t fonts[MAX_PATH] = {};
    GetWindowsDirectoryW(fonts, MAX_PATH);
    const std::string font = gui::Utf8(std::filesystem::path(fonts) / L"Fonts" / L"segoeui.ttf");
    if (!std::filesystem::exists(gui::FromUtf8(font)) || !ImGui::GetIO().Fonts->AddFontFromFileTTF(font.c_str()))
        ImGui::GetIO().Fonts->AddFontDefault();
    Scale(scale);
    ImGui_ImplWin32_Init(window);
    ImGui_ImplDX11_Init(device, context);

    gui::App application;
    app = &application;
    int count = 0;
    if (PWSTR* args = CommandLineToArgvW(GetCommandLineW(), &count))
    {
        for (int i = 1; i < count; i++)    // a folder, or INPUT.wav CAPTURE.wav
            application.Dropped(args[i]);
        LocalFree(args);
    }
    ShowWindow(window, show);

    int frames = 3;    // after an event some frames more: ImGui answers a click over a few of them
    for (bool open = true; open;)
    {
        if (frames <= 0)
            MsgWaitForMultipleObjects(0, nullptr, FALSE, 250, QS_ALLINPUT);
        MSG message;
        while (PeekMessageW(&message, nullptr, 0, 0, PM_REMOVE))
        {
            TranslateMessage(&message);
            DispatchMessageW(&message);
            open = open && message.message != WM_QUIT;
            frames = 3;
        }
        if (!open)
            break;
        frames = std::max(frames - 1, 0);

        application.Update();    // also when minimized: what bolt says must not wait
        if (IsIconic(window) || !target)
        {
            frames = 0;
            continue;
        }
        ImGui_ImplDX11_NewFrame();
        ImGui_ImplWin32_NewFrame();
        ImGui::NewFrame();
        application.Draw();
        ImGui::Render();
        const ImVec4 back = ImGui::GetStyle().Colors[ImGuiCol_WindowBg];
        const float color[4] = { back.x, back.y, back.z, 1 };
        context->OMSetRenderTargets(1, &target, nullptr);
        context->ClearRenderTargetView(target, color);
        ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());
        chain->Present(1, 0);
        if (application.WantsToClose())
            DestroyWindow(window);
    }

    app = nullptr;
    ImGui_ImplDX11_Shutdown();
    ImGui_ImplWin32_Shutdown();
    ImGui::DestroyContext();
    FreeTarget();
    chain->Release();
    context->Release();
    device->Release();
    CoUninitialize();
    return 0;
}
