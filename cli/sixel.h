// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// A canvas with indexed colors and its sixel encoding (images in the terminal), for the screen.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace pnam::sixel
{
// The colors: 0 = terminal background, then the fixed ones and three ramps from the background (blue, orange, light)
enum Colour : uint8_t { Back, Dim, Grey, White, Blue, Orange, Yellow, Cyan, Dark, Light, BlueRamp = 10, OrangeRamp = 26, LightRamp = 42,
    CyanRamp = 58, VioletRamp = 74, AmberRamp = 90 };
constexpr int Steps = 16, Colours = 106;

using Palette = std::array<std::array<int, 3>, Colours>;

inline Palette MakePalette(std::array<int, 3> back)
{
    Palette p{};
    const std::array<std::array<int, 3>, 10> fixed = { back, { 55, 55, 62 }, { 125, 125, 135 }, { 232, 232, 236 }, { 40, 150, 255 },
        { 255, 140, 0 }, { 255, 215, 0 }, { 140, 215, 255 }, { 85, 88, 100 }, { 175, 178, 190 } };
    std::copy(fixed.begin(), fixed.end(), p.begin());
    const std::array<std::pair<int, std::array<int, 3>>, 6> ramps = { { { BlueRamp, fixed[Blue] }, { OrangeRamp, fixed[Orange] },
        { LightRamp, fixed[White] }, { CyanRamp, { 80, 225, 235 } }, { VioletRamp, { 170, 130, 255 } }, { AmberRamp, { 255, 184, 77 } } } };
    for (const auto& [first, colour] : ramps)
        for (int i = 0; i < Steps; i++)
            for (int c = 0; c < 3; c++)
                p[first + i][c] = back[c] + (colour[c] - back[c]) * i / (Steps - 1);
    return p;
}

// A color of a ramp, t from 0 (background) to 1
inline uint8_t Ramp(int first, double t)
{
    return (uint8_t)(first + (int)std::lround(std::clamp(t, 0.0, 1.0) * (Steps - 1)));
}

class Canvas
{
public:
    int width, height;
    std::vector<uint8_t> pixels;

    Canvas(int width, int height) : width(width), height(height), pixels((size_t)width * height, Back) {}

    void Set(int x, int y, uint8_t c)
    {
        if (x >= 0 && y >= 0 && x < width && y < height)
            pixels[(size_t)y * width + x] = c;
    }

    void Rect(int x, int y, int w, int h, uint8_t c)
    {
        for (int j = std::max(y, 0); j < std::min(y + h, height); j++)
            for (int i = std::max(x, 0); i < std::min(x + w, width); i++)
                pixels[(size_t)j * width + i] = c;
    }

    void Disc(int cx, int cy, int r, uint8_t c)
    {
        for (int y = -r; y <= r; y++)
            for (int x = -r; x <= r; x++)
                if (x * x + y * y <= r * r + r / 2)
                    Set(cx + x, cy + y, c);
    }

    // dash > 0: dashed (dash on, dash off); phase makes it scroll
    void Line(int x0, int y0, int x1, int y1, uint8_t c, int thick = 1, int dash = 0)
    {
        const int steps = std::max({ std::abs(x1 - x0), std::abs(y1 - y0), 1 });
        for (int i = 0; i <= steps; i++)
        {
            if (dash && (i / dash) % 2)
                continue;
            const int x = x0 + (x1 - x0) * i / steps, y = y0 + (y1 - y0) * i / steps;
            Rect(x - thick / 2, y - thick / 2, thick, thick, c);
        }
    }

    // Soft-edged disc, in one ramp; strength = how bright the center is
    void Dot(double cx, double cy, double r, int ramp, double strength)
    {
        for (int y = (int)(cy - r - 1); y <= (int)(cy + r + 1); y++)
            for (int x = (int)(cx - r - 1); x <= (int)(cx + r + 1); x++)
            {
                const double cover = std::clamp(r + 0.5 - std::hypot(x - cx, y - cy), 0.0, 1.0);
                if (cover > 0.08)
                    Glow(x, y, ramp, strength * cover);
            }
    }

    // Ball: halo, body and a highlight at the top left
    void Ball(double cx, double cy, double r, int ramp, double strength)
    {
        Dot(cx, cy, r * 1.7, ramp, 0.18 * strength);
        Dot(cx, cy, r, ramp, strength);
        Dot(cx - r * 0.3, cy - r * 0.3, r * 0.3, LightRamp, 0.45 + 0.4 * strength);
    }

    // Curve that starts and ends horizontal, about 1.4 thick
    void Curve(double x0, double y0, double x1, double y1, int ramp, double strength)
    {
        const int steps = (int)(std::abs(x1 - x0) + std::abs(y1 - y0)) + 1;
        for (int i = 0; i <= steps; i++)
        {
            double x, y;
            At(x0, y0, x1, y1, (double)i / steps, x, y);
            Dot(x, y, 0.6, ramp, strength);
        }
    }

    static void At(double x0, double y0, double x1, double y1, double t, double& x, double& y)
    {
        const double u = 1 - t, middle = (x0 + x1) / 2;
        x = u * u * u * x0 + 3 * u * u * t * middle + 3 * u * t * t * middle + t * t * t * x1;
        y = u * u * u * y0 + 3 * u * u * t * y0 + 3 * u * t * t * y1 + t * t * t * y1;
    }

    // Small text, 5x7 dots of the given size: only the characters of "Full 0.00123" and "Lite 0.00123"
    static constexpr int TextStep = 6, TextHeight = 7;
    void Text(int x, int y, const std::string& text, int size, uint8_t c)
    {
        static const char* known = "0123456789.FuLite";
        static const uint8_t dots[][TextHeight] = {    // a row per byte, the leftmost dot is 16
            { 14, 17, 19, 21, 25, 17, 14 }, { 4, 12, 4, 4, 4, 4, 14 }, { 14, 17, 1, 2, 4, 8, 31 }, { 31, 2, 4, 2, 1, 17, 14 },
            { 2, 6, 10, 18, 31, 2, 2 }, { 31, 16, 30, 1, 1, 17, 14 }, { 6, 8, 16, 30, 17, 17, 14 }, { 31, 1, 2, 4, 8, 8, 8 },
            { 14, 17, 17, 14, 17, 17, 14 }, { 14, 17, 17, 15, 1, 2, 12 }, { 0, 0, 0, 0, 0, 12, 12 }, { 31, 16, 16, 30, 16, 16, 16 },
            { 0, 0, 17, 17, 17, 19, 13 }, { 16, 16, 16, 16, 16, 16, 31 }, { 4, 0, 12, 4, 4, 4, 14 }, { 8, 8, 28, 8, 8, 9, 6 },
            { 0, 0, 14, 17, 31, 16, 14 } };
        static const uint8_t l[TextHeight] = { 12, 4, 4, 4, 4, 4, 14 };
        for (const char letter : text)
        {
            const char* at = letter ? std::strchr(known, letter) : nullptr;
            if (const uint8_t* rows = letter == 'l' ? l : at ? dots[at - known] : nullptr)
                for (int row = 0; row < TextHeight; row++)
                    for (int dot = 0; dot < 5; dot++)
                        if (rows[row] >> (4 - dot) & 1)
                            Rect(x + dot * size, y + row * size, size, size, c);
            x += TextStep * size;
        }
    }

    // Lights a pixel: within the same ramp the stronger one wins
    void Glow(int x, int y, int ramp, double strength)
    {
        if (x < 0 || y < 0 || x >= width || y >= height)
            return;
        uint8_t& pixel = pixels[(size_t)y * width + x];
        const uint8_t colour = Ramp(ramp, strength);
        if (colour == ramp)
            return;
        if (pixel >= ramp && pixel < ramp + Steps)
            pixel = std::max(pixel, colour);
        else if (pixel == Back || strength > 0.35)
            pixel = colour;
    }

    std::string Encode(const Palette& palette) const
    {
        std::string out = "\x1bP0;1;0q\"1;1;" + std::to_string(width) + ";" + std::to_string(height);
        bool used[Colours] = {};
        for (uint8_t p : pixels)
            used[p] = true;
        for (int c = 0; c < Colours; c++)
            if (used[c])
            {
                out += "#" + std::to_string(c) + ";2";
                for (int v : palette[c])
                    out += ";" + std::to_string((v * 100 + 127) / 255);
            }

        // one band of 6 rows at a time, one color after the other
        std::vector<uint8_t> masks((size_t)Colours * width);
        for (int top = 0; top < height; top += 6)
        {
            bool present[Colours] = {};
            std::fill(masks.begin(), masks.end(), (uint8_t)0);
            for (int bit = 0; bit < 6 && top + bit < height; bit++)
                for (int x = 0; x < width; x++)
                {
                    const uint8_t c = pixels[(size_t)(top + bit) * width + x];
                    present[c] = true;
                    masks[(size_t)c * width + x] |= (uint8_t)(1 << bit);
                }
            for (int c = 0; c < Colours; c++)
            {
                if (!present[c])
                    continue;
                out += "#" + std::to_string(c);
                for (int x = 0; x < width;)
                {
                    const uint8_t mask = masks[(size_t)c * width + x];
                    int run = 1;
                    while (x + run < width && masks[(size_t)c * width + x + run] == mask)
                        run++;
                    if (run > 3)
                        out += "!" + std::to_string(run) + (char)(63 + mask);
                    else
                        out.append(run, (char)(63 + mask));
                    x += run;
                }
                out += '$';
            }
            out += '-';
        }
        return out + "\x1b\\";
    }
};
}
