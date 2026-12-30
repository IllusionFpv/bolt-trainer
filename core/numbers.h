// SPDX-FileCopyrightText: 2026 IllusionFpv
// SPDX-License-Identifier: GPL-3.0-only
// Text to number, the same whatever the language of the system
#pragma once

#include <charconv>
#include <string>
#include <system_error>

#if defined(__APPLE__)
#include <cerrno>
#include <cstdlib>
#include <xlocale.h>
#endif

namespace pnam
{
// The whole text is a number; plain: without an exponent
inline bool ParseNumber(const std::string& text, double& value, bool plain = false)
{
#if defined(__APPLE__)
    // Apple's library has std::from_chars for decimals only from macOS 26. strtod also takes spaces, "+" and hexadecimal: not here
    if (text.empty() || text[0] == '+' || text.find_first_of(plain ? " \t\r\n\v\fxXeE" : " \t\r\n\v\fxX") != std::string::npos)
        return false;
    static const locale_t c = newlocale(LC_ALL_MASK, "C", nullptr);
    char* end = nullptr;
    errno = 0;
    const double number = strtod_l(text.c_str(), &end, c);
    if (errno == ERANGE || end != text.c_str() + text.size())
        return false;
    value = number;
    return true;
#else
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, plain ? std::chars_format::fixed : std::chars_format::general);
    return error == std::errc() && end == text.data() + text.size();
#endif
}
}
