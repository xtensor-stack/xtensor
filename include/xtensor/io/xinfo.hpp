/***************************************************************************
 * Copyright (c) Johan Mabille, Sylvain Corlay and Wolf Vollprecht          *
 * Copyright (c) QuantStack                                                 *
 *                                                                          *
 * Distributed under the terms of the BSD 3-Clause License.                 *
 *                                                                          *
 * The full license is in the file LICENSE, distributed with this software. *
 ****************************************************************************/

#ifndef XTENSOR_INFO_HPP
#define XTENSOR_INFO_HPP

#include <string>
#include <string_view>

#include "../core/xlayout.hpp"

namespace xt
{
    // see http://stackoverflow.com/a/20170989
    struct static_string
    {
        template <std::size_t N>
        explicit constexpr static_string(const char (&a)[N]) noexcept
            : data(a)
            , size(N - 1)
        {
        }

        constexpr static_string(const char* a, const std::size_t sz) noexcept
            : data(a)
            , size(sz)
        {
        }

        const char* const data;
        const std::size_t size;
    };

    template <class T>
    constexpr static_string type_name()
    {
#if defined(__clang__) || defined(__GNUC__)
        constexpr std::string_view signature = __PRETTY_FUNCTION__;
        // GCC with -fno-pretty-templates prints type_name<T>() instead of [with T = ...].
        constexpr bool pretty = signature.back() == ']';
        constexpr std::string_view prefix = pretty ? "T = " : "type_name<";
        constexpr auto pos = signature.find(prefix);
        constexpr auto end = signature.rfind(pretty ? ']' : '>');
        static_assert(pos != std::string_view::npos && end != std::string_view::npos);
        constexpr auto start = pos + prefix.size();
        constexpr auto name = signature.substr(start, end - start);
        // GCC separates adjacent closing angle brackets with a space.
        return static_string(name.data(), name.size() - (name.back() == ' ' ? 1 : 0));
#elif defined(_MSC_VER)
        static const static_string p(__FUNCSIG__);
        return static_string(p.data + 47, p.size - 47 - 7);
#endif
    }

    template <class T>
    std::string type_to_string()
    {
        static_string static_name = type_name<T>();
        return std::string(static_name.data, static_name.size);
    }

    template <class T>
    std::string info(const T& t)
    {
        std::string s;
        s += "\nValue type: " + type_to_string<typename T::value_type>();
        s += "\nLayout: ";
        if (t.layout() == layout_type::row_major)
        {
            s += "row_major";
        }
        else if (t.layout() == layout_type::column_major)
        {
            s += "column_major";
        }
        else if (t.layout() == layout_type::dynamic)
        {
            s += "dynamic";
        }
        else
        {
            s += "any";
        }
        s += "\nShape: (";
        bool first = true;
        for (const auto& el : t.shape())
        {
            if (!first)
            {
                s += ", ";
            }
            first = false;
            s += std::to_string(el);
        }
        s += ")\nStrides: (";
        first = true;
        for (const auto& el : t.strides())
        {
            if (!first)
            {
                s += ", ";
            }
            first = false;
            s += std::to_string(el);
        }
        s += ")\nSize: " + std::to_string(t.size()) + "\n";
        return s;
    }
}

#endif
