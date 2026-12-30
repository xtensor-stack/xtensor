/***************************************************************************
 * Copyright (c) Johan Mabille, Sylvain Corlay and Wolf Vollprecht          *
 * Copyright (c) QuantStack                                                 *
 *                                                                          *
 * Distributed under the terms of the BSD 3-Clause License.                 *
 *                                                                          *
 * The full license is in the file LICENSE, distributed with this software. *
 ****************************************************************************/

#include <benchmark/benchmark.h>

#include "xtensor/containers/xtensor.hpp"
#include "xtensor/core/xmath.hpp"
#include "xtensor/generators/xbuilder.hpp"

namespace xt
{
    namespace
    {
        // The operands are equal and positive, so that no reduction can stop early.
        template <class F>
        void predicate(benchmark::State& state, F f)
        {
            const xtensor<double, 2> a = ones<double>({256, 256});
            const auto b = a;
            for (auto _ : state)
            {
                bool res = f(a, b);
                benchmark::DoNotOptimize(res);
                benchmark::ClobberMemory();
            }
        }

        BENCHMARK_CAPTURE(
            predicate,
            all,
            [](const auto& a, const auto&)
            {
                return xt::all(a > 0.);
            }
        );
        BENCHMARK_CAPTURE(
            predicate,
            any,
            [](const auto& a, const auto& b)
            {
                return xt::any(a < b - 1.);
            }
        );
        BENCHMARK_CAPTURE(
            predicate,
            equal,
            [](const auto& a, const auto& b)
            {
                return a == b;
            }
        );
        BENCHMARK_CAPTURE(
            predicate,
            allclose,
            [](const auto& a, const auto& b)
            {
                return xt::allclose(a, b);
            }
        );
    }
}
