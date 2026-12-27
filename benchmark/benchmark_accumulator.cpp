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
#include "xtensor/reducers/xaccumulator.hpp"

namespace xt
{
    namespace accumulator
    {
        inline xtensor<double, 2> data()
        {
            auto a = xtensor<double, 2>::from_shape({256, 256});
            for (std::size_t i = 0; i < a.size(); ++i)
            {
                a.data()[i] = static_cast<double>((i * 7919) % 1009) / 1009.;
            }
            return a;
        }

        void accumulator_cumsum_flat(benchmark::State& state)
        {
            const auto a = data();
            for (auto _ : state)
            {
                auto res = xt::cumsum(a);
                benchmark::DoNotOptimize(res.data());
            }
        }

        template <layout_type L>
        void accumulator_cumsum_axis(benchmark::State& state)
        {
            const xtensor<double, 2, L> a = data();
            const auto axis = static_cast<std::ptrdiff_t>(state.range(0));
            for (auto _ : state)
            {
                auto res = xt::cumsum(a, axis);
                benchmark::DoNotOptimize(res.data());
            }
        }

        void accumulator_cumprod_axis(benchmark::State& state)
        {
            const auto a = data();
            for (auto _ : state)
            {
                auto res = xt::cumprod(a, 1);
                benchmark::DoNotOptimize(res.data());
            }
        }

        BENCHMARK(accumulator_cumsum_flat);
        BENCHMARK_TEMPLATE(accumulator_cumsum_axis, layout_type::row_major)->Arg(0)->Arg(1);
        BENCHMARK_TEMPLATE(accumulator_cumsum_axis, layout_type::column_major)->Arg(0)->Arg(1);
        BENCHMARK(accumulator_cumprod_axis);
    }
}
