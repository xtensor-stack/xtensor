/***************************************************************************
 * Copyright (c) Johan Mabille, Sylvain Corlay and Wolf Vollprecht          *
 * Copyright (c) QuantStack                                                 *
 *                                                                          *
 * Distributed under the terms of the BSD 3-Clause License.                 *
 *                                                                          *
 * The full license is in the file LICENSE, distributed with this software. *
 ****************************************************************************/

#include <cstddef>
#include <vector>

#include <benchmark/benchmark.h>

#include "xtensor/containers/xarray.hpp"
#include "xtensor/core/xmath.hpp"
#include "xtensor/reducers/xreducer.hpp"

namespace xt
{
    namespace reducer
    {
        // Small in-cache reductions: four shape extents followed by an axis bitmask.
        template <layout_type L, bool Immediate>
        void partial_reducer(benchmark::State& state)
        {
            const auto extent = [&state](int i)
            {
                return static_cast<std::size_t>(state.range(i));
            };
            const std::vector<std::size_t> shape = {extent(0), extent(1), extent(2), extent(3)};
            auto input = xarray<double, L>::from_shape(shape);
            for (std::size_t i = 0; i < shape[0]; ++i)
            {
                for (std::size_t j = 0; j < shape[1]; ++j)
                {
                    for (std::size_t k = 0; k < shape[2]; ++k)
                    {
                        for (std::size_t l = 0; l < shape[3]; ++l)
                        {
                            input(i, j, k, l) = double((i + 2 * j + 3 * k + 5 * l) % 17) / 17.0;
                        }
                    }
                }
            }
            std::vector<std::size_t> axes;
            for (std::size_t d = 0; d < 4; ++d)
            {
                if (state.range(4) & (1 << d))
                {
                    axes.push_back(d);
                }
            }

            xarray<double, L> output;
            for (auto _ : state)
            {
                if constexpr (Immediate)
                {
                    output = sum(input, axes, evaluation_strategy::immediate);
                }
                else
                {
                    output = sum(input, axes);
                }
                benchmark::DoNotOptimize(output.data());
                benchmark::ClobberMemory();
            }

            const xarray<double, L> expected = sum(input, axes);
            if (output.shape() != expected.shape() || !xt::allclose(output, expected))
            {
                state.SkipWithError("benchmark result mismatch");
            }
        }

        template <class B>
        void partial_reducer_args(B* b)
        {
            b->Args({1, 1, 16, 64, 4})
                ->Args({1, 1, 16, 64, 8})
                ->Args({1, 1, 64, 16, 4})
                ->Args({1, 1, 64, 16, 8})
                ->Args({4, 8, 4, 8, 4})
                ->Args({4, 8, 4, 8, 5})
                ->Args({4, 8, 4, 8, 15});
        }

        BENCHMARK_TEMPLATE(partial_reducer, layout_type::row_major, false)->Apply(partial_reducer_args);
        BENCHMARK_TEMPLATE(partial_reducer, layout_type::row_major, true)->Apply(partial_reducer_args);
        BENCHMARK_TEMPLATE(partial_reducer, layout_type::column_major, false)->Apply(partial_reducer_args);
        BENCHMARK_TEMPLATE(partial_reducer, layout_type::column_major, true)->Apply(partial_reducer_args);
    }
}
