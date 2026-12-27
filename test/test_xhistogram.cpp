/***************************************************************************
 * Copyright (c) Johan Mabille, Sylvain Corlay and Wolf Vollprecht          *
 * Copyright (c) QuantStack                                                 *
 *                                                                          *
 * Distributed under the terms of the BSD 3-Clause License.                 *
 *                                                                          *
 * The full license is in the file LICENSE, distributed with this software. *
 ****************************************************************************/

#include <complex>
#include <limits>

// For some obscure reason xtensor.hpp need to be included first for Windows' Clangcl
#include "xtensor/containers/xtensor.hpp"
//
#include "xtensor/generators/xrandom.hpp"
#include "xtensor/misc/xhistogram.hpp"

#include "test_common_macros.hpp"

namespace xt
{
    TEST(xhistogram, histogram)
    {
        xt::xtensor<double, 1> data = {1., 1., 2., 2.};

        {
            xt::xtensor<double, 1> count = xt::histogram(data, std::size_t(2));

            EXPECT_EQ(count.size(), std::size_t(2));
            EXPECT_EQ(count(0), 2.);
            EXPECT_EQ(count(1), 2.);
        }

        {
            xt::xtensor<double, 1> count = xt::histogram(
                data,
                xt::histogram_bin_edges(data, std::size_t(2), xt::histogram_algorithm::uniform)
            );

            EXPECT_EQ(count.size(), std::size_t(2));
            EXPECT_EQ(count(0), 2.);
            EXPECT_EQ(count(1), 2.);
        }

        {
            xt::xtensor<double, 1> count = xt::histogram(data, size_t(2), 0.5, 1.5);

            EXPECT_EQ(count.size(), std::size_t(2));
            EXPECT_EQ(count(0), 0.);
            EXPECT_EQ(count(1), 2.);
        }

        {
            // test specifying return type as well
            auto count = xt::histogram<float>(data, size_t(2), xt::xtensor<double, 1>({1., 2., 1., 1.}), 0.5, 1.5);

            EXPECT_EQ(count.size(), std::size_t(2));
            EXPECT_EQ(count(0), 0.f);
            EXPECT_EQ(count(1), 3.f);
            bool is_same_type = std::is_same<decltype(count)::value_type, float>::value;
            EXPECT_TRUE(is_same_type);
        }

        {
            // test input being a container other than xtensor
            xt::xarray<double> arr = {1., 1., 2., 2.};
            xt::xtensor<double, 1> count = xt::histogram(arr, std::size_t(2));

            EXPECT_EQ(count.size(), std::size_t(2));
            EXPECT_EQ(count(0), 2.);
            EXPECT_EQ(count(1), 2.);
        }
    }

    TEST(xhistogram, histogram_density)
    {
        xt::xtensor<double, 1> data = {-2., 0., 0.5, 1., 3., 4.};
        xt::xtensor<double, 1> weights = {10., 1., 2., 3., 6., 20.};
        xt::xtensor<double, 1> edges = {0., 1., 3.};

        // The bins have weights 3 and 9, and widths 1 and 2.
        auto weighted = xt::histogram(data, edges, weights, true);
        EXPECT_EQ(weighted(0), 0.25);
        EXPECT_EQ(weighted(1), 0.375);

        // Only four samples fall in the requested range, including the right endpoint.
        auto uniform = xt::histogram(data, std::size_t(3), 0., 3., true);
        EXPECT_EQ(uniform(0), 0.5);
        EXPECT_EQ(uniform(1), 0.25);
        EXPECT_EQ(uniform(2), 0.25);

        auto empty = xt::histogram(data, std::size_t(2), 5., 7., true);
        EXPECT_EQ(empty(0), 0.);
        EXPECT_EQ(empty(1), 0.);
    }

    TEST(xhistogram, bincount)
    {
        xtensor<int, 1> data = {1, 2, 3, 1, 1, 1, 1, 2, 3, 2, 3, 3, 3, 3};
        xtensor<int, 1> weights = xt::ones<int>(data.shape()) * 3;
        xtensor<int, 1> expc = {0, 5, 3, 6};
        auto bc = bincount(data);
        EXPECT_EQ(bc, expc);

        auto bc2 = bincount(data, weights);
        EXPECT_EQ(bc2, expc * 3);

        auto bc3 = bincount(data, 10);
        EXPECT_EQ(bc3.size(), std::size_t(10));
        EXPECT_EQ(bc3(3), expc(3));
    }

    TEST(xhistogram, digitize)
    {
        xt::xtensor<size_t, 1> bin_edges = {0, 10, 20, 30};
        xt::xtensor<size_t, 1> data = {1, 12, 2, 21, 11, 10};
        xt::xtensor<size_t, 1> res_left = {1, 2, 1, 3, 2, 2};
        xt::xtensor<size_t, 1> res_right = {1, 2, 1, 3, 2, 1};
        EXPECT_EQ(xt::digitize(data, bin_edges), res_left);
        EXPECT_EQ(xt::digitize(data, bin_edges, false), res_left);
        EXPECT_EQ(xt::digitize(data, bin_edges, true), res_right);
    }

    TEST(xhistogram, bin_items_1)
    {
        xt::xtensor<size_t, 1> a = xt::bin_items(11, xt::xtensor<double, 1>{0.9, 0.0, 0.0, 0.1});
        xt::xtensor<size_t, 1> b = {9, 0, 0, 2};
        EXPECT_EQ(a, b);
    }

    TEST(xhistogram, bin_items_2)
    {
        xt::xtensor<size_t, 1> a = xt::bin_items(11, xt::xtensor<double, 1>{0.25, 0.25, 0.25, 0.25});
        xt::xtensor<size_t, 1> b = {3, 3, 3, 2};
        EXPECT_EQ(a, b);
    }
}
