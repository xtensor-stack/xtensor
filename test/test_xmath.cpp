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

#include "xtensor/containers/xadapt.hpp"
#include "xtensor/containers/xarray.hpp"
#include "xtensor/containers/xscalar.hpp"
#include "xtensor/core/xmath.hpp"
#include "xtensor/generators/xrandom.hpp"
#include "xtensor/optional/xoptional_assembly.hpp"
#include "xtensor/views/xview.hpp"

#include "test_common_macros.hpp"

namespace xt
{
    using std::size_t;
    using shape_type = dynamic_shape<size_t>;

    /********************
     * Basic operations *
     ********************/

    TEST(xmath, logical_reduction_axes)
    {
        xarray<int> a = {{0, 0, 0}, {-1, 0, 2}};
        static_assert(std::is_same_v<decltype(xt::any(a)), bool>);
        static_assert(std::is_same_v<decltype(xt::all(a)), bool>);
        auto rows = xt::any(a, -1);
        static_assert(std::is_same_v<typename decltype(rows)::value_type, bool>);
        EXPECT_EQ(rows.shape(), (shape_type{2}));
        EXPECT_FALSE(rows(0));
        EXPECT_TRUE(rows(1));
        EXPECT_TRUE(xt::any(a, {0, 1})());
        EXPECT_FALSE(xt::all(a, {0, 1})());

        std::vector<int> axes = {0};
        auto kept = xt::all(a + 1, axes, xt::keep_dims | xt::evaluation_strategy::immediate);
        EXPECT_EQ(kept.shape(), (shape_type{1, 3}));
        EXPECT_FALSE(kept(0, 0));
        EXPECT_TRUE(kept(0, 1));
        EXPECT_TRUE(kept(0, 2));

        xarray<int> mixed = {{{0, 0}, {1, 2}}, {{0, 3}, {-1, 4}}};
        auto columns = xt::all(mixed, {0, 2});
        EXPECT_EQ(columns.shape(), (shape_type{2}));
        EXPECT_FALSE(columns(0));
        EXPECT_TRUE(columns(1));

        std::vector<int> no_axes;
        auto elementwise = xt::any(a, no_axes, xt::evaluation_strategy::immediate);
        EXPECT_EQ(elementwise.shape(), a.shape());
        EXPECT_FALSE(elementwise(0, 1));
        EXPECT_TRUE(elementwise(1, 0));

        const xarray<int> empty = xarray<int>::from_shape({2, 0});
        auto none = xt::any(empty, 1);
        auto every = xt::all(empty, 1);
        EXPECT_FALSE(none(0));
        EXPECT_FALSE(none(1));
        EXPECT_TRUE(every(0));
        EXPECT_TRUE(every(1));

        auto empty_rows = xarray<int>::from_shape({0, 3});
        auto by_column = xt::any(empty_rows, 0, xt::evaluation_strategy::immediate);
        auto every_column = xt::all(empty_rows, 0, xt::evaluation_strategy::immediate);
        EXPECT_EQ(by_column.shape(), (shape_type{3}));
        EXPECT_FALSE(xt::any(by_column));
        EXPECT_EQ(every_column.shape(), (shape_type{3}));
        EXPECT_TRUE(xt::all(every_column));
        EXPECT_EQ(xt::any(empty_rows, 1, xt::evaluation_strategy::immediate).size(), 0u);
        EXPECT_EQ(xt::all(empty_rows, 1, xt::evaluation_strategy::immediate).size(), 0u);
        auto seeded = xt::sum(empty_rows, 0, xt::initial(7) | xt::evaluation_strategy::immediate);
        EXPECT_TRUE(xt::all(xt::equal(seeded, 7)));
    }

    TEST(xmath, abs)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, -4.5);
        EXPECT_EQ(abs(a)(0, 0), std::abs(a(0, 0)));

        // check SIMD type deduction
        xarray<double> res = xt::abs(a);

        xarray<std::complex<double>> b(shape, std::complex<double>(1.2, 2.3));
        EXPECT_EQ(abs(b)(0, 0), std::abs(b(0, 0)));

        // check SIMD type deduction
        xarray<double> res2 = xt::abs(b);

        auto f = abs(b);
        using assign_traits = xassign_traits<xarray<double>, decltype(f)>;

#if XTENSOR_USE_XSIMD
        EXPECT_TRUE(assign_traits::simd_linear_assign());
#else
        EXPECT_FALSE(assign_traits::simd_linear_assign());
#endif
    }

    TEST(xmath, fabs)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 4.5);
        EXPECT_EQ(fabs(a)(0, 0), std::fabs(a(0, 0)));
    }

    TEST(xmath, fmod)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 4.5);
        xarray<double> b(shape, 1.3);
        EXPECT_EQ(fmod(a, b)(0, 0), std::fmod(a(0, 0), b(0, 0)));

        double sb = 1.2;
        EXPECT_EQ(fmod(a, sb)(0, 0), std::fmod(a(0, 0), sb));

        double sa = 4.6;
        EXPECT_EQ(fmod(sa, b)(0, 0), std::fmod(sa, b(0, 0)));
    }

    TEST(xmath, remainder)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 4.5);
        xarray<double> b(shape, 1.3);
        EXPECT_EQ(remainder(a, b)(0, 0), std::remainder(a(0, 0), b(0, 0)));

        double sb = 1.2;
        EXPECT_EQ(remainder(a, sb)(0, 0), std::remainder(a(0, 0), sb));

        double sa = 4.6;
        EXPECT_EQ(remainder(sa, b)(0, 0), std::remainder(sa, b(0, 0)));
    }

    TEST(xmath, fma)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 4.5);
        xarray<double> b(shape, 1.3);
        xarray<double> c(shape, 2.6);
        EXPECT_EQ(xt::fma(a, b, c)(0, 0), std::fma(a(0, 0), b(0, 0), c(0, 0)));

        double sb = 1.2;
        EXPECT_EQ(xt::fma(a, sb, c)(0, 0), std::fma(a(0, 0), sb, c(0, 0)));

        double sa = 4.6;
        EXPECT_EQ(xt::fma(sa, b, c)(0, 0), std::fma(sa, b(0, 0), c(0, 0)));

        EXPECT_EQ(xt::fma(sa, sb, c)(0, 0), std::fma(sa, sb, c(0, 0)));
    }

    TEST(xmath, fmax)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 4.5);
        xarray<double> b(shape, 1.3);
        EXPECT_EQ(fmax(a, b)(0, 0), std::fmax(a(0, 0), b(0, 0)));

        double sb = 1.2;
        EXPECT_EQ(fmax(a, sb)(0, 0), std::fmax(a(0, 0), sb));

        double sa = 4.6;
        EXPECT_EQ(fmax(sa, b)(0, 0), std::fmax(sa, b(0, 0)));
    }

    TEST(xmath, fmin)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 4.5);
        xarray<double> b(shape, 1.3);
        EXPECT_EQ(fmin(a, b)(0, 0), std::fmin(a(0, 0), b(0, 0)));

        double sb = 1.2;
        EXPECT_EQ(fmin(a, sb)(0, 0), std::fmin(a(0, 0), sb));

        double sa = 4.6;
        EXPECT_EQ(fmin(sa, b)(0, 0), std::fmin(sa, b(0, 0)));
    }

    TEST(xmath, fdim)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 4.5);
        xarray<double> b(shape, 1.3);
        EXPECT_EQ(fdim(a, b)(0, 0), std::fdim(a(0, 0), b(0, 0)));

        double sb = 1.2;
        EXPECT_EQ(fdim(a, sb)(0, 0), std::fdim(a(0, 0), sb));

        double sa = 4.6;
        EXPECT_EQ(fdim(sa, b)(0, 0), std::fdim(sa, b(0, 0)));
    }

    // clip is evaluated with SIMD batches unless an operand is boolean: compare assigned results
    // of minimum, maximum and clip with element access, for narrow, boolean and mixed operand types.
    template <class A, class B>
    void check_min_max_clip()
    {
        constexpr std::size_t n = 67;
        auto a = xt::xtensor<A, 1>::from_shape({n});
        auto b = xt::xtensor<B, 1>::from_shape({n});
        for (std::size_t i = 0; i < n; ++i)
        {
            a(i) = static_cast<A>(i * 7 % 11);
            b(i) = static_cast<B>(i * 5 % 13);
        }
        const auto lo = static_cast<A>(2);
        const auto hi = static_cast<A>(8);

        const auto mx = xt::eval(xt::maximum(a, b));
        const auto mn = xt::eval(xt::minimum(a, b));
        const auto cl = xt::eval(xt::clip(a, lo, hi));
        for (std::size_t i = 0; i < n; ++i)
        {
            EXPECT_EQ(mx(i), xt::maximum(a, b)(i));
            EXPECT_EQ(mn(i), xt::minimum(a, b)(i));
            EXPECT_EQ(cl(i), xt::clip(a, lo, hi)(i));
        }
    }

    TEST(xmath, min_max_clip_types)
    {
        const xt::xtensor<int, 1> v = xt::arange<int>(-5, 40);
        const auto mask_clip = xt::eval(xt::clip(v > 3, 0, 1));
        const auto wide_clip = xt::eval(xt::clip(v, 0.5, 20.5));
        for (std::size_t i = 0; i < v.size(); ++i)
        {
            EXPECT_EQ(mask_clip(i), v(i) > 3 ? 1 : 0);
            EXPECT_EQ(wide_clip(i), std::min(std::max(static_cast<double>(v(i)), 0.5), 20.5));
        }
        check_min_max_clip<bool, bool>();
        check_min_max_clip<char, char>();
        check_min_max_clip<signed char, signed char>();
        check_min_max_clip<unsigned char, unsigned char>();
        check_min_max_clip<short, short>();
        check_min_max_clip<unsigned short, unsigned short>();
        check_min_max_clip<int, int>();
        check_min_max_clip<unsigned int, unsigned int>();
        check_min_max_clip<long long, long long>();
        check_min_max_clip<unsigned long long, unsigned long long>();
        check_min_max_clip<float, float>();
        check_min_max_clip<double, double>();
        check_min_max_clip<int, double>();
        check_min_max_clip<double, int>();
        check_min_max_clip<float, double>();
    }

    TEST(xmath, amin_amax)
    {
        xarray<double> a{-10.0};
        EXPECT_EQ(amin(a)[0], -10.0);
        EXPECT_EQ(amax(a)[0], -10.0);

        xarray<double> b{-10.0, -20.0};
        EXPECT_EQ(amin(b)[0], -20.0);
        EXPECT_EQ(amax(b)[0], -10.0);

        xarray<double> c{-10.0, +20.0};
        EXPECT_EQ(amin(c)[0], -10.0);
        EXPECT_EQ(amax(c)[0], +20.0);

        xarray<double> d{+10.0, +20.0};
        EXPECT_EQ(amin(d)[0], +10.0);
        EXPECT_EQ(amax(d)[0], +20.0);

        xarray<double> e{+10.0};
        EXPECT_EQ(amin(e)[0], +10.0);
        EXPECT_EQ(amax(e)[0], +10.0);
    }

    TEST(xmath, minimum)
    {
        using opt_type = xoptional_assembly<xarray<double>, xarray<bool>>;
        auto missing_value = xtl::missing<double>();

        xarray<double> a = {1, 2, 3, 4, 5, 6};
        xarray<double> b = {6, 5, 4, 3, 2, 1};
        opt_type opt_a = {1, missing_value, 3, 4, 5, missing_value};
        opt_type opt_b = {6, 5, 4, 3, missing_value, 1};

        xarray<double> res = {1, 2, 3, 3, 2, 1};
        EXPECT_EQ(res, minimum(a, b));

        opt_type res1 = {1, missing_value, 3, 3, 2, missing_value};
        EXPECT_EQ(res1, minimum(opt_a, b));

        opt_type res2 = {1, missing_value, 3, 3, missing_value, missing_value};
        EXPECT_EQ(res2, minimum(opt_a, opt_b));
    }

    TEST(xmath, maximum)
    {
        using opt_type = xoptional_assembly<xarray<double>, xarray<bool>>;
        auto missing_value = xtl::missing<double>();

        xarray<double> a = {1, 2, 3, 4, 5, 6};
        xarray<double> b = {6, 5, 4, 3, 2, 1};
        opt_type opt_a = {1, missing_value, 3, 4, 5, missing_value};
        opt_type opt_b = {6, 5, 4, 3, missing_value, 1};

        xarray<double> res = {6, 5, 4, 4, 5, 6};
        EXPECT_EQ(res, maximum(a, b));

        opt_type res1 = {6, missing_value, 4, 4, 5, missing_value};
        EXPECT_EQ(res1, maximum(opt_a, b));

        opt_type res2 = {6, missing_value, 4, 4, missing_value, missing_value};
        EXPECT_EQ(res2, maximum(opt_a, opt_b));
    }

    TEST(xmath, clip)
    {
        using opt_type = xoptional_assembly<xarray<double>, xarray<bool>>;
        auto missing_value = xtl::missing<double>();

        xarray<double> a = {1, 2, 3, 4, 5, 6};
        opt_type opt_a = {1, missing_value, 3, 4, 5, missing_value};

        xarray<double> res = {2, 2, 3, 4, 4, 4};
        EXPECT_EQ(res, clip(a, 2.0, 4.0));

        opt_type res1 = {2, missing_value, 3, 4, 4, missing_value};
        EXPECT_EQ(res1, clip(opt_a, 2.0, 4.0));
    }

    TEST(xmath, clip_amin_greater_than_amax)
    {
        // NumPy-compatible behavior: when a_min > a_max, all values
        // are set to a_max (the hi bound).
        const xarray<int> arr = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
        const xarray<int> expected = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
        EXPECT_EQ(expected, clip(arr, 8, 1));
    }

    TEST(xmath, sign)
    {
        shape_type shape = {3, 2};
        xarray<float> a(shape, 1);
        a(0, 1) = -1;
        a(1, 1) = 0;
        a(2, 1) = -0;

        auto signs = sign(a);
        EXPECT_EQ(1.f, signs(0, 0));
        EXPECT_EQ(-1.f, signs(0, 1));
        EXPECT_EQ(0.f, signs(1, 1));
        EXPECT_EQ(0.f, signs(2, 1));

        xarray<unsigned int> b(shape, 1);
        b(1, 1) = static_cast<unsigned int>(-1);
        b(2, 1) = 0;

        auto signs_b = sign(b);
        EXPECT_EQ(1u, signs_b(0, 0));
        // sign from overflow
        EXPECT_EQ(1u, signs_b(1, 1));
        EXPECT_EQ(0u, signs_b(2, 1));

        xarray<double> c(shape, 1);
        c(0, 0) = std::numeric_limits<double>::infinity();
        c(0, 1) = -std::numeric_limits<double>::infinity();
        c(1, 0) = std::numeric_limits<double>::quiet_NaN();
        c(1, 1) = -std::numeric_limits<double>::quiet_NaN();

        auto signs_c = sign(c);
        EXPECT_EQ(1, signs_c(0, 0));
        EXPECT_EQ(-1, signs_c(0, 1));
        EXPECT_TRUE(std::isnan(signs_c(1, 0)));
        EXPECT_TRUE(std::isnan(signs_c(1, 1)));

        using ctype = std::complex<double>;
        xarray<ctype> d(shape, ctype(3, 2));
        d(0, 0) = ctype(1, 1);
        d(0, 1) = ctype(-1, 1);
        d(1, 0) = ctype(0, -1);
        d(1, 1) = ctype(-0, 1);

        auto signs_d = sign(d);
        EXPECT_EQ(ctype(1, 0), signs_d(0, 0));
        EXPECT_EQ(ctype(-1, 0), signs_d(0, 1));
        EXPECT_EQ(ctype(-1, 0), signs_d(1, 0));
        EXPECT_EQ(ctype(1, 0), signs_d(1, 1));
    }

    TEST(xmath, isnan)
    {
        xarray<double> arr{
            {1.0, std::numeric_limits<double>::quiet_NaN()},
            {std::numeric_limits<double>::quiet_NaN(), 0.0}
        };
        xarray<bool> expected{{false, true}, {true, false}};
        EXPECT_TRUE(all(equal(expected, xt::isnan(arr))));
    }

    TEST(xmath, deg2rad)
    {
        xarray<double> arr{-180, -135, -90, -45, 0, 45, 90, 135, 180};
        xarray<double>
            expected{-3.141593, -2.356194, -1.570796, -0.785398, 0., 0.785398, 1.570796, 2.356194, 3.141593};
        EXPECT_TRUE(all(isclose(expected, xt::deg2rad(arr))));
    }

    TEST(xmath, radians)
    {
        xarray<double> arr{-180, -135, -90, -45, 0, 45, 90, 135, 180};
        xarray<double>
            expected{-3.141593, -2.356194, -1.570796, -0.785398, 0., 0.785398, 1.570796, 2.356194, 3.141593};
        EXPECT_TRUE(all(isclose(expected, xt::radians(arr))));
    }

    TEST(xmath, rad2deg)
    {
        xarray<double> arr{-3.141593, -2.356194, -1.570796, -0.785398, 0., 0.785398, 1.570796, 2.356194, 3.141593};
        xarray<double> expected{-180, -135, -90, -45, 0, 45, 90, 135, 180};
        EXPECT_TRUE(all(isclose(expected, xt::rad2deg(arr))));
    }

    TEST(xmath, degrees)
    {
        xarray<double> arr{-3.141593, -2.356194, -1.570796, -0.785398, 0., 0.785398, 1.570796, 2.356194, 3.141593};
        xarray<double> expected{-180, -135, -90, -45, 0, 45, 90, 135, 180};
        EXPECT_TRUE(all(isclose(expected, xt::degrees(arr))));
    }

    /*************************
     * Exponential functions *
     *************************/

    TEST(xmath, assign_traits)
    {
        using array_type = xarray<double>;
        array_type a = {{1.2, 2.3}, {3.4, 4.5}};

        SUBCASE("unary function")
        {
            auto fexp = exp(a);
            using assign_traits = xassign_traits<array_type, decltype(fexp)>;
#if XTENSOR_USE_XSIMD
            EXPECT_TRUE(assign_traits::simd_linear_assign());
#else
            // SFINAE on load_simd is broken on mingw when xsimd is disabled. This using
            // triggers the same error as the one caught by mingw.
            using return_type = decltype(fexp.template load_simd<aligned_mode>(std::size_t(0)));
            EXPECT_FALSE(assign_traits::simd_linear_assign());
            EXPECT_TRUE((std::is_same<return_type, double>::value));
#endif
        }

        SUBCASE("binary function")
        {
            auto fpow = pow(a, a);
            using assign_traits = xassign_traits<array_type, decltype(fpow)>;
#if XTENSOR_USE_XSIMD
            EXPECT_TRUE(assign_traits::simd_linear_assign());
#else
            // SFINAE on load_simd is broken on mingw when xsimd is disabled. This using
            // triggers the same error as the one caught by mingw.
            using return_type = decltype(fpow.template load_simd<aligned_mode>(std::size_t(0)));
            EXPECT_FALSE(assign_traits::simd_linear_assign());
            EXPECT_TRUE((std::is_same<return_type, double>::value));
#endif
        }

        SUBCASE("ternary function")
        {
            auto ffma = xt::fma(a, a, a);
            using assign_traits = xassign_traits<array_type, decltype(ffma)>;
#if XTENSOR_USE_XSIMD
            EXPECT_TRUE(assign_traits::simd_linear_assign());
#else
            // SFINAE on load_simd is broken on mingw when xsimd is disabled. This using
            // triggers the same error as the one caught by mingw.
            using return_type = decltype(ffma.template load_simd<aligned_mode>(std::size_t(0)));
            EXPECT_FALSE(assign_traits::simd_linear_assign());
            EXPECT_TRUE((std::is_same<return_type, double>::value));
#endif
        }
    }

    TEST(xmath, exp)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 3.7);
        EXPECT_EQ(exp(a)(0, 0), std::exp(a(0, 0)));
    }

    TEST(xmath, exp2)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 3.7);
        EXPECT_EQ(exp2(a)(0, 0), std::exp2(a(0, 0)));
    }

    TEST(xmath, expm1)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 3.7);
        EXPECT_EQ(expm1(a)(0, 0), std::expm1(a(0, 0)));
    }

    TEST(xmath, log)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 3.7);
        EXPECT_EQ(log(a)(0, 0), std::log(a(0, 0)));
    }

    TEST(xmath, log2)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 3.7);
        EXPECT_EQ(log2(a)(0, 0), std::log2(a(0, 0)));
    }

    TEST(xmath, log1p)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 3.7);
        EXPECT_EQ(log1p(a)(0, 0), std::log1p(a(0, 0)));
    }

    /*******************
     * Power functions *
     *******************/

    TEST(xmath, pow)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 4.5);
        xarray<double> b(shape, 1.3);
        EXPECT_EQ(pow(a, b)(0, 0), std::pow(a(0, 0), b(0, 0)));

        double sb = 1.2;
        EXPECT_EQ(pow(a, sb)(0, 0), std::pow(a(0, 0), sb));

        double sa = 4.6;
        EXPECT_EQ(pow(sa, b)(0, 0), std::pow(sa, b(0, 0)));
    }

    TEST(xmath, sqrt)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 3.7);
        EXPECT_EQ(sqrt(a)(0, 0), std::sqrt(a(0, 0)));
    }

    TEST(xmath, square)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 3.7);
        EXPECT_EQ(square(a)(0, 0), (a(0, 0) * a(0, 0)));
        xarray<double> b = square(a);
        xarray<double> exp = a * a;
        EXPECT_EQ(b, exp);

        auto f = square(a);

#if XTENSOR_USE_XSIMD
        using assign_traits = xassign_traits<xarray<double>, decltype(f)>;
        EXPECT_TRUE(assign_traits::simd_linear_assign());
#endif
    }

    TEST(xmath, integer_pow)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 3);

        xarray<double> b = pow<16>(a);
        xarray<double> exp = pow(a, 16);
        EXPECT_TRUE(allclose(exp, b));

        b = pow<1>(a);
        exp = pow(a, 1);
        EXPECT_TRUE(allclose(exp, b));
        b = pow<2>(a);
        exp = pow(a, 2);
        EXPECT_TRUE(allclose(exp, b));
        b = pow<3>(a);
        exp = pow(a, 3);
        EXPECT_TRUE(allclose(exp, b));
        b = pow<4>(a);
        exp = pow(a, 4);
        EXPECT_TRUE(allclose(exp, b));
        b = pow<5>(a);
        exp = pow(a, 5);
        EXPECT_TRUE(allclose(exp, b));
        b = pow<13>(a);
        exp = pow(a, 13);
        EXPECT_TRUE(allclose(exp, b));

        auto f = pow<13>(a);

#if XTENSOR_USE_XSIMD
        using assign_traits = xassign_traits<xarray<double>, decltype(f)>;
        EXPECT_TRUE(assign_traits::simd_linear_assign());
#endif
    }

    TEST(xmath, cube)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 3.7);
        EXPECT_EQ(cube(a)(0, 0), (a(0, 0) * a(0, 0) * a(0, 0)));
        xarray<double> b = cube(a);
        xarray<double> exp = a * a * a;
        EXPECT_EQ(b, exp);
    }

    TEST(xmath, cbrt)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 3.7);
        EXPECT_EQ(cbrt(a)(0, 0), std::cbrt(a(0, 0)));
    }

    TEST(xmath, hypot)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 4.5);
        xarray<double> b(shape, 1.3);
        EXPECT_EQ(hypot(a, b)(0, 0), std::hypot(a(0, 0), b(0, 0)));

        double sb = 1.2;
        EXPECT_EQ(hypot(a, sb)(0, 0), std::hypot(a(0, 0), sb));

        double sa = 4.6;
        EXPECT_EQ(hypot(sa, b)(0, 0), std::hypot(sa, b(0, 0)));
    }

    /***************************
     * Trigonometric functions *
     ***************************/

    TEST(xmath, sin)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 3.7);
        EXPECT_EQ(sin(a)(0, 0), std::sin(a(0, 0)));
    }

    TEST(xmath, sinc)
    {
        xarray<double> input = {{-1.5, -0.5, -1e-8}, {0.0, 0.5, 1.5}};
        const auto original = input;
        const xarray<double> expected = {
            {-0.2122065907891938, 0.6366197723675814, 0.9999999999999999},
            {1.0, 0.6366197723675814, -0.2122065907891938}
        };
        const xarray<double> result = sinc(input);
        EXPECT_EQ(result.shape(), input.shape());
        EXPECT_TRUE(allclose(result, expected, 1e-14, 1e-15));
        EXPECT_EQ(input, original);

        // Rounded NumPy reference values reported in issue1608.
        xarray<double> reference_input = {-4.0, -3.8, -3.6, -0.2, 0.0, 0.2, 3.6, 3.8, 4.0};
        xarray<double> reference = {
            -3.89804309e-17,
            -4.92362781e-02,
            -8.40918587e-02,
            9.35489284e-01,
            1.0,
            9.35489284e-01,
            -8.40918587e-02,
            -4.92362781e-02,
            -3.89804309e-17
        };
        EXPECT_TRUE(allclose(sinc(reference_input), reference, 1e-8, 1e-9));

        xarray<float> values = {-0.0f, 0.5f};
        auto expression = sinc(xt::view(values, xt::all()));
        static_assert(std::is_same_v<typename decltype(expression)::value_type, float>);
        EXPECT_EQ(expression(0), 1.0f);
        values(0) = -0.5f;
        EXPECT_LE(std::abs(expression(0) - 0.63661977f), 1e-7f);

        xarray<int> integers = {0, 1};
        static_assert(std::is_same_v<typename decltype(sinc(integers))::value_type, double>);
        EXPECT_EQ(sinc(integers)(0), 1.0);
        EXPECT_LE(std::abs(sinc(integers)(1)), 1e-15);
    }

    TEST(xmath, sinc_expressions)
    {
        xscalar<int> scalar_integer(0);
        xscalar<double> scalar_double(0.5);
        xscalar<float> scalar_float(0.0f);
        EXPECT_EQ(sinc(scalar_integer)(), 1.0);
        EXPECT_LE(std::abs(sinc(scalar_double)() - 2.0 / numeric_constants<double>::PI), 1e-15);
        static_assert(std::is_same_v<typename decltype(sinc(scalar_integer))::value_type, double>);
        static_assert(std::is_same_v<typename decltype(sinc(scalar_float))::value_type, float>);

        xarray<double> input = {{-1.5, -0.5}, {0.5, 1.5}};
        const auto original = input;
        auto expression = sinc(input + 0.0);
        EXPECT_EQ(expression.shape(), input.shape());
        EXPECT_TRUE(allclose(expression, sinc(-input), 1e-14, 1e-15));
        input(0, 0) = 0.0;
        EXPECT_EQ(expression(0, 0), 1.0);
        EXPECT_LE(std::abs(expression(0, 1) - 2.0 / numeric_constants<double>::PI), 1e-15);

        xarray<float> small = {-1e-8f, -0.0f, 0.0f, 1e-8f};
        const xarray<float> near_zero = sinc(small);
        EXPECT_TRUE(allclose(near_zero, ones<float>({4}), 1e-6f, 1e-7f));
        EXPECT_EQ(small(1), -0.0f);
        EXPECT_EQ(original(0, 0), -1.5);

        xarray<double> empty = xarray<double>::from_shape({0, 2});
        const xarray<double> empty_result = sinc(empty);
        EXPECT_EQ(empty_result.shape(), empty.shape());
        EXPECT_EQ(empty_result.size(), 0u);
    }

    TEST(xmath, sinc_complex)
    {
        using complex_type = std::complex<double>;
        xarray<complex_type> input = {complex_type(0.0, 0.0), complex_type(0.0, 0.5), complex_type(0.5, 0.5)};
        const auto original = input;
        const xarray<complex_type> result = sinc(input);
        static_assert(std::is_same_v<typename decltype(sinc(input))::value_type, complex_type>);
        EXPECT_EQ(result(0), complex_type(1.0, 0.0));
        EXPECT_LE(
            std::abs(
                result(1).real() - std::sinh(numeric_constants<double>::PI_2) / numeric_constants<double>::PI_2
            ),
            1e-14
        );
        EXPECT_LE(std::abs(result(1).imag()), 1e-15);
        const double expected = std::cosh(numeric_constants<double>::PI_2) / numeric_constants<double>::PI;
        EXPECT_LE(std::abs(result(2).real() - expected), 1e-14);
        EXPECT_LE(std::abs(result(2).imag() + expected), 1e-14);
        EXPECT_EQ(input, original);
    }

    TEST(xmath, sinc_optional)
    {
        using opt_type = xoptional_assembly<xarray<double>, xarray<bool>>;
        opt_type input = {0.0, 0.5, xtl::missing<double>()};
        auto expression = sinc(input);
        // Direct access exercises reference-backed optional proxies as well as
        // the split value/missing-mask path used by assignment.
        EXPECT_TRUE(expression(0).has_value());
        EXPECT_EQ(expression(0).value(), 1.0);
        EXPECT_TRUE(expression(1).has_value());
        EXPECT_LE(std::abs(expression(1).value() - 2.0 / numeric_constants<double>::PI), 1e-15);
        EXPECT_FALSE(expression(2).has_value());
        const opt_type result = expression;
        EXPECT_EQ(result(0).value(), 1.0);
        EXPECT_LE(std::abs(result(1).value() - 2.0 / numeric_constants<double>::PI), 1e-15);
        EXPECT_FALSE(result(2).has_value());
        input(0) = 0.5;
        EXPECT_LE(std::abs(expression(0).value() - 2.0 / numeric_constants<double>::PI), 1e-15);
    }

    TEST(xmath, cos)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 3.7);
        EXPECT_EQ(cos(a)(0, 0), std::cos(a(0, 0)));
    }

    TEST(xmath, tan)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 3.7);
        EXPECT_EQ(tan(a)(0, 0), std::tan(a(0, 0)));
    }

    TEST(xmath, asin)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 0.7);
        EXPECT_EQ(asin(a)(0, 0), std::asin(a(0, 0)));
    }

    TEST(xmath, acos)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 0.7);
        EXPECT_EQ(acos(a)(0, 0), std::acos(a(0, 0)));
    }

    TEST(xmath, atan)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 3.7);
        EXPECT_EQ(atan(a)(0, 0), std::atan(a(0, 0)));
    }

    TEST(xmath, atan2)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 4.5);
        xarray<double> b(shape, 1.3);
        EXPECT_EQ(atan2(a, b)(0, 0), std::atan2(a(0, 0), b(0, 0)));

        double sb = 1.2;
        EXPECT_EQ(atan2(a, sb)(0, 0), std::atan2(a(0, 0), sb));

        double sa = 4.6;
        EXPECT_EQ(atan2(sa, b)(0, 0), std::atan2(sa, b(0, 0)));
    }

    /************************
     * Hyperbolic functions *
     ************************/

    TEST(xmath, sinh)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 3.7);
        EXPECT_EQ(sinh(a)(0, 0), std::sinh(a(0, 0)));
    }

    TEST(xmath, cosh)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 3.7);
        EXPECT_EQ(cosh(a)(0, 0), std::cosh(a(0, 0)));
    }

    TEST(xmath, tanh)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 3.7);
        EXPECT_EQ(tanh(a)(0, 0), std::tanh(a(0, 0)));
    }

    TEST(xmath, asinh)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 0.7);
        EXPECT_EQ(asinh(a)(0, 0), std::asinh(a(0, 0)));
    }

    TEST(xmath, acosh)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 1.7);
        EXPECT_EQ(acosh(a)(0, 0), std::acosh(a(0, 0)));
    }

    TEST(xmath, atanh)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 0.7);
        EXPECT_EQ(atanh(a)(0, 0), std::atanh(a(0, 0)));
    }

    /*****************************
     * Error and gamma functions *
     *****************************/

    TEST(xmath, erf)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 0.7);
        EXPECT_EQ(erf(a)(0, 0), std::erf(a(0, 0)));
    }

    TEST(xmath, erfc)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 0.7);
        EXPECT_EQ(erfc(a)(0, 0), std::erfc(a(0, 0)));
    }

    TEST(xmath, tgamma)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 0.7);
        EXPECT_EQ(tgamma(a)(0, 0), std::tgamma(a(0, 0)));
    }

    TEST(xmath, lgamma)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 0.7);
        EXPECT_EQ(lgamma(a)(0, 0), std::lgamma(a(0, 0)));
    }

    TEST(xmath, ceil)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 2.3);
        EXPECT_EQ(ceil(a)(0, 0), std::ceil(a(0, 0)));
    }

    TEST(xmath, floor)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 2.3);
        EXPECT_EQ(floor(a)(0, 0), std::floor(a(0, 0)));
    }

    TEST(xmath, trunc)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 2.3);
        EXPECT_EQ(trunc(a)(0, 0), std::trunc(a(0, 0)));
    }

    TEST(xmath, round)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 2.3);
        EXPECT_EQ(round(a)(0, 0), std::round(a(0, 0)));
    }

    TEST(xmath, nearbyint)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 2.3);
        EXPECT_EQ(nearbyint(a)(0, 0), std::nearbyint(a(0, 0)));
    }

    TEST(xmath, rint)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 2.3);
        EXPECT_EQ(rint(a)(0, 0), std::rint(a(0, 0)));
    }

    TEST(xmath, isclose)
    {
        shape_type shape = {3, 2};
        xarray<double> a(shape, 0.7);
        xarray<double> b(shape, 0.70000000001);
        xarray<double> c(shape, 0.80000000001);
        EXPECT_TRUE(allclose(a, b));
        EXPECT_FALSE(allclose(a, c));
        b(1, 1) = 1;
        EXPECT_FALSE(allclose(a, b));
        EXPECT_TRUE(allclose(a, b, 10, 10));

        b = a;
        b(0, 0) = nan("n");
        EXPECT_FALSE(isclose(a, b)(0, 0));
        EXPECT_FALSE(isclose(a, b)(0, 0));
        a(0, 0) = nan("n");
        EXPECT_FALSE(isclose(a, b)(0, 0));
        EXPECT_TRUE(isclose(a, b, 1, 1, true)(0, 0));
    }

    TEST(xmath, isclose_int)
    {
        EXPECT_FALSE(isclose(1, 2)());
        EXPECT_TRUE(isclose(1, 2, 1)());
        EXPECT_TRUE(isclose(1u, 2u, 1u)());
        EXPECT_TRUE(isclose(1ul, 2ul, 1ul)());
        EXPECT_TRUE(isclose(1ul, 10ul, 1ul)());
        EXPECT_TRUE(isclose(1ul, 10ul, 1ul, 100ul)());
    }

    TEST(xmath, integer_abs)
    {
        EXPECT_EQ(math::abs(1ul), 1ul);
        EXPECT_EQ(math::abs(1u), 1u);
        EXPECT_EQ(math::abs(static_cast<unsigned char>(1)), static_cast<unsigned char>(1));
        EXPECT_EQ(math::abs(static_cast<signed char>(-1)), 1);
        EXPECT_EQ(math::abs(int(1)), 1);
        EXPECT_EQ(math::abs(int(-1)), 1);
        EXPECT_EQ(math::abs(long(-1)), long(1));
        EXPECT_EQ(math::abs(-1.5), 1.5);
    }

    TEST(xmath, isinf_nan_int)
    {
        EXPECT_FALSE(math::isinf(132));
        EXPECT_FALSE(math::isinf(-123123));
        EXPECT_FALSE(math::isnan(132));
        EXPECT_FALSE(math::isnan(-123123));
        EXPECT_FALSE(math::isinf(132ul));
        EXPECT_FALSE(math::isnan(123123ul));
    }

    TEST(xmath, scalar_cast)
    {
        double arg = 1.0;
        double res = ::xt::atan(xscalar<double>(arg));
        EXPECT_EQ(res, std::atan(arg));
        bool close = ::xt::isclose(1.0, 1.0);
        EXPECT_EQ(close, true);

        auto p = ::xt::numeric_constants<>::PI;
        EXPECT_EQ(p, 3.141592653589793238463);
    }

    TEST(xmath, count_nonzero)
    {
        xarray<double> a = {{1, 2, 3, 4}, {0, 0, 0, 0}, {3, 0, 1, 0}};
        std::size_t as = count_nonzero(a)();
        std::size_t ase = count_nonzero(a, evaluation_strategy::immediate)();
        EXPECT_EQ(as, 6u);
        EXPECT_EQ(ase, 6u);

        xarray<std::size_t> ea0 = {2, 1, 2, 1};
        xarray<std::size_t> ea1 = {4, 0, 2};

        EXPECT_EQ(count_nonzero(a, {0}), ea0);
        EXPECT_EQ(count_nonzero(a, {1}), ea1);

        EXPECT_EQ(count_nonzero(a, {0}, evaluation_strategy::immediate), ea0);
        EXPECT_EQ(count_nonzero(a, {1}, evaluation_strategy::immediate), ea1);

        a = random::randint<int>({5, 5, 5, 5, 5}, 10);
        auto lm = count_nonzero(a, {0, 1, 3}, evaluation_strategy::immediate);
        auto lz = count_nonzero(a, {0, 1, 3});
        EXPECT_EQ(lm, lz);
    }

    TEST(xmath, diff)
    {
        xt::xarray<int> a = {1, 2, 4, 7, 0};
        xt::xarray<int> expected1 = {1, 2, 3, -7};
        EXPECT_EQ(xt::diff(a), expected1);
        xt::xarray<int> expected2 = {1, 1, -10};
        EXPECT_EQ(xt::diff(a, 2), expected2);

        xt::xarray<int> b = {{1, 3, 6, 10}, {0, 5, 6, 8}};
        xt::xarray<int> expected3 = {{2, 3, 4}, {5, 1, 2}};
        EXPECT_EQ(xt::diff(b), expected3);
        xt::xarray<int> expected4 = {{-1, 2, 0, -2}};
        EXPECT_EQ(xt::diff(b, 1, 0), expected4);

        xt::xarray<bool> c = {{true, false, true}, {true, true, true}};
        xt::xarray<bool> expected6 = {{true, true}, {false, false}};
        EXPECT_EQ(xt::diff(c, 1), expected6);
        xt::xarray<bool> expected7({2, 1}, false);
        EXPECT_EQ(xt::diff(c, 2), expected7);

        std::vector<int> d = {1, 2, 4, 7, 0};
        xt::xarray<int> orig = {1, 2, 4, 7, 0};
        auto ad = xt::adapt(d);
        EXPECT_EQ(xt::diff(ad), expected1);
        EXPECT_EQ(ad, orig);

        xt::xarray<int> e = {1, 2};
        auto expected8 = xt::xarray<int>::from_shape({0});
        EXPECT_EQ(xt::diff(e, 2), expected8);
        EXPECT_EQ(xt::diff(e, 5), expected8);
    }

    TEST(xmath, trapz)
    {
        xt::xarray<int> a = {{0, 1, 2}, {3, 4, 5}};
        xt::xarray<double> expected1 = {1.5, 2.5, 3.5};
        EXPECT_EQ(trapz(a, 1.0, 0), expected1);

        xt::xarray<double> expected2 = {2.0, 8.0};
        EXPECT_EQ(trapz(a, 1.0, -1), expected2);

        xt::xarray<int> b = {1, 2, 3};
        auto res3 = trapz(b);
        EXPECT_EQ(res3[0], 4.0);

        xt::xarray<int> c = {1, 2, 3};
        auto res4 = trapz(c, 2.0);
        EXPECT_EQ(res4[0], 8.0);

        xt::xarray<int> d = {1, 2, 3};
        xt::xarray<int> d_x = {4, 6, 8};
        auto res5 = trapz(d, d_x);
        EXPECT_EQ(res5[0], 8.0);
    }

    /********************
     * Mean and average *
     ********************/

    TEST(xmath, mean)
    {
        xt::xtensor<double, 2> v = {{1.0, 1.0, 1.0}, {2.0, 2.0, 2.0}};
        xt::xtensor<double, 1> m0 = {1.5, 1.5, 1.5};
        xt::xtensor<double, 1> m1 = {1.0, 2.0};
        double m = 9.0 / 6.0;

        EXPECT_TRUE(xt::all(xt::equal(xt::mean(v, 0), m0)));
        EXPECT_TRUE(xt::all(xt::equal(xt::mean(v, {0}), m0)));
        EXPECT_TRUE(xt::all(xt::equal(xt::mean(v, 1), m1)));
        EXPECT_TRUE(xt::all(xt::equal(xt::mean(v, {1}), m1)));
        EXPECT_EQ(xt::mean(v)(), m);
        EXPECT_EQ(xt::mean(v, {0, 1})(), m);
    }

    TEST(xmath, average)
    {
        xt::xtensor<double, 2> v = {{1.0, 1.0, 1.0}, {2.0, 2.0, 2.0}};
        xt::xtensor<double, 2> w = {{2.0, 2.0, 2.0}, {2.0, 2.0, 2.0}};
        xt::xtensor<double, 1> m0 = {1.5, 1.5, 1.5};
        xt::xtensor<double, 1> m1 = {1.0, 2.0};
        double m = 9.0 / 6.0;

        EXPECT_TRUE(xt::all(xt::equal(xt::average(v, w, 0), m0)));
        EXPECT_TRUE(xt::all(xt::equal(xt::average(v, w, {0}), m0)));
        EXPECT_TRUE(xt::all(xt::equal(xt::average(v, w, 1), m1)));
        EXPECT_TRUE(xt::all(xt::equal(xt::average(v, w, {1}), m1)));
        EXPECT_EQ(xt::average(v, w)(), m);
        EXPECT_EQ(xt::average(v, w, {0, 1})(), m);
    }

    /************************
     * Linear interpolation *
     ************************/

    TEST(xmath, interp)
    {
        xt::xtensor<double, 1> xp = {0.0, 1.0, 3.0};
        xt::xtensor<double, 1> fp = {0.0, 1.0, 3.0};
        xt::xtensor<double, 1> x = {0.0, .5, 1.0, 1.5, 2.0, 2.5, 3.0};

        auto f = xt::interp(x, xp, fp);

        for (std::size_t i = 0; i < x.size(); ++i)
        {
            EXPECT_EQ(f[i], x[i]);
        }
    }

    TEST(xmath, cov)
    {
        xt::xarray<double> x = {0.0, 1.0, 2.0};
        xt::xarray<double> y = {2.0, 1.0, 0.0};
        xt::xarray<double> expected = {{1.0, -1.0}, {-1.0, 1.0}};

        EXPECT_EQ(expected, xt::cov(x, y));
    }

    TEST(xmath, convolve_full)
    {
        xt::xarray<double> x = {1.0, 3.0, 1.0};
        xt::xarray<double> y = {1.0, 1.0, 1.0};
        xt::xarray<double> expected = {1, 4, 5, 4, 1};

        auto result = xt::convolve(x, y, xt::convolve_mode::full());

        EXPECT_EQ(result, expected);
    }

    TEST(xmath, convolve_valid)
    {
        xt::xarray<double> x = {3.0, 1.0, 1.0};
        xt::xarray<double> y = {1.0, 1.0, 1.0};
        xt::xarray<double> expected = {5};

        auto result = xt::convolve(x, y, xt::convolve_mode::valid());

        EXPECT_EQ(result, expected);
    }

    TEST(xmath, unwrap)
    {
        {
            // {0, pi / 4, pi / 2, -pi / 4, 0}
            xt::xarray<double> expected = {0., 0.78539816, 1.57079633, -0.78539816, 0};
            auto pi = xt::numeric_constants<double>::PI;
            xt::xarray<double> phase = xt::linspace<double>(0, pi, 5);
            xt::view(phase, xt::range(3, xt::xnone())) += pi;
            auto unwrapped = xt::unwrap(phase);
            EXPECT_TRUE(xt::allclose(expected, unwrapped));
        }
        {
            xt::xarray<double> expected = {
                -180.,
                -140.,
                -100.,
                -60.,
                -20.,
                20.,
                60.,
                100.,
                140.,
                180.,
                220.,
                260.,
                300.,
                340.,
                380.,
                420.,
                460.,
                500.,
                540.
            };
            xt::xarray<double> phase_deg = xt::fmod(xt::linspace<double>(0, 720, 19), 360) - 180;
            auto unwrapped = xt::unwrap(phase_deg, xnone(), -1, 360.0);
            EXPECT_TRUE(xt::allclose(expected, unwrapped));
        }
        {
            xt::xarray<int> expected = {2, 3, 4, 5, 6, 7, 8, 9};
            xt::xarray<int> phase = {2, 3, 4, 5, 2, 3, 4, 5};
            auto unwrapped = xt::unwrap(phase, xnone(), -1, 4);
            EXPECT_TRUE(xt::allclose(expected, unwrapped));
        }
    }

    // Test for GitHub issue #2871: Proper handling of intermediate results
    // This test documents the correct way to use reducers with keep_dims
    // when intermediate expressions are needed.
    TEST(xmath, issue_2871_intermediate_result_handling)
    {
        // This test verifies the correct pattern for using reducers with
        // intermediate results. Returning a lazy expression from a function can lead
        // to dangling references — only the returned expression must be evaluated.

        // The CORRECT way: reducer results must be evaluated; element-wise lazy
        // expressions are safe to leave as auto
        auto logSoftmax_correct = [](const xt::xtensor<double, 2>& matrix)
        {
            xt::xtensor<double, 2> maxVals = xt::amax(matrix, {1}, xt::keep_dims);
            auto shifted = matrix - maxVals;
            auto expVals = xt::exp(shifted);
            xt::xtensor<double, 2> sumExp = xt::sum(expVals, {1}, xt::keep_dims);
            return xt::xtensor<double, 2>(shifted - xt::log(sumExp));
        };

        // Alternative CORRECT way: use xt::eval for reducer results
        auto logSoftmax_eval = [](const xt::xtensor<double, 2>& matrix)
        {
            auto maxVals = xt::eval(xt::amax(matrix, {1}, xt::keep_dims));
            auto shifted = matrix - maxVals;
            auto expVals = xt::exp(shifted);
            auto sumExp = xt::eval(xt::sum(expVals, {1}, xt::keep_dims));
            return xt::xtensor<double, 2>(shifted - xt::log(sumExp));
        };

        // Test data
        xt::xtensor<double, 2> input = {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};

        // Both implementations should produce the same result
        auto result1 = logSoftmax_correct(input);
        auto result2 = logSoftmax_eval(input);

        EXPECT_TRUE(xt::allclose(result1, result2));

        // Verify the result is a valid log-softmax (rows sum to 0 in log space)
        // exp(log_softmax).sum(axis=1) should equal 1
        auto exp_result = xt::exp(result1);
        auto row_sums = xt::sum(exp_result, {1});
        xt::xtensor<double, 1> expected_sums = {1.0, 1.0};
        EXPECT_TRUE(xt::allclose(row_sums, expected_sums));
    }
}
