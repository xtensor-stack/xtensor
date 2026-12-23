/***************************************************************************
 * Copyright (c) Johan Mabille, Sylvain Corlay and Wolf Vollprecht          *
 * Copyright (c) QuantStack                                                 *
 *                                                                          *
 * Distributed under the terms of the BSD 3-Clause License.                 *
 *                                                                          *
 * The full license is in the file LICENSE, distributed with this software. *
 ****************************************************************************/

#include "xtensor/views/xview.hpp"

#include "test_common_macros.hpp"
#include "test_xsemantic.hpp"

namespace xt
{

    template <class F, class C>
    struct view_op_tester : operation_tester<F, C>
    {
        using storage_type = C;
        storage_type vres_rr;
        storage_type vres_rc;
        storage_type vres_rct;
        storage_type vres_ru;

        size_t x_slice;
        xrange<size_t> y_slice;
        xrange<size_t> z_slice;

        view_op_tester();
    };

    template <class F, class C>
    view_op_tester<F, C>::view_op_tester()
        : operation_tester<F, C>()
        , x_slice(0)
        , y_slice(0, 2)
        , z_slice(1, 4)
    {
        vres_rr = this->a;
        vres_rc = this->a;
        vres_rct = this->a;
        vres_ru = this->a;

        size_t imax = y_slice.size();
        size_t jmax = z_slice.size();
        for (size_t i = 0; i < imax; ++i)
        {
            for (size_t j = 0; j < jmax; ++j)
            {
                size_t si = y_slice(i);
                size_t sj = z_slice(j);
                vres_rr(x_slice, si, sj) = this->res_rr(x_slice, si, sj);
                vres_rc(x_slice, si, sj) = this->res_rc(x_slice, si, sj);
                vres_rct(x_slice, si, sj) = this->res_rct(x_slice, si, sj);
                vres_ru(x_slice, si, sj) = this->res_ru(x_slice, si, sj);
            }
        }
    }

    template <class C, std::size_t>
    struct redim_container
    {
        using type = C;
    };

    template <class T, std::size_t N, layout_type L, std::size_t NN>
    struct redim_container<xtensor<T, N, L>, NN>
    {
        using type = xtensor<T, NN, L>;
    };

    template <class C, std::size_t N>
    using redim_container_t = typename redim_container<C, N>::type;

    template <class C>
    class view_semantic : public ::testing::Test
    {
    public:

        using storage_type = C;
    };

    using xarray_row_major = xarray<int, layout_type::row_major>;
    using xarray_column_major = xarray<int, layout_type::column_major>;
    using xtensor_row_major = xtensor<int, 3, layout_type::row_major>;
    using xtensor_column_major = xtensor<int, 3, layout_type::column_major>;

#define VIEW_SEMANTIC_TEST_TYPES xarray_dynamic, xtensor_dynamic
#define VIEW_SEMANTIC_STATIC_LAYOUT_TEST_TYPES \
    xarray_row_major, xarray_column_major, xtensor_row_major, xtensor_column_major
#define VIEW_SEMANTIC_ALL_TEST_TYPES VIEW_SEMANTIC_TEST_TYPES, VIEW_SEMANTIC_STATIC_LAYOUT_TEST_TYPES

    TEST_SUITE("view_semantic")
    {
        TEST_CASE_TEMPLATE("a_plus_b", TypeParam, VIEW_SEMANTIC_TEST_TYPES)
        {
            view_op_tester<std::plus<>, TypeParam> t;
            auto viewa = view(t.a, t.x_slice, t.y_slice, t.z_slice);

            SUBCASE("row_major + row_major")
            {
                TypeParam b = t.a;
                auto viewb = view(b, t.x_slice, t.y_slice, t.z_slice);
                auto viewra = view(t.ra, t.x_slice, t.y_slice, t.z_slice);
                viewb = viewa + viewra;
                EXPECT_EQ(t.vres_rr, b);
            }

            SUBCASE("row_major + column_major")
            {
                TypeParam b = t.a;
                auto viewb = view(b, t.x_slice, t.y_slice, t.z_slice);
                auto viewca = view(t.ca, t.x_slice, t.y_slice, t.z_slice);
                viewb = viewa + viewca;
                EXPECT_EQ(t.vres_rc, b);
            }

            SUBCASE("row_major + central_major")
            {
                TypeParam b = t.a;
                auto viewb = view(b, t.x_slice, t.y_slice, t.z_slice);
                auto viewcta = view(t.cta, t.x_slice, t.y_slice, t.z_slice);
                viewb = viewa + viewcta;
                EXPECT_EQ(t.vres_rct, b);
            }

            SUBCASE("row_major + unit_major")
            {
                TypeParam b = t.a;
                auto viewb = view(b, t.x_slice, t.y_slice, t.z_slice);
                auto viewua = view(t.ua, t.x_slice, t.y_slice, t.z_slice);
                viewb = viewa + viewua;
                EXPECT_EQ(t.vres_ru, b);
            }
        }

        TEST_CASE_TEMPLATE("a_minus_b", TypeParam, VIEW_SEMANTIC_TEST_TYPES)
        {
            view_op_tester<std::minus<>, TypeParam> t;
            auto viewa = view(t.a, t.x_slice, t.y_slice, t.z_slice);

            SUBCASE("row_major - row_major")
            {
                TypeParam b = t.a;
                auto viewb = view(b, t.x_slice, t.y_slice, t.z_slice);
                auto viewra = view(t.ra, t.x_slice, t.y_slice, t.z_slice);
                viewb = viewa - viewra;
                EXPECT_EQ(t.vres_rr, b);
            }

            SUBCASE("row_major - column_major")
            {
                TypeParam b = t.a;
                auto viewb = view(b, t.x_slice, t.y_slice, t.z_slice);
                auto viewca = view(t.ca, t.x_slice, t.y_slice, t.z_slice);
                viewb = viewa - viewca;
                EXPECT_EQ(t.vres_rc, b);
            }

            SUBCASE("row_major - central_major")
            {
                TypeParam b = t.a;
                auto viewb = view(b, t.x_slice, t.y_slice, t.z_slice);
                auto viewcta = view(t.cta, t.x_slice, t.y_slice, t.z_slice);
                viewb = viewa - viewcta;
                EXPECT_EQ(t.vres_rct, b);
            }

            SUBCASE("row_major - unit_major")
            {
                TypeParam b = t.a;
                auto viewb = view(b, t.x_slice, t.y_slice, t.z_slice);
                auto viewua = view(t.ua, t.x_slice, t.y_slice, t.z_slice);
                viewb = viewa - viewua;
                EXPECT_EQ(t.vres_ru, b);
            }
        }

        TEST_CASE_TEMPLATE("a_times_b", TypeParam, VIEW_SEMANTIC_TEST_TYPES)
        {
            view_op_tester<std::multiplies<>, TypeParam> t;
            auto viewa = view(t.a, t.x_slice, t.y_slice, t.z_slice);

            SUBCASE("row_major * row_major")
            {
                TypeParam b = t.a;
                auto viewb = view(b, t.x_slice, t.y_slice, t.z_slice);
                auto viewra = view(t.ra, t.x_slice, t.y_slice, t.z_slice);
                viewb = viewa * viewra;
                EXPECT_EQ(t.vres_rr, b);
            }

            SUBCASE("row_major * column_major")
            {
                TypeParam b = t.a;
                auto viewb = view(b, t.x_slice, t.y_slice, t.z_slice);
                auto viewca = view(t.ca, t.x_slice, t.y_slice, t.z_slice);
                viewb = viewa * viewca;
                EXPECT_EQ(t.vres_rc, b);
            }

            SUBCASE("row_major * central_major")
            {
                TypeParam b = t.a;
                auto viewb = view(b, t.x_slice, t.y_slice, t.z_slice);
                auto viewcta = view(t.cta, t.x_slice, t.y_slice, t.z_slice);
                viewb = viewa * viewcta;
                EXPECT_EQ(t.vres_rct, b);
            }

            SUBCASE("row_major * unit_major")
            {
                TypeParam b = t.a;
                auto viewb = view(b, t.x_slice, t.y_slice, t.z_slice);
                auto viewua = view(t.ua, t.x_slice, t.y_slice, t.z_slice);
                viewb = viewa * viewua;
                EXPECT_EQ(t.vres_ru, b);
            }
        }

        TEST_CASE_TEMPLATE("a_divdide_by_b", TypeParam, VIEW_SEMANTIC_TEST_TYPES)
        {
            view_op_tester<std::divides<>, TypeParam> t;
            auto viewa = view(t.a, t.x_slice, t.y_slice, t.z_slice);

            SUBCASE("row_major / row_major")
            {
                TypeParam b = t.a;
                auto viewb = view(b, t.x_slice, t.y_slice, t.z_slice);
                auto viewra = view(t.ra, t.x_slice, t.y_slice, t.z_slice);
                viewb = viewa / viewra;
                EXPECT_EQ(t.vres_rr, b);
            }

            SUBCASE("row_major / column_major")
            {
                TypeParam b = t.a;
                auto viewb = view(b, t.x_slice, t.y_slice, t.z_slice);
                auto viewca = view(t.ca, t.x_slice, t.y_slice, t.z_slice);
                viewb = viewa / viewca;
                EXPECT_EQ(t.vres_rc, b);
            }

            SUBCASE("row_major / central_major")
            {
                TypeParam b = t.a;
                auto viewb = view(b, t.x_slice, t.y_slice, t.z_slice);
                auto viewcta = view(t.cta, t.x_slice, t.y_slice, t.z_slice);
                viewb = viewa / viewcta;
                EXPECT_EQ(t.vres_rct, b);
            }

            SUBCASE("row_major / unit_major")
            {
                TypeParam b = t.a;
                auto viewb = view(b, t.x_slice, t.y_slice, t.z_slice);
                auto viewua = view(t.ua, t.x_slice, t.y_slice, t.z_slice);
                viewb = viewa / viewua;
                EXPECT_EQ(t.vres_ru, b);
            }
        }

        TEST_CASE_TEMPLATE("a_plus_equal_b", TypeParam, VIEW_SEMANTIC_TEST_TYPES)
        {
            view_op_tester<std::plus<>, TypeParam> t;

            SUBCASE("row_major += row_major")
            {
                TypeParam b = t.a;
                auto viewb = view(b, t.x_slice, t.y_slice, t.z_slice);
                auto viewra = view(t.ra, t.x_slice, t.y_slice, t.z_slice);
                viewb += viewra;
                EXPECT_EQ(t.vres_rr, b);
            }

            SUBCASE("row_major += column_major")
            {
                TypeParam b = t.a;
                auto viewb = view(b, t.x_slice, t.y_slice, t.z_slice);
                auto viewca = view(t.ca, t.x_slice, t.y_slice, t.z_slice);
                viewb += viewca;
                EXPECT_EQ(t.vres_rc, b);
            }

            SUBCASE("row_major += central_major")
            {
                TypeParam b = t.a;
                auto viewb = view(b, t.x_slice, t.y_slice, t.z_slice);
                auto viewcta = view(t.cta, t.x_slice, t.y_slice, t.z_slice);
                viewb += viewcta;
                EXPECT_EQ(t.vres_rct, b);
            }

            SUBCASE("row_major += unit_major")
            {
                TypeParam b = t.a;
                auto viewb = view(b, t.x_slice, t.y_slice, t.z_slice);
                auto viewua = view(t.ua, t.x_slice, t.y_slice, t.z_slice);
                viewb += viewua;
                EXPECT_EQ(t.vres_ru, b);
            }
        }

        TEST_CASE_TEMPLATE("a_minus_equal_b", TypeParam, VIEW_SEMANTIC_TEST_TYPES)
        {
            view_op_tester<std::minus<>, TypeParam> t;

            SUBCASE("row_major -= row_major")
            {
                TypeParam b = t.a;
                auto viewb = view(b, t.x_slice, t.y_slice, t.z_slice);
                auto viewra = view(t.ra, t.x_slice, t.y_slice, t.z_slice);
                viewb -= viewra;
                EXPECT_EQ(t.vres_rr, b);
            }

            SUBCASE("row_major -= column_major")
            {
                TypeParam b = t.a;
                auto viewb = view(b, t.x_slice, t.y_slice, t.z_slice);
                auto viewca = view(t.ca, t.x_slice, t.y_slice, t.z_slice);
                viewb -= viewca;
                EXPECT_EQ(t.vres_rc, b);
            }

            SUBCASE("row_major -= central_major")
            {
                TypeParam b = t.a;
                auto viewb = view(b, t.x_slice, t.y_slice, t.z_slice);
                auto viewcta = view(t.cta, t.x_slice, t.y_slice, t.z_slice);
                viewb -= viewcta;
                EXPECT_EQ(t.vres_rct, b);
            }

            SUBCASE("row_major -= unit_major")
            {
                TypeParam b = t.a;
                auto viewb = view(b, t.x_slice, t.y_slice, t.z_slice);
                auto viewua = view(t.ua, t.x_slice, t.y_slice, t.z_slice);
                viewb -= viewua;
                EXPECT_EQ(t.vres_ru, b);
            }
        }

        TEST_CASE_TEMPLATE("a_times_equal_b", TypeParam, VIEW_SEMANTIC_TEST_TYPES)
        {
            view_op_tester<std::multiplies<>, TypeParam> t;

            SUBCASE("row_major *= row_major")
            {
                TypeParam b = t.a;
                auto viewb = view(b, t.x_slice, t.y_slice, t.z_slice);
                auto viewra = view(t.ra, t.x_slice, t.y_slice, t.z_slice);
                viewb *= viewra;
                EXPECT_EQ(t.vres_rr, b);
            }

            SUBCASE("row_major *= column_major")
            {
                TypeParam b = t.a;
                auto viewb = view(b, t.x_slice, t.y_slice, t.z_slice);
                auto viewca = view(t.ca, t.x_slice, t.y_slice, t.z_slice);
                viewb *= viewca;
                EXPECT_EQ(t.vres_rc, b);
            }

            SUBCASE("row_major *= central_major")
            {
                TypeParam b = t.a;
                auto viewb = view(b, t.x_slice, t.y_slice, t.z_slice);
                auto viewcta = view(t.cta, t.x_slice, t.y_slice, t.z_slice);
                viewb *= viewcta;
                EXPECT_EQ(t.vres_rct, b);
            }

            SUBCASE("row_major *= unit_major")
            {
                TypeParam b = t.a;
                auto viewb = view(b, t.x_slice, t.y_slice, t.z_slice);
                auto viewua = view(t.ua, t.x_slice, t.y_slice, t.z_slice);
                viewb *= viewua;
                EXPECT_EQ(t.vres_ru, b);
            }
        }

        TEST_CASE_TEMPLATE("a_divide_by_equal_b", TypeParam, VIEW_SEMANTIC_TEST_TYPES)
        {
            view_op_tester<std::divides<>, TypeParam> t;

            SUBCASE("row_major /= row_major")
            {
                TypeParam b = t.a;
                auto viewb = view(b, t.x_slice, t.y_slice, t.z_slice);
                auto viewra = view(t.ra, t.x_slice, t.y_slice, t.z_slice);
                viewb /= viewra;
                EXPECT_EQ(t.vres_rr, b);
            }

            SUBCASE("row_major /= column_major")
            {
                TypeParam b = t.a;
                auto viewb = view(b, t.x_slice, t.y_slice, t.z_slice);
                auto viewca = view(t.ca, t.x_slice, t.y_slice, t.z_slice);
                viewb /= viewca;
                EXPECT_EQ(t.vres_rc, b);
            }

            SUBCASE("row_major /= central_major")
            {
                TypeParam b = t.a;
                auto viewb = view(b, t.x_slice, t.y_slice, t.z_slice);
                auto viewcta = view(t.cta, t.x_slice, t.y_slice, t.z_slice);
                viewb /= viewcta;
                EXPECT_EQ(t.vres_rct, b);
            }

            SUBCASE("row_major /= unit_major")
            {
                TypeParam b = t.a;
                auto viewb = view(b, t.x_slice, t.y_slice, t.z_slice);
                auto viewua = view(t.ua, t.x_slice, t.y_slice, t.z_slice);
                viewb /= viewua;
                EXPECT_EQ(t.vres_ru, b);
            }
        }

        TEST_CASE_TEMPLATE("broadcast_equal", TypeParam, VIEW_SEMANTIC_TEST_TYPES)
        {
            using container_1d = redim_container_t<TypeParam, 1>;
            using container_2d = redim_container_t<TypeParam, 2>;
            container_2d a = {{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}};
            container_2d b = a;
            auto viewa = view(a, all(), range(1, 4));
            auto viewb = view(b, all(), range(1, 4));
            container_1d c = {1, 2, 3};
            viewa = c;
            noalias(viewb) = c;
            container_2d res = {{1, 1, 2, 3}, {5, 1, 2, 3}, {9, 1, 2, 3}};

            EXPECT_EQ(res, a);
            EXPECT_EQ(res, b);
        }

        // Views on containers with a static layout can be statically contiguous, in which
        // case the linear assignment must not be selected if the rhs has to be broadcast.
        TEST_CASE_TEMPLATE("broadcast_equal_contiguous", TypeParam, VIEW_SEMANTIC_STATIC_LAYOUT_TEST_TYPES)
        {
            using container_1d = redim_container_t<TypeParam, 1>;
            using container_2d = redim_container_t<TypeParam, 2>;
            const container_2d a = {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}};
            const container_1d c = {10, 20, 30};
            const container_2d d = {{10, 20, 30}};

            SUBCASE("all, all")
            {
                const container_2d res = {{10, 20, 30}, {10, 20, 30}, {10, 20, 30}};

                container_2d b = a;
                noalias(view(b, all(), all())) = c;
                EXPECT_EQ(res, b);

                b = a;
                noalias(view(b, all(), all())) = c + 0;
                EXPECT_EQ(res, b);

                b = a;
                noalias(view(b, all(), all())) = d;
                EXPECT_EQ(res, b);
            }

            SUBCASE("range, all")
            {
                const container_2d res = {{10, 20, 30}, {10, 20, 30}, {7, 8, 9}};
                container_2d b = a;
                noalias(view(b, range(0, 2), all())) = c;
                EXPECT_EQ(res, b);
            }

            SUBCASE("all, range")
            {
                const container_1d e = {20, 30};
                const container_2d res = {{1, 20, 30}, {4, 20, 30}, {7, 20, 30}};
                container_2d b = a;
                noalias(view(b, all(), range(1, 3))) = e;
                EXPECT_EQ(res, b);
            }
        }

        // When the assignment requires a temporary, this latter must have the shape
        // of the view, whatever the policy is.
        TEST_CASE_TEMPLATE("broadcast_equal_policy", TypeParam, VIEW_SEMANTIC_ALL_TEST_TYPES)
        {
            using container_1d = redim_container_t<TypeParam, 1>;
            using container_2d = redim_container_t<TypeParam, 2>;
            container_2d a = {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}};

            SUBCASE("overlap")
            {
                const container_2d res = {{4, 5, 6}, {4, 5, 6}, {4, 5, 6}};
                noparallel(view(a, all(), all())) = view(a, 1, all());
                EXPECT_EQ(res, a);
            }

            SUBCASE("overlap - xfunction")
            {
                const container_2d res = {{5, 6, 7}, {5, 6, 7}, {5, 6, 7}};
                noparallel(view(a, all(), all())) = view(a, 1, all()) + 1;
                EXPECT_EQ(res, a);
            }

            SUBCASE("overlap - same dimension")
            {
                const container_2d res = {{4, 5, 6}, {4, 5, 6}, {4, 5, 6}};
                default_assign(view(a, all(), all())) = view(a, range(1, 2), all());
                EXPECT_EQ(res, a);
            }

            SUBCASE("overlap - non contiguous view")
            {
                const container_2d res = {{1, 4, 5}, {4, 4, 5}, {7, 4, 5}};
                noparallel(view(a, all(), range(1, 3))) = view(a, 1, range(0, 2));
                EXPECT_EQ(res, a);
            }

            SUBCASE("no overlap")
            {
                const container_1d c = {10, 20, 30};
                const container_2d res = {{10, 20, 30}, {10, 20, 30}, {10, 20, 30}};
                noparallel(view(a, all(), all())) = c;
                EXPECT_EQ(res, a);
            }

            SUBCASE("scalar")
            {
                const container_2d res = {{1, 2, 2}, {4, 2, 2}, {7, 2, 2}};
                noparallel(view(a, all(), range(1, 3))) = 2;
                EXPECT_EQ(res, a);
            }

            SUBCASE("default operator")
            {
                const container_1d c = {10, 20, 30};
                const container_2d res = {{10, 20, 30}, {10, 20, 30}, {10, 20, 30}};
                view(a, all(), all()) = c;
                EXPECT_EQ(res, a);

                const container_2d res2 = {{10, 21, 31}, {10, 21, 31}, {10, 21, 31}};
                view(a, all(), range(1, 3)) = view(a, 1, range(1, 3)) + 1;
                EXPECT_EQ(res2, a);
            }

            // The behavior must not depend on the static type used for calling assign
            SUBCASE("assign from base class")
            {
                const container_2d res = {{4, 5, 6}, {4, 5, 6}, {4, 5, 6}};
                auto v = view(a, all(), all());
                xsemantic_base<decltype(v)>& base = v;
                base.assign(view(a, 1, all()), default_assign);
                EXPECT_EQ(res, a);
            }

            SUBCASE("incompatible shapes")
            {
                const container_2d res = a;
                auto v = view(a, all(), all());
                XT_EXPECT_ANY_THROW(noparallel(v) = view(a, 1, range(0, 2)));
                XT_EXPECT_ANY_THROW(nobroadcast(v) = view(a, 1, all()));

                // Dimensions equal to 1 must not be expanded
                auto w = view(a, range(0, 1), all());
                XT_EXPECT_ANY_THROW(w = view(a, range(0, 2), all()) + 1);
                XT_EXPECT_ANY_THROW(noparallel(w) = view(a, range(0, 2), all()));
                EXPECT_EQ(res, a);
            }
        }

        TEST_CASE_TEMPLATE("broadcast_computed_assign", TypeParam, VIEW_SEMANTIC_ALL_TEST_TYPES)
        {
            using container_1d = redim_container_t<TypeParam, 1>;
            using container_2d = redim_container_t<TypeParam, 2>;
            using container_3d = redim_container_t<TypeParam, 3>;
            container_2d a = {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}};

            SUBCASE("rhs broadcast to the view")
            {
                const container_1d b = {10, 20, 30};
                const container_2d res = {{11, 22, 33}, {14, 25, 36}, {7, 8, 9}};
                const container_2d res2 = {{21, 42, 63}, {24, 45, 66}, {7, 8, 9}};
                auto v = view(a, range(0, 2), all());
                v += b;
                EXPECT_EQ(res, a);
                noparallel(v) += b;
                EXPECT_EQ(res2, a);
            }

            // A view cannot be resized, and nothing must be written outside of it.
            SUBCASE("rhs with more elements than the view")
            {
                const container_2d res = a;
                const container_2d b = {{1, 1, 1}, {2, 2, 2}};
                auto v = view(a, range(0, 1), all());
                XT_EXPECT_ANY_THROW(v += b);
                XT_EXPECT_ANY_THROW(noparallel(v) += b);
                XT_EXPECT_ANY_THROW(noalias(v) += b);
                XT_EXPECT_ANY_THROW(nobroadcast(v) += b);
                EXPECT_EQ(res, a);
            }

            SUBCASE("rhs with more dimensions than the view")
            {
                const container_2d res = a;
                const container_2d b = {{1, 1, 1}, {2, 2, 2}};
                auto row = view(a, 0, all());
                XT_EXPECT_ANY_THROW(row += b);
                XT_EXPECT_ANY_THROW(noalias(row) += b);

                const container_3d c = {{{1, 1, 1}, {1, 1, 1}, {1, 1, 1}}, {{2, 2, 2}, {2, 2, 2}, {2, 2, 2}}};
                auto v = view(a, all(), all());
                XT_EXPECT_ANY_THROW(v += c);
                XT_EXPECT_ANY_THROW(noalias(v) += c);
                EXPECT_EQ(res, a);
            }
        }

        // When both sides have the same type, the copy assignment operator is called
        // instead of the extended one.
        TEST_CASE_TEMPLATE("copy_assign", TypeParam, VIEW_SEMANTIC_ALL_TEST_TYPES)
        {
            using container_2d = redim_container_t<TypeParam, 2>;
            container_2d a = {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}};

            SUBCASE("overlap")
            {
                const container_2d res = {{1, 2, 3}, {1, 2, 3}, {4, 5, 6}};
                auto v = view(a, range(1, 3), all());
                v = view(a, range(0, 2), all());
                EXPECT_EQ(res, a);
            }

            SUBCASE("broadcast")
            {
                const container_2d res = {{7, 8, 9}, {7, 8, 9}, {7, 8, 9}};
                auto v = view(a, range(0, 2), all());
                v = view(a, range(2, 3), all());
                EXPECT_EQ(res, a);
            }

            SUBCASE("incompatible shapes")
            {
                const container_2d res = a;
                auto v = view(a, range(0, 1), all());
                XT_EXPECT_ANY_THROW(v = view(a, range(0, 2), all()));
                EXPECT_EQ(res, a);
            }
        }

        TEST_CASE_TEMPLATE("scalar_equal", TypeParam, VIEW_SEMANTIC_TEST_TYPES)
        {
            using container_2d = redim_container_t<TypeParam, 2>;
            container_2d a = {{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}};
            auto viewa = view(a, all(), range(1, 4));
            int b = 1;
            viewa = b;
            container_2d res = {{1, 1, 1, 1}, {5, 1, 1, 1}, {9, 1, 1, 1}};

            EXPECT_EQ(res, a);
        }

        TEST_CASE_TEMPLATE("higher_dimension_broadcast", TypeParam, VIEW_SEMANTIC_TEST_TYPES)
        {
            using container_2d = redim_container_t<TypeParam, 2>;

            container_2d a = {{1, 2, 3}, {4, 5, 6}};
            container_2d b = {{11, 12, 13}};
            container_2d res = {{11, 12, 13}, {4, 5, 6}};

            auto viewa = view(a, 0, all());
            XT_EXPECT_ANY_THROW(viewa = b);
        }
    }

#undef VIEW_SEMANTIC_ALL_TEST_TYPES
#undef VIEW_SEMANTIC_STATIC_LAYOUT_TEST_TYPES
#undef VIEW_SEMANTIC_TEST_TYPES
}
