.. Copyright (c) 2016, Johan Mabille, Sylvain Corlay and Wolf Vollprecht

   Distributed under the terms of the BSD 3-Clause License.

   The full license is in the file LICENSE, distributed with this software.

.. _assign-policy:

Assign policies
===============

By default, *xtensor* makes no assumption about the expressions involved in an assignment: it uses a temporary variable
when aliasing may occur, applies the broadcasting rules, and runs the assignment loop in parallel if a parallel backend
is enabled. Assign policies let you change this behavior for a given assignment. They are applied to the left-hand side:

.. code::

    #include <xtensor/containers/xarray.hpp>

    xt::xarray<double> a = {{1., 2., 3.}, {4., 5., 6.}};
    xt::xarray<double> b = {{1., 1., 1.}, {2., 2., 2.}};
    xt::xarray<double> res;

    xt::noalias(res) = a + b;
    // => res = {{2., 3., 4.}, {6., 7., 8.}}

    xt::noalias(res) += a;
    // => res = {{3., 5., 7.}, {10., 12., 14.}}

The following policies are available:

- ``xt::noalias``: does not use any temporary variable.
- ``xt::nobroadcast``: assumes that no broadcasting is required.
- ``xt::noparallel``: does not run the assignment loop in parallel.
- ``xt::tbb``: runs the assignment loop in parallel with TBB.
- ``xt::openmp``: runs the assignment loop in parallel with OpenMP.

They can be applied to containers, adaptors and views, with ``operator=`` and all the computed assignment operators.

Aliasing
--------

*xtensor* evaluates the right-hand side in a temporary variable if its memory may overlap the memory of the left-hand
side. Computed assignments such as ``a += b`` always use a temporary variable, since they are equivalent to
``a = a + b``. ``xt::noalias`` avoids this temporary variable:

.. code::

    xt::xarray<double> a = {{1., 2., 3.}, {4., 5., 6.}};
    xt::xarray<double> b = {1., 2., 3.};

    // OK, the shape of a does not change
    xt::noalias(a) += b;

    // Wrong, b is resized before a + b is evaluated
    // xt::noalias(b) = a + b;

.. warning::

    *xtensor* does not check that ``xt::noalias`` is used properly. If the assignment requires a temporary variable, the
    result is undefined.

See :doc:`container` for more details about aliasing.

Broadcasting
------------

``xt::nobroadcast`` avoids the computation of the broadcast shape. All the operands that are not scalars must have the
same shape:

.. code::

    xt::xarray<double> a = {{1., 2., 3.}, {4., 5., 6.}};
    xt::xarray<double> b = {{1., 1., 1.}, {2., 2., 2.}};
    xt::xarray<double> res;

    xt::nobroadcast(res) = a + 2. * b;
    // => res = {{3., 4., 5.}, {8., 9., 10.}}

This is mostly useful for small containers, for which the computation of the shape is not negligible compared to the
assignment of the values.

Parallelism
-----------

When *xtensor* is built with ``XTENSOR_USE_TBB`` or ``XTENSOR_USE_OPENMP`` (see :ref:`external-dependencies`), the
assignment loop is run in parallel whenever possible. ``xt::noparallel`` disables it for a given assignment, for instance
when it is done in a section that is already parallel:

.. code::

    xt::noparallel(res) = a + b;

``xt::tbb`` and ``xt::openmp`` explicitly select a backend. Using a backend that is not enabled results in a compilation
error.

Combining policies
------------------

Policies can be combined with ``operator|``:

.. code::

    (xt::noalias | xt::nobroadcast)(res) = a + b;

    constexpr auto policy = xt::noalias | xt::noparallel;
    policy(res) += a;

If two parallelism policies are combined, the first one is used.

.. note::

    The broadcasting and parallelism policies are not taken into account when the right-hand side is evaluated in a
    temporary variable. Combine them with ``xt::noalias`` to make sure they are applied, especially for computed
    assignments.
