.. Copyright (c) 2016, Johan Mabille, Sylvain Corlay and Wolf Vollprecht

   Distributed under the terms of the BSD 3-Clause License.

   The full license is in the file LICENSE, distributed with this software.

xbuilder
========

Defined in ``xtensor/generators/xbuilder.hpp``

.. doxygenfunction:: xt::ones(S)

.. doxygenfunction:: xt::ones(const I (&)[L])

.. doxygenfunction:: xt::zeros(S)

.. doxygenfunction:: xt::zeros(const I (&)[L])

.. doxygenfunction:: xt::empty(const S&)

.. doxygenfunction:: xt::full_like(const xexpression<E>&, typename E::value_type)

.. doxygenfunction:: xt::empty_like(const xexpression<E>&)

.. doxygenfunction:: xt::zeros_like(const xexpression<E>&)

.. doxygenfunction:: xt::ones_like(const xexpression<E>&)

.. doxygenfunction:: xt::eye(const std::vector<std::size_t>&, int)

.. doxygenfunction:: xt::eye(std::size_t, int)

.. doxygenfunction:: xt::arange(T, T, S)

.. doxygenfunction:: xt::arange(T)

.. doxygenfunction:: xt::linspace

.. doxygenfunction:: xt::logspace

.. doxygenfunction:: xt::hanning

.. doxygenfunction:: xt::concatenate(std::tuple<CT...>&&, std::size_t)

.. doxygenfunction:: xt::stack

.. doxygenfunction:: xt::hstack

.. doxygenfunction:: xt::vstack

.. doxygenfunction:: xt::meshgrid

.. doxygenfunction:: xt::diag

.. doxygenfunction:: xt::diagonal

.. doxygenfunction:: xt::tril

.. doxygenfunction:: xt::triu
