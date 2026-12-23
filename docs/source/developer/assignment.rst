.. Copyright (c) 2016, Johan Mabille, Sylvain Corlay and Wolf Vollprecht

   Distributed under the terms of the BSD 3-Clause License.

   The full license is in the file LICENSE, distributed with this software.

.. _xtensor-assign-label:

Assignment
==========

In this section, we consider the class :cpp:type:`xt::xarray` and its semantic bases (``xcontainer_semantic`` and
``xsemantic_base``) to illustrate how the assignment works. The differences with the assignment of views, which
rely on ``xview_semantic``, are mentioned where relevant.

The assignment is split into three layers:

- the **semantic classes** (``xsemantic_base``, ``xcontainer_semantic`` and ``xview_semantic``) provide the assignment
  API and decide whether a temporary variable is required. They are defined in ``xtensor/core/xsemantic.hpp``.
- the **expression assigner** (``xexpression_assigner``) handles the shapes, and selects the kind of loop to run. It is
  defined in ``xtensor/core/xassign.hpp``.
- the **loop assigners** (``noparallel_assigner``, ``tbb_assigner``, etc) run the loop, possibly in parallel. They are
  defined in ``xtensor/core/xassigner.hpp``.

An *assign policy* is passed through these layers, so that each of them can be customized by the caller.

Assign policies
~~~~~~~~~~~~~~~

An assign policy is an empty class that gathers three independent tags:

.. code::

    template <
        aliasing_policy A = alias_tag,
        broadcasting_policy B = broadcast_tag,
        parallel_policy P = default_parallel_tag>
    struct assign_policy
    {
        using aliasing = A;
        using broadcasting = B;
        using parallelism = P;

        template <class AT>
        auto operator()(AT&& arr) const noexcept;
    };

- ``aliasing`` tells whether the lhs may be involved in the rhs. With ``alias_tag``, *xtensor* uses a temporary variable
  when it is required. With ``noalias_tag``, the caller guarantees that the rhs can be directly evaluated in the lhs.
- ``broadcasting`` tells whether the shapes may have to be broadcast. With ``nobroadcast_tag``, the caller guarantees
  that all the operands which are not scalars have the same shape, and the computation of the broadcast shape is skipped.
- ``parallelism`` selects the loop assigner. The possible values are ``default_parallel_tag``, ``noparallel_tag``,
  ``tbb_tag`` and ``openmp_tag``.

The following policies are defined in ``xtensor/core/xassign_proxy.hpp``. Each of them changes a single tag, the
other ones keep their default value:

================== ===================== ===================== ========================
Policy             Aliasing              Broadcasting          Parallelism
================== ===================== ===================== ========================
``default_assign`` ``alias_tag``         ``broadcast_tag``     ``default_parallel_tag``
``noalias``        ``noalias_tag``       ``broadcast_tag``     ``default_parallel_tag``
``nobroadcast``    ``alias_tag``         ``nobroadcast_tag``   ``default_parallel_tag``
``noparallel``     ``alias_tag``         ``broadcast_tag``     ``noparallel_tag``
``tbb``            ``alias_tag``         ``broadcast_tag``     ``tbb_tag``
``openmp``         ``alias_tag``         ``broadcast_tag``     ``openmp_tag``
================== ===================== ===================== ========================

Policies can be combined with ``operator|``. The combination is done tag by tag: a tag that is not the default one
takes precedence over the default one, and if both are different from the default one, the left one is kept. Therefore,
``noalias | noparallel`` is ``assign_policy<noalias_tag, broadcast_tag, noparallel_tag>``, while the parallelism tag of
``noparallel | openmp`` is ``noparallel_tag``.

Calling a policy on an expression returns an ``xassign_proxy``. This proxy holds a closure on the expression and
provides the assignment and computed assignment operators. They forward to the assign methods of the expression with
the policy as an additional argument:

.. code::

    template <class A, class P>
    template <class E>
    A xassign_proxy<A, P>::operator=(const xexpression<E>& e)
    {
        return m_array.assign(e, P{});
    }

    template <class A, class P>
    template <class E>
    A xassign_proxy<A, P>::operator+=(const xexpression<E>& e)
    {
        return m_array.plus_assign(e, P{});
    }

This is what makes the following syntax possible:

.. code::

    xt::noalias(a) = b + c;
    (xt::noalias | xt::nobroadcast)(a) += b;

Extended copy semantic
~~~~~~~~~~~~~~~~~~~~~~

:cpp:type:`xt::xarray` provides an extended copy constructor and an extended assignment operator:

.. code::

    template <class E>
    xarray(const xexpression<E>&);

    template <class E>
    self_type& operator=(const xexpression<E>& e);

Both end up in ``xsemantic_base::assign``, with a different policy:

- the extended assignment operator forwards to ``xsemantic_base::operator=``, which calls ``assign(e, default_assign)``.
- the extended copy constructor calls ``assign(e, noalias)``, since an object under construction cannot be involved in
  the expression it is initialized from.

``xsemantic_base::assign`` is responsible for handling the aliasing. A simplified version of its implementation is given
below:

.. code::

    template <class D>
    template <class E, class P>
    inline auto xsemantic_base<D>::assign(const xexpression<E>& e, P p) -> derived_type&
    {
        if constexpr (has_aliasing<P>)
        {
            auto memory_checker = make_overlapping_memory_checker(this->derived_cast());
            if (memory_checker.check_overlap(e.derived_cast()))
            {
                return this->derived_cast().assign_temporary(this->derived_cast().make_temporary(e, p));
            }
            else
            {
                using new_policy = assign_policy<noalias_tag, typename P::broadcasting, typename P::parallelism>;
                return this->derived_cast().assign_xexpression(e, new_policy{});
            }
        }
        else
        {
            return this->derived_cast().assign_xexpression(e, p);
        }
    }

When the memory of the lhs overlaps the memory of the operands of the rhs, ``make_temporary`` computes the result of the
expression in a temporary variable, whose type is :cpp:type:`xt::xarray` here. ``assign_temporary`` then moves it into the
:cpp:type:`xt::xarray` instance. This is required when the array is involved in the rhs expression and broadcasting happens:

.. code::

    xarray<double> a = {1, 2, 3, 4};
    xarray<double> b = {{1, 2, 3, 4},
                        {5, 6, 7, 8}};
    a = a + b;

When there is no overlap, the expression is directly evaluated in the array, and the aliasing tag of the policy is
replaced with ``noalias_tag``.

The overlap check compares the range of addresses of the lhs with those of the operands of the rhs. It is implemented in
``overlapping_memory_checker_traits``, which is specialized to go through the operands of expressions such as ``xfunction``
and ``xbroadcast``. The check is conservative: an expression whose elements are not addressable, and for which no
specialization is provided, is considered as overlapping. A new expression type can specialize
``overlapping_memory_checker_traits`` to avoid useless temporary variables.

If the macro ``XTENSOR_FORCE_TEMPORARY_MEMORY_IN_ASSIGNMENTS`` is defined, the check is skipped and policies with
``alias_tag`` always use a temporary variable.

.. note::

    The temporary variable is initialized with the extended copy constructor, that is with the ``noalias`` policy. The
    broadcasting and parallelism tags of the initial policy are not propagated to this initialization.

``assign_xexpression``, ``make_temporary`` and ``assign_temporary`` are implemented in the inheriting classes. This design
provides a uniform API (``assign``, ``plus_assign``, ``minus_assign``, etc) in the top base class while specializing the
implementation in ``xcontainer_semantic`` and ``xview_semantic``:

- ``xcontainer_semantic::assign_xexpression`` calls the free function ``xt::assign_to_container``.
  ``xcontainer_semantic::make_temporary`` evaluates the expression in a temporary, whatever its shape, and
  ``xcontainer_semantic::assign_temporary`` moves this temporary into the container.
- ``xview_semantic::assign_xexpression`` calls the free function ``xt::assign_to_view``.
  ``xview_semantic::make_temporary`` evaluates the expression in a temporary that has the shape of the view, and
  ``xview_semantic::assign_temporary`` copies the elements of this temporary into the underlying expression, since a view
  does not own its data.

The behavior of the extended copy semantic can be summarized with the following diagram:

.. image:: extended_copy_semantic.svg

The assignment of a view follows the same path, with the methods of ``xview_semantic``. The main difference is the shape of
the temporary. Assigning a temporary to a container replaces its shape, while a view cannot be resized:
``xview_semantic::assign_temporary`` copies the elements without any broadcasting and without checking the
shapes. It is therefore up to ``xview_semantic::make_temporary`` to build a temporary with the shape of the view:

.. code::

    template <class D>
    template <class E, class P>
    inline auto xview_semantic<D>::make_temporary(const xexpression<E>& e, P) const -> temporary_type
    {
        const auto& de = e.derived_cast();
        const auto& shape = this->derived_cast().shape();
        if (same_shape(de.shape(), shape))
        {
            return temporary_type(e);
        }

        if constexpr (has_broadcasting<P>)
        {
            if (broadcastable(de.shape(), shape))
            {
                return temporary_type(broadcast(de, shape));
            }
        }
        throw_broadcast_error(de.shape(), shape);
    }

If the shapes are different, the rhs is broadcast to the shape of the view. An exception is thrown if this is not possible
or if the broadcasting tag of the policy is ``nobroadcast_tag``. These are the same rules as those applied by
``assign_to_view`` when no temporary is required.

For the same reason, a view class must not call ``assign_temporary`` with a temporary that was not built by
``make_temporary``, unless the shapes are known to be the same.

Expression assigner
~~~~~~~~~~~~~~~~~~~

The four free functions for assigning expressions (``assign_to_container``, ``assign_to_view``, ``computed_assign`` and
``scalar_computed_assign``) have a similar implementation: they forward the call to the ``xexpression_assigner``, a
template class whose parameter is the expression tag:

.. code::

    template <class E1, class E2, class P>
    inline void assign_to_view(xexpression<E1>& e1, const xexpression<E2>& e2, P p)
    {
        using tag = xexpression_tag_t<E1, E2>;
        xexpression_assigner<tag>::assign_to_view(e1, e2, p);
    }

    template <class Tag>
    class xexpression_assigner : public xexpression_assigner_base<Tag>
    {
    public:

        using base_type = xexpression_assigner_base<Tag>;

        template <class E1, class E2, class P>
        static void computed_assign(xexpression<E1>& e1, const xexpression<E2>& e2, P p);

        template <class E1, class E2, class F, class P>
        static void scalar_computed_assign(xexpression<E1>& e1, const E2& e2, F&& f, P p);

        template <class E1, class E2, class P>
        static void assign_to_container(xexpression<E1>& e1, const xexpression<E2>& e2, P p);

        template <class E1, class E2, class P>
        static void assign_to_view(xexpression<E1>& e1, const xexpression<E2>& e2, P p);

        // ...
    };

``xexpression_assigner`` handles the shapes and delegates the assignment of the values to the ``assign_data`` method
of its base class ``xexpression_assigner_base``. *xtensor* provides specializations of this latter for
``xtensor_expression_tag`` and ``xoptional_expression_tag``. The specialization for ``xoptional_expression_tag`` relies on
the one for ``xtensor_expression_tag``: when both sides are optional expressions, it is called twice, to assign the values
and then the flags.

When implementing a new function type whose API is unrelated to the one of ``xfunction``, ``xexpression_assigner_base``
should be specialized for its expression tag, so that the assignment relies on this specific API. If the shapes need a
specific treatment too, ``xexpression_assigner`` itself can be specialized.

assign_to_container
-------------------

``assign_to_container`` first checks whether the rhs provides an ``assign_to`` method accepting the lhs. This is
the case of some generators, for instance those returned by ``xt::ones`` or ``xt::arange``. If so, the expression is in
charge of the whole assignment, and the policy is not used. Otherwise, the lhs is resized to the shape of the rhs before
the values are assigned:

.. image:: assign_to_container.svg

The ``resize`` step also computes whether the broadcasting is trivial, meaning that all the operands of the rhs
which are not scalars have the same shape. This depends on the type of the rhs and on the policy:

- if the rhs is not an ``xfunction``, its shape is directly used and the broadcasting is considered as trivial.
- if the rhs is an ``xfunction`` whose shape is known at compile time, the triviality is computed at compile time.
- if the rhs is any other ``xfunction``, the shape and the triviality are computed with ``broadcast_shape``. With
  ``nobroadcast_tag``, this computation is skipped: the shape of the first operand which is not a scalar is used, and the
  broadcasting is considered as trivial.

assign_to_view
--------------

A view cannot be resized, therefore ``assign_to_view`` checks the shapes instead. An exception is thrown if the shape
of the rhs cannot be broadcast to the shape of the view or, with ``nobroadcast_tag``, if the shapes are different:

.. image:: assign_to_view.svg

The broadcasting is considered as trivial if the shape of the rhs is the same as the shape of the view, and if the
broadcasting of the operands of the rhs is itself trivial, as described in the previous section.

assign_data
-----------

``assign_data`` chooses an assignment loop depending on many properties of both lhs and rhs expressions:

.. image:: assign_data.svg

The conditions are implemented in the ``xassign_traits`` class:

- The assignment is **linear** when it can be done by iterating over a 1-D sequence on both sides. This requires a
  trivial broadcasting, and either static contiguous layouts that are compatible, or a contiguous lhs whose strides are
  the same as those of the operands of the rhs.
- A linear assignment uses **SIMD** instructions if *xtensor* is built with the optional *xsimd* dependency, if the value
  types can be loaded in batches and converted, if both expressions provide a SIMD interface, and if their layouts are
  contiguous and compatible. In that case, the assignment is a vectorized index-based loop operating on the expression
  buffers. Otherwise, an iterator-based loop is used.
- When the assignment is not linear, the **strided loop** can still take advantage of SIMD instructions. This requires
  the same conditions on the value types and the SIMD interfaces, and steppers that are able to step along the leading
  dimension and return references. This is checked at compile time.
- In any other case, :ref:`stepper-label` are used to perform the assignment.

The strided loop splits the dimensions into two groups. The inner loop is vectorized and runs over the dimension where the
elements of the lhs are contiguous: the last one for row-major expressions, the first one for column-major expressions.
The outer loop runs over the other dimensions and moves the steppers. Whether such a split exists depends on
the strides, which may be known at runtime only. If it does not, ``strided_loop_assign`` falls back to the stepper-based
loop.

Loop assigners
~~~~~~~~~~~~~~

``assign_data`` does not run the loops itself, it calls an assigner selected by the parallelism tag of the policy:

======================== ======================= =================================================
Tag                      Assigner                Availability
======================== ======================= =================================================
``noparallel_tag``       ``noparallel_assigner`` always
``tbb_tag``              ``tbb_assigner``        if ``XTENSOR_USE_TBB`` is defined
``openmp_tag``           ``openmp_assigner``     if ``XTENSOR_USE_OPENMP`` is defined
``default_parallel_tag`` ``waterfall_assigner``  always
======================== ======================= =================================================

Using ``tbb_tag`` or ``openmp_tag`` when the corresponding assigner is not available results in a compilation error.
``waterfall_assigner`` forwards to the first available assigner among ``tbb_assigner``, ``openmp_assigner`` and
``noparallel_assigner``.

All the assigners have the same interface, which matches the loops described in the previous section:

.. code::

    template <class E1, class E2>
    class noparallel_assigner
    {
    public:

        template <bool simd_assign>
        void linear_assign(E1& e1, const E2& e2) const;

        template <layout_type L>
        void stepper_assign(E1& e1, const E2& e2) const;

        void strided_loop_assign(E1& e1, const E2& e2) const;

        // ...
    };

They only differ in the way the iterations are distributed. The iterations themselves are implemented in helper classes
shared by all the assigners:

- ``linear_assigner`` assigns a range of elements, with or without SIMD instructions. The vectorized version of
  ``linear_assign`` assigns the first elements one by one until the lhs buffer is aligned, then assigns batches, and
  finally assigns the remaining elements one by one. Only the assignment of the batches is run in parallel.
- ``strided_loop_assigner`` assigns a range of iterations of the outer loop. The outer loop is the one that is run in
  parallel.
- ``stepper_assigner`` holds the steppers of both sides and makes them step together. This loop is never run in
  parallel.

The macros ``XTENSOR_TBB_THRESHOLD`` and ``XTENSOR_OPENMP_TRESHOLD`` define the size under which the loops are not run in
parallel. ``XTENSOR_TBB_THRESHOLD`` is not taken into account by the linear loop without SIMD instructions.

Adding a new parallel backend requires to define a new tag, to add it to the ``parallel_policy`` concept, to implement an
assigner with the interface above, and to specialize the ``parallel_assigner`` structure that maps the tags to the
assigners.

Computed assignment
~~~~~~~~~~~~~~~~~~~

Computed assignment can be achieved either with traditional operators (``operator+=``, ``operator-=``) or
with the corresponding assign functions (``plus_assign``, ``minus_assign``, etc). Both build the expression to assign
and call ``xsemantic_base::computed_assign``. The operators use the default policy, while the assign functions accept
any policy:

.. code::

    template <class D>
    template <class E>
    inline auto xsemantic_base<D>::operator+=(const xexpression<E>& e) -> derived_type&
    {
        return this->derived_cast().computed_assign(this->derived_cast() + e.derived_cast(), default_assign);
    }

    template <class D>
    template <class E, class P>
    inline auto xsemantic_base<D>::plus_assign(const xexpression<E>& e, P p) -> derived_type&
    {
        return this->derived_cast().computed_assign(this->derived_cast() + e.derived_cast(), p);
    }

A computed assignment always implies aliasing, meaning that the lhs is also involved in the rhs: ``a += b;`` is equivalent
to ``a = a + b;``. Checking the memory overlap would be useless, therefore a temporary variable is always used when the
aliasing tag of the policy is ``alias_tag``:

.. code::

    template <class D>
    template <class E, class P>
    inline auto xsemantic_base<D>::computed_assign(const xexpression<E>& e, P p) -> derived_type&
    {
        if constexpr (has_aliasing<P>)
        {
            return this->derived_cast().assign_temporary(this->derived_cast().make_temporary(e, p));
        }
        else
        {
            return this->derived_cast().eval_computed_assign(e, p);
        }
    }

As for the simple assignment, ``make_temporary`` ensures that the temporary has the shape of the lhs when this latter is a
view.

With ``noalias_tag``, ``eval_computed_assign`` is called. In the case of ``xview_semantic``, it is the same as
``assign_xexpression``. In the case of ``xcontainer_semantic``, it forwards to the free function ``xt::computed_assign``,
whose implementation is in ``xexpression_assigner``. This method is slightly different from ``assign_to_container``: resizing
the lhs before evaluating the rhs is not possible, since the lhs is one of its operands. Therefore, if the shape of
the rhs is larger than the one of the lhs, the rhs is evaluated into a temporary variable that is then assigned to
the lhs. Otherwise the rhs is directly evaluated in the lhs. With ``nobroadcast_tag``, the shapes are expected to be
the same, which is checked only if the assertions are enabled.

.. image:: computed_assign.svg

Scalar computed assignment
~~~~~~~~~~~~~~~~~~~~~~~~~~

Computed assignment operators involving a scalar do not build any expression. They call ``scalar_computed_assign`` with
the scalar and the functor to apply:

.. code::

    template <class D>
    template <class E>
    inline auto xsemantic_base<D>::operator+=(const E& e) -> disable_xexpression<E, derived_type&>
    {
        return this->derived_cast().scalar_computed_assign(e, std::plus<>());
    }

    template <class D>
    template <class E, class F, class P>
    inline auto xcontainer_semantic<D>::scalar_computed_assign(const E& e, F&& f, P p) -> derived_type&
    {
        xt::scalar_computed_assign(*this, e, std::forward<F>(f), p);
        return this->derived_cast();
    }

Neither aliasing nor broadcasting can happen here, thus the implementation simply iterates over the elements of the
container and applies the operation on each of them:

.. code::

    template <class Tag>
    template <class E1, class E2, class F, class P>
    inline void xexpression_assigner<Tag>::scalar_computed_assign(xexpression<E1>& e1, const E2& e2, F&& f, P)
    {
        E1& d = e1.derived_cast();
        using size_type = typename E1::size_type;
        auto dst = d.storage().begin();
        for (size_type i = d.size(); i > 0; --i)
        {
            *dst = f(*dst, e2);
            ++dst;
        }
    }

``xview_semantic`` provides its own implementation, which iterates over the view instead of a storage. In both cases, the
policy is accepted for the sake of API uniformity but is not used: the loop is never run in parallel.

Chunked arrays
~~~~~~~~~~~~~~

Chunked arrays do not rely on ``xcontainer_semantic`` but on ``xchunked_semantic``, another class inheriting from
``xsemantic_base`` and defined in ``xtensor/chunk/xchunked_assign.hpp``. It assigns the expression chunk by chunk: for
each chunk, the corresponding part of the rhs is selected with a strided view and assigned to the chunk with the
``noalias`` policy. The policy passed by the caller is not propagated to the chunks.
