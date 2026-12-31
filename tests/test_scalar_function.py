# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 Antoine COLLET

import re
from contextlib import nullcontext as does_not_raise

import numpy as np
import pytest
from lbfgsb.benchmarks import rosenbrock, rosenbrock_grad
from lbfgsb.scalar_function import (
    FD_METHODS,
    MemoizedObjectiveAndGradient,
    ScalarFunction,
    prepare_scalar_function,
)

from .conftest import Library


@pytest.mark.parametrize(
    "grad, exception",
    (
        (rosenbrock_grad, does_not_raise()),
        ("2-point", does_not_raise()),
        ("3-point", does_not_raise()),
        ("cs", does_not_raise()),
        (
            None,
            pytest.raises(
                ValueError,
                match=re.escape(
                    f"`grad` must be either callable or one of {FD_METHODS}."
                ),
            ),
        ),
        (
            "something_weird",
            pytest.raises(
                ValueError,
                match=re.escape(
                    f"`grad` must be either callable or one of {FD_METHODS}."
                ),
            ),
        ),
    ),
)
def test_ScalarFunction(grad, exception) -> None:
    with exception:
        ScalarFunction(rosenbrock, np.array([0.0, 5.0]), grad, 0.1, (-9.0, 9.0), 0.1)


@pytest.mark.parametrize(
    "jac, exception",
    (
        (rosenbrock_grad, does_not_raise()),
        ("2-point", does_not_raise()),
        ("3-point", does_not_raise()),
        ("cs", does_not_raise()),
        (None, does_not_raise()),
        (
            "something_weird",
            pytest.raises(
                ValueError,
                match=(
                    "jac must be callable, bool, None, or one of"
                    " ['2-point', '3-point', 'cs']."
                ),
            ),
        ),
    ),
)
def test_scalar_function(jac, exception) -> None:
    with exception:
        sf = prepare_scalar_function(rosenbrock, np.array([0.0, 5.0]), jac)
        sf.fun(np.array([0.0, 10.0]))
        sf.grad(np.array([12.0, 10.0]))


def test_scalar_function_numpy() -> None:
    def wrapper(x):
        return np.array(rosenbrock(x))

    sf = prepare_scalar_function(wrapper, np.array([0.0, 5.0]), "cs")
    sf.fun(np.array([0.0, 10.0]))


def test_scalar_function_str() -> None:
    def wrapper(x):
        return [[2.0], []]

    sf = prepare_scalar_function(wrapper, np.array([0.0, 5.0]), "cs")
    with pytest.raises(
        ValueError,
        match="The user-provided objective function must return a scalar value.",
    ):
        sf.fun(np.array([0.0, 10.0]))


def test_memoized_and_jac_true_grad_before_fun() -> None:
    """Test MemoizedObjectiveAndGradient directly and grad-before-fun with jac=True."""
    calls = 0

    def fg(x):
        nonlocal calls
        calls += 1
        f = float(np.sum(x * x))
        g = 2.0 * x
        x[0] = -999.0  # ensure caller's x is protected
        return f, g

    memo = MemoizedObjectiveAndGradient(fg)
    x0 = np.array([1.0, 2.0])
    np.testing.assert_equal(memo.fun(x0), 5.0)
    np.testing.assert_array_equal(memo.grad(x0), [2.0, 4.0])
    np.testing.assert_equal(calls, 1)
    np.testing.assert_equal(x0[0], 1.0)

    # Calling grad() before fun() on prepare_scalar_function(..., jac=True)
    calls = 0
    sf = prepare_scalar_function(fg, x0, jac=True)
    g = sf.grad(x0)
    np.testing.assert_array_equal(g, [2.0, 4.0])
    np.testing.assert_equal((sf.nfev, sf.ngev, calls), (0, 1, 1))
    np.testing.assert_equal(x0[0], 1.0)
    f = sf.fun(x0)
    np.testing.assert_equal(f, 5.0)
    np.testing.assert_equal((sf.nfev, sf.ngev, calls), (1, 1, 1))


def test_jac_true_caching_invalidation_and_errors(lib: Library) -> None:
    """Verify jac=True pending cache, point invalidation, and error handling."""
    calls = 0

    def fg(x):
        nonlocal calls
        calls += 1
        x_np = lib.asnumpy(x)
        f = float(np.sum(x_np * x_np))
        g = lib.asarray(2.0 * x_np)
        return f, g

    x0 = lib.asarray(np.array([1.0, 2.0]))
    sf = prepare_scalar_function(fg, x0, jac=True)

    f0, g0 = sf.fun_and_grad(x0)
    np.testing.assert_equal(f0, 5.0)
    np.testing.assert_array_equal(lib.asnumpy(g0), [2.0, 4.0])
    np.testing.assert_equal((sf.nfev, sf.ngev, calls), (1, 1, 1))

    # Re-evaluating at the same point uses cached values without calling fg
    f0_again, g0_again = sf.fun_and_grad(x0)
    np.testing.assert_equal(f0_again, 5.0)
    np.testing.assert_array_equal(lib.asnumpy(g0_again), [2.0, 4.0])
    np.testing.assert_equal((sf.nfev, sf.ngev, calls), (1, 1, 1))

    # Evaluate fun(x1) (populates pending g for x1), then move directly to x2
    x1 = lib.asarray(np.array([3.0, 4.0]))
    np.testing.assert_equal(sf.fun(x1), 25.0)
    np.testing.assert_equal((sf.nfev, sf.ngev, calls), (2, 1, 2))

    x2 = lib.asarray(np.array([5.0, 6.0]))
    g2 = sf.grad(x2)
    np.testing.assert_array_equal(lib.asnumpy(g2), [10.0, 12.0])
    np.testing.assert_equal((sf.nfev, sf.ngev, calls), (2, 2, 3))
    np.testing.assert_equal(sf.fun(x2), 61.0)
    np.testing.assert_equal((sf.nfev, sf.ngev, calls), (3, 2, 3))

    # Non-scalar objective return with jac=True raises ValueError and preserves
    # single-eval parity across repeated calls at the same point.
    bad_calls = 0

    def bad_fg(x):
        nonlocal bad_calls
        bad_calls += 1
        return np.array([1.0, 2.0]), x

    sf_bad = prepare_scalar_function(bad_fg, x0, jac=True)
    for _ in range(2):
        with pytest.raises(
            ValueError,
            match="The user-provided objective function must return a scalar value.",
        ):
            sf_bad.fun(x0)
    np.testing.assert_equal(bad_calls, 1)


def test_jac_true_mutation_isolation_and_none_sentinel() -> None:
    """Verify caller/workspace mutation isolation and None-objective sentinel parity."""
    # 1. Caller in-place mutation of x between fun -> grad and fun_and_grad calls
    calls = 0

    def fg(x):
        nonlocal calls
        calls += 1
        return float(np.sum(x * x)), 2.0 * x

    x = np.array([1.0, 2.0])
    sf = prepare_scalar_function(fg, x, jac=True)
    np.testing.assert_equal(sf.fun(x), 5.0)
    x[0] = 3.0
    np.testing.assert_array_equal(sf.grad(x), [6.0, 4.0])
    np.testing.assert_equal(calls, 2)

    f1, g1 = sf.fun_and_grad(x)
    np.testing.assert_equal(f1, 13.0)
    np.testing.assert_array_equal(g1, [6.0, 4.0])
    np.testing.assert_equal(calls, 2)
    x[0] = 4.0
    f2, g2 = sf.fun_and_grad(x)
    np.testing.assert_equal(f2, 20.0)
    np.testing.assert_array_equal(g2, [8.0, 4.0])
    np.testing.assert_equal(calls, 3)

    # 2. Caller in-place mutation of returned grad does not corrupt cached self.g
    g2[0] = -999.0
    np.testing.assert_array_equal(sf.grad(x), [8.0, 4.0])
    np.testing.assert_equal(calls, 3)

    # 3. Workspace-reusing fg cannot overwrite previously returned gradients
    buf = np.empty(2)

    def fg_workspace(arr):
        buf[:] = 2.0 * arr
        return float(np.sum(arr * arr)), buf

    sf_ws = prepare_scalar_function(fg_workspace, np.array([1.0, 2.0]), jac=True)
    _, g_a = sf_ws.fun_and_grad(np.array([1.0, 2.0]))
    _, g_b = sf_ws.fun_and_grad(np.array([3.0, 4.0]))
    np.testing.assert_array_equal(g_a, [2.0, 4.0])
    np.testing.assert_array_equal(g_b, [6.0, 8.0])

    # 4. Returning (None, g) evaluates fg only once across grad() then fun()
    none_calls = 0

    def fg_none(arr):
        nonlocal none_calls
        none_calls += 1
        return None, 2.0 * arr

    x0 = np.array([1.0, 2.0])
    sf_none = prepare_scalar_function(fg_none, x0, jac=True)
    np.testing.assert_array_equal(sf_none.grad(x0), [2.0, 4.0])
    np.testing.assert_equal(none_calls, 1)
    for _ in range(2):
        with pytest.raises(
            ValueError,
            match="The user-provided objective function must return a scalar value.",
        ):
            sf_none.fun(x0)
    np.testing.assert_equal(none_calls, 1)
