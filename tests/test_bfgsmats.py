# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 Antoine COLLET

import logging
import sys
import warnings
from collections import deque
from contextlib import nullcontext as does_not_raise
from typing import Any, Deque, Tuple

import numpy as np
import pytest
from lbfgsb import backend as backend_module
from lbfgsb.bfgsmats import (
    LBFGSB_MATRICES,
    _update_lbfgs_matrices_numpy,
    bmv,
    is_update_X_and_G,
    make_X_and_G_respect_strong_wolfe,
    update_lbfgs_matrices,
    update_X_and_G,
)
from lbfgsb.types import NDArrayFloat

from . import fake_cupy

logger: logging.Logger = logging.getLogger("L-BFGS-B")
logger.setLevel(logging.INFO)
logging.info("this is a logging test")


@pytest.mark.parametrize(
    "n, exception",
    (
        (0, pytest.raises(ValueError, match=r"n must be an integer > 0.")),
        (1, does_not_raise()),
        (100, does_not_raise()),
    ),
)
def test_matrices(n: int, exception) -> None:
    with exception:
        LBFGSB_MATRICES(n)


@pytest.mark.parametrize(
    "xk,gk,x_old,g_old,expected",
    (
        (
            np.array([1.0, 1.0]),
            np.array([0.0, 0.0]),
            np.array([1.0, 1.0]),
            np.array([0.0, 0.0]),
            False,
        ),
    ),
)
def test_is_update_X_and_G(
    xk: NDArrayFloat,
    gk: NDArrayFloat,
    x_old: NDArrayFloat,
    g_old: NDArrayFloat,
    expected: bool,
) -> None:
    assert is_update_X_and_G(xk, gk, x_old, g_old) is expected


@pytest.mark.parametrize(
    "xk,gk,X,G,maxcor,expected",
    (
        (
            np.array([1.0, 1.0]),
            np.array([0.0, 0.0]),
            deque([np.array([1.0, 1.0])]),
            deque([np.array([0.0, 0.0])]),
            5,
            False,
        ),
    ),
)
def test_update_X_and_G(
    xk: NDArrayFloat,
    gk: NDArrayFloat,
    X: Deque[NDArrayFloat],
    G: Deque[NDArrayFloat],
    maxcor: int,
    expected: bool,
) -> None:
    assert update_X_and_G(xk, gk, X, G, maxcor) is expected


@pytest.mark.parametrize(
    "X,G,expected",
    (
        (
            deque([np.array([1.0, 1.0]), np.array([1.0, 1.0])]),
            deque([np.array([0.0, 0.0]), np.array([0.0, 0.0])]),
            (deque([np.array([1.0, 1.0])]), deque([np.array([0.0, 0.0])])),
        ),
    ),
)
def test_make_X_and_G_respect_strong_wolfe(
    X: Deque[NDArrayFloat],
    G: Deque[NDArrayFloat],
    expected: Tuple[Deque[NDArrayFloat], Deque[NDArrayFloat]],
) -> None:
    np.testing.assert_allclose(
        make_X_and_G_respect_strong_wolfe(X, G, logger=logger), expected
    )


def random_triangular(
    n: int,
    seed: int = 0,
) -> Tuple[NDArrayFloat, NDArrayFloat]:
    """Generate random triangular LU factorizations."""
    rng = np.random.default_rng(seed)

    L = rng.standard_normal((n, n))
    L = np.tril(L)
    np.fill_diagonal(L, np.abs(np.diag(L)) + 1.0)

    U = rng.standard_normal((n, n))
    U = np.triu(U)
    np.fill_diagonal(U, np.abs(np.diag(U)) + 1.0)

    return L, U


@pytest.mark.parametrize("n", [1, 2, 5, 10, 20, 40])
def test_bmv(n: int) -> None:
    """The product must be the solution of L @ U @ x = v."""
    L, U = random_triangular(n, seed=n)
    v: NDArrayFloat = np.random.default_rng(n).standard_normal(n)
    out: NDArrayFloat = bmv((L, U), v)

    # The matrices are ill-conditioned: the error on x depends on the version of LAPACK
    # and on the processor, but the residuals are always of the order of the rounding
    # errors made when computing them.
    scale = np.abs(L) @ (np.abs(U) @ np.abs(out)) + np.abs(v)
    assert (np.abs(L @ (U @ out) - v) <= 1e-14 * n * scale).all()


@pytest.mark.parametrize("maxcor", (1, 3))
def test_update_lbfgs_matrices_numpy_f_order_and_parity(
    maxcor: int, monkeypatch: Any
) -> None:
    """Verify F-contiguous NumPy S/Y updates match the generic backend."""
    monkeypatch.setattr(backend_module, "_REGISTRY", [*backend_module._REGISTRY])
    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)
    backend_module.register_backend(backend_module._make_cupy_backend())

    n = 12
    rng = np.random.default_rng(123 + maxcor)
    # Build steps with strictly positive curvature s^T y > 0 via SPD matrix A
    A = np.diag(np.linspace(1.0, 5.0, n))
    xs = [rng.standard_normal(n) for _ in range(maxcor + 3)]
    gs = [A @ x for x in xs]

    mats_np = LBFGSB_MATRICES(n)
    np.testing.assert_equal(mats_np.S.flags.f_contiguous, True)
    np.testing.assert_equal(mats_np.Y.flags.f_contiguous, True)
    mats_cp = LBFGSB_MATRICES(n, like=fake_cupy.asarray(xs[0]))

    X_np: Deque[Any] = deque([xs[0]])
    G_np: Deque[Any] = deque([gs[0]])
    X_cp: Deque[Any] = deque([fake_cupy.asarray(xs[0])])
    G_cp: Deque[Any] = deque([fake_cupy.asarray(gs[0])])

    for step in range(1, len(xs)):
        force = step == len(xs) - 1
        mats_np = update_lbfgs_matrices(
            xs[step],
            gs[step],
            X_np,
            G_np,
            maxcor,
            mats_np,
            is_force_update=force,
            is_check_factorization=True,
        )
        mats_cp = update_lbfgs_matrices(
            fake_cupy.asarray(xs[step]),
            fake_cupy.asarray(gs[step]),
            X_cp,
            G_cp,
            maxcor,
            mats_cp,
            is_force_update=force,
        )
        np.testing.assert_equal(mats_np.S.flags.f_contiguous, True)
        np.testing.assert_equal(mats_np.Y.flags.f_contiguous, True)
        np.testing.assert_allclose(
            mats_np.S, fake_cupy.asnumpy(mats_cp.S), rtol=1e-13, atol=1e-13
        )
        np.testing.assert_allclose(
            mats_np.Y, fake_cupy.asnumpy(mats_cp.Y), rtol=1e-13, atol=1e-13
        )
        np.testing.assert_allclose(mats_np.STS, mats_cp.STS, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(mats_np.STY, mats_cp.STY, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(mats_np.YTY, mats_cp.YTY, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(mats_np.theta, mats_cp.theta, rtol=1e-13, atol=1e-13)


def test_bfgsmats_extreme_scale_no_runtime_warning() -> None:
    """Verify extreme-scale BFGS matrix updates emit zero RuntimeWarnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("error", RuntimeWarning)

        # Elementwise subtract overflow and dot overflow in is_update_X_and_G
        is_update_X_and_G(
            np.array([1e308, 0.0]),
            np.array([1e308, 0.0]),
            np.array([-1e308, 0.0]),
            np.array([-1e308, 0.0]),
        )
        is_update_X_and_G(
            np.array([1e200, 1e200]),
            np.array([1e200, 1e200]),
            np.array([0.0, 0.0]),
            np.array([0.0, 0.0]),
        )

        # Force-update branch (m=1 and m=2): elementwise subtract & matmul overflow
        mats_force = LBFGSB_MATRICES(2)
        X1: Deque[Any] = deque([np.array([-1e308, 0.0]), np.array([1e308, 0.0])])
        G1: Deque[Any] = deque([np.array([-1e308, 0.0]), np.array([1e308, 0.0])])
        _update_lbfgs_matrices_numpy(X1, G1, 1, 2, mats_force, is_force_update=True)
        np.testing.assert_equal(bool(np.isinf(mats_force.S[0, 0])), True)

        X2: Deque[Any] = deque(
            [
                np.array([-1e308, 0.0]),
                np.array([1e308, 0.0]),
                np.array([1e308, 1.0]),
            ]
        )
        G2: Deque[Any] = deque(
            [
                np.array([0.0, 0.0]),
                np.array([1.0, 0.0]),
                np.array([1.0, 1.0]),
            ]
        )
        _update_lbfgs_matrices_numpy(X2, G2, 2, 2, mats_force, is_force_update=True)
        np.testing.assert_equal(bool(np.isinf(mats_force.STS[0, 0])), True)

        # End-to-end update_lbfgs_matrices with force-update subtract & dot overflow
        mats_e2e = LBFGSB_MATRICES(2)
        with pytest.raises(np.linalg.LinAlgError):
            update_lbfgs_matrices(
                np.array([1e308, 1.0]),
                np.array([1.0, 1.0]),
                deque(X2),
                deque(G2),
                maxcor=3,
                mats=mats_e2e,
                is_force_update=True,
            )
        with pytest.raises(np.linalg.LinAlgError):
            update_lbfgs_matrices(
                np.array([1e308, 0.0]),
                np.array([1e308, 0.0]),
                deque(X1),
                deque(G1),
                maxcor=3,
                mats=LBFGSB_MATRICES(2),
                is_force_update=True,
            )

        # Incremental branch (use_factor=True): elementwise subtract & dot overflow
        mats_inc = LBFGSB_MATRICES(2)
        X_inc: Deque[Any] = deque([np.array([0.0, 0.0])])
        G_inc: Deque[Any] = deque([np.array([0.0, 0.0])])
        mats_inc = update_lbfgs_matrices(
            np.array([1.0, 0.0]),
            np.array([1.0, 0.0]),
            X_inc,
            G_inc,
            maxcor=3,
            mats=mats_inc,
            is_force_update=False,
        )
        X_inc_over: Deque[Any] = deque(
            [np.array([0.0, 0.0]), np.array([-1e308, 0.0]), np.array([1e308, 1.0])]
        )
        G_inc_over: Deque[Any] = deque(
            [np.array([0.0, 0.0]), np.array([-1e308, 0.0]), np.array([1e308, 1.0])]
        )
        _update_lbfgs_matrices_numpy(
            X_inc_over, G_inc_over, 2, 2, mats_inc, is_force_update=False
        )
        np.testing.assert_equal(bool(np.isinf(mats_inc.S[0, -1])), True)

        # End-to-end incremental update with 1e200 dot overflow -> clean LinAlgError
        mats_inc2 = LBFGSB_MATRICES(2)
        X_inc2: Deque[Any] = deque([np.array([0.0, 0.0])])
        G_inc2: Deque[Any] = deque([np.array([0.0, 0.0])])
        mats_inc2 = update_lbfgs_matrices(
            np.array([1.0, 0.0]),
            np.array([1.0, 0.0]),
            X_inc2,
            G_inc2,
            maxcor=3,
            mats=mats_inc2,
            is_force_update=False,
        )
        with pytest.raises(np.linalg.LinAlgError):
            update_lbfgs_matrices(
                np.array([1.0, 1e200]),
                np.array([1.0, 1e100]),
                X_inc2,
                G_inc2,
                maxcor=3,
                mats=mats_inc2,
                is_force_update=False,
            )

    np.testing.assert_equal(len(caught), 0)
