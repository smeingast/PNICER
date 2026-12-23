"""Batched linear algebra for stacks of small matrices.

The estimators factor and solve millions of tiny (d <= ~8) symmetric systems.
Generic batched LAPACK routines pay a per-matrix dispatch cost that dominates
at these sizes, so Cholesky factorization and triangular solves are unrolled
into vectorized elementwise operations over the batch dimensions; LAPACK is
used as a fallback for larger dimensions.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "batched_cholesky",
    "solve_lower",
    "solve_upper",
]

_SMALL_DIM_MAX = 8


def _cholesky_small(matrices: np.ndarray, strict: bool = True) -> np.ndarray:
    """Unrolled Cholesky for stacks of small SPD matrices.

    Raises
    ------
    np.linalg.LinAlgError
        If any matrix in the stack is not positive definite. With
        ``strict=False``, factors of such matrices contain NaN instead.
    """
    d = matrices.shape[-1]
    chol = np.zeros_like(matrices)
    for i in range(d):
        s = matrices[..., i, i].copy()
        for k in range(i):
            s -= chol[..., i, k] ** 2
        with np.errstate(invalid="ignore"):
            bad = ~((s > 0) & np.isfinite(s))
        if np.any(bad):
            if strict:
                raise np.linalg.LinAlgError("Matrix stack not positive definite")
            s = np.where(bad, np.nan, s)
        diag = np.sqrt(s)
        chol[..., i, i] = diag
        for j in range(i + 1, d):
            s = matrices[..., j, i].copy()
            for k in range(i):
                s -= chol[..., j, k] * chol[..., i, k]
            chol[..., j, i] = s / diag
    return chol


def _cholesky_each(matrices: np.ndarray) -> np.ndarray:
    """Factor every matrix of an (n, d, d) stack; NaN where not SPD."""
    if matrices.shape[-1] <= _SMALL_DIM_MAX:
        return _cholesky_small(matrices, strict=False)
    chol = np.full(matrices.shape, np.nan)
    for i, matrix in enumerate(matrices):
        try:
            chol[i] = np.linalg.cholesky(matrix)
        except np.linalg.LinAlgError:
            continue
    return chol


def batched_cholesky(matrices: np.ndarray, max_tries: int = 4) -> np.ndarray:
    """Cholesky factorization of a stack of symmetric matrices.

    Matrices that are not positive definite are retried with progressively
    larger diagonal jitter, relative to their own mean diagonal. The other
    matrices of the stack are not affected.

    Parameters
    ----------
    matrices : ndarray, shape (..., d, d)
    max_tries : int
        Number of jitter escalations before giving up.

    Returns
    -------
    ndarray, shape (..., d, d)
        Lower-triangular factors L with ``L @ L.T`` equal to the (possibly
        jittered) input.
    """
    small = matrices.shape[-1] <= _SMALL_DIM_MAX
    factorize = _cholesky_small if small else np.linalg.cholesky
    try:
        return factorize(matrices)
    except np.linalg.LinAlgError:
        pass
    d = matrices.shape[-1]
    stack = matrices.reshape(-1, d, d)
    chol = _cholesky_each(stack)
    todo = np.flatnonzero(~np.isfinite(chol).all(axis=(1, 2)))
    scale = np.mean(np.abs(np.diagonal(stack[todo], axis1=1, axis2=2)), axis=1)
    jitter = 1e-10 * np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
    for _ in range(max_tries):
        trial = _cholesky_each(stack[todo] + jitter[:, None, None] * np.eye(d))
        ok = np.isfinite(trial).all(axis=(1, 2))
        chol[todo[ok]] = trial[ok]
        todo, jitter = todo[~ok], 100.0 * jitter[~ok]
        if not todo.size:
            return chol.reshape(matrices.shape)
    raise np.linalg.LinAlgError(
        f"{todo.size} covariance matrices not positive definite even after jitter"
    )


def solve_lower(chol: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve L x = rhs for stacks of lower-triangular L.

    Parameters
    ----------
    chol : ndarray, shape (..., d, d)
    rhs : ndarray, shape (..., d) or (..., d, r)
        Right-hand side(s); broadcastable against the batch dimensions.

    Returns
    -------
    ndarray with the shape of `rhs`.
    """
    d = chol.shape[-1]
    if d > _SMALL_DIM_MAX:
        if rhs.ndim == chol.ndim - 1:
            return np.linalg.solve(chol, rhs[..., None])[..., 0]
        return np.linalg.solve(chol, rhs)

    matrix_rhs = rhs.ndim == chol.ndim
    out = np.empty(
        np.broadcast_shapes(
            chol.shape[:-2] + (d,) + ((rhs.shape[-1],) if matrix_rhs else ()),
            rhs.shape,
        )
    )
    if matrix_rhs:
        for i in range(d):
            s = rhs[..., i, :] + 0.0
            for k in range(i):
                s = s - chol[..., i, k, None] * out[..., k, :]
            out[..., i, :] = s / chol[..., i, i, None]
    else:
        for i in range(d):
            s = rhs[..., i] + 0.0
            for k in range(i):
                s = s - chol[..., i, k] * out[..., k]
            out[..., i] = s / chol[..., i, i]
    return out


def solve_upper(chol: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve L^T x = rhs for stacks of lower-triangular L (backward pass)."""
    d = chol.shape[-1]
    if d > _SMALL_DIM_MAX:
        upper = np.swapaxes(chol, -1, -2)
        if rhs.ndim == chol.ndim - 1:
            return np.linalg.solve(upper, rhs[..., None])[..., 0]
        return np.linalg.solve(upper, rhs)

    matrix_rhs = rhs.ndim == chol.ndim
    out = np.empty(
        np.broadcast_shapes(
            chol.shape[:-2] + (d,) + ((rhs.shape[-1],) if matrix_rhs else ()),
            rhs.shape,
        )
    )
    if matrix_rhs:
        for i in reversed(range(d)):
            s = rhs[..., i, :] + 0.0
            for k in range(i + 1, d):
                s = s - chol[..., k, i, None] * out[..., k, :]
            out[..., i, :] = s / chol[..., i, i, None]
    else:
        for i in reversed(range(d)):
            s = rhs[..., i] + 0.0
            for k in range(i + 1, d):
                s = s - chol[..., k, i] * out[..., k]
            out[..., i] = s / chol[..., i, i]
    return out
