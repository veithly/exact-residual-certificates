"""Compute and verify Euclidean least-squares certificates over the rationals."""

from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Optional, Tuple, Union

Rational = Union[int, Fraction]
Matrix = Iterable[Iterable[Rational]]
Vector = Iterable[Rational]
ExactVector = Tuple[Fraction, ...]
ZERO = Fraction(0)
ONE = Fraction(1)

__all__ = ["Certificate", "solve", "verify"]


@dataclass(frozen=True)
class Certificate:
    """An exact candidate x, residual b - Ax, and squared residual norm.

    Rank-deficient systems can have several optimal x; the residual and its
    squared norm are unique. A certificate makes no claim about rank.
    """

    x: ExactVector
    residual: ExactVector
    squared_error: Fraction


def _fraction(value: Rational) -> Fraction:
    if type(value) is int:
        return Fraction(value)
    if type(value) is Fraction:
        return value
    raise TypeError("entries must be int or fractions.Fraction (not bool or float)")


def _vector(values: Vector) -> ExactVector:
    return tuple(_fraction(value) for value in values)


def _problem(A: Matrix, b: Vector, n_columns: Optional[int]):
    if n_columns is not None and (type(n_columns) is not int or n_columns < 0):
        raise ValueError("n_columns must be a nonnegative integer")
    rows = tuple(_vector(row) for row in A)
    target = _vector(b)
    n = len(rows[0]) if rows else (0 if n_columns is None else n_columns)
    if n_columns is not None and n != n_columns:
        raise ValueError("n_columns disagrees with the matrix width")
    if any(len(row) != n for row in rows):
        raise ValueError("matrix rows must all have the same width")
    if len(target) != len(rows):
        raise ValueError("target length must equal the number of rows")
    return rows, target, n


def _dot(left, right):
    return sum((a * b for a, b in zip(left, right)), ZERO)


def solve(A: Matrix, b: Vector, *, n_columns: Optional[int] = None) -> Certificate:
    """Return one exact minimizer of ||b - Ax||² and its certificate.

    A is a rectangular sequence of row iterables; b is a target iterable.
    Both are consumed once. Set n_columns explicitly to retain a nonzero
    column count when A has no rows. Non-pivot columns of x are set to zero.
    Exact arithmetic costs can grow with input size and coefficient bit length.
    """
    rows, target, n = _problem(A, b, n_columns)
    m = len(rows)
    # Orthogonal copies of pivot columns and their coordinates in the
    # original pivot columns. The latter stay triangular by construction.
    basis = []
    pivots = []
    coords = [ZERO] * n
    residual = list(target)

    for j in range(n):
        if len(basis) == m:
            break
        col = [row[j] for row in rows]
        lift = [ZERO] * len(basis) + [ONE]
        for orthogonal, preimage, norm in basis:
            factor = _dot(col, orthogonal) / norm
            if factor:
                col = [a - factor * b for a, b in zip(col, orthogonal)]
                for i, coefficient in enumerate(preimage):
                    lift[i] -= factor * coefficient
        if not any(col):
            continue
        norm = _dot(col, col)
        basis.append((col, lift, norm))
        pivots.append(j)
        factor = _dot(residual, col) / norm
        if factor:
            residual = [a - factor * b for a, b in zip(residual, col)]
            for k, coefficient in zip(pivots, lift):
                coords[k] += factor * coefficient
    return Certificate(tuple(coords), tuple(residual), _dot(residual, residual))


def verify(
    A: Matrix, b: Vector, certificate: object, *, n_columns: Optional[int] = None
) -> bool:
    """Check dimensions, residual, objective, and exact orthogonality.

    A malformed problem raises the same exceptions as solve. An invalid or
    malformed certificate returns False. Verification does not call solve.
    """
    rows, target, n = _problem(A, b, n_columns)
    if type(certificate) is not Certificate:
        return False
    if type(getattr(certificate, "x", None)) is not tuple or type(
        getattr(certificate, "residual", None)
    ) is not tuple:
        return False
    if len(certificate.x) != n or len(certificate.residual) != len(rows):
        return False
    try:
        x = _vector(certificate.x)
        r = _vector(certificate.residual)
        error = _fraction(getattr(certificate, "squared_error", None))
    except TypeError:
        return False

    # Verify primal feasibility and all normal equations on the original
    # matrix, not only the pivot columns selected by the solver.
    if any(ri != bi - _dot(row, x) for row, bi, ri in zip(rows, target, r)):
        return False
    if error != _dot(r, r):
        return False
    return all(_dot(column, r) == ZERO for column in zip(*rows))
