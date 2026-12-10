# Exact residual certificates

Compute an exact Euclidean least-squares solution for a rational matrix,
and verify its optimality independently. Python 3.9+, standard library only.
Copy `exact_residual.py` into your project, or import it from this checkout.

```python
from fractions import Fraction
from exact_residual import solve, verify

A = [[1, 2], [1, 2], [1, 2]]  # second column is dependent
b = [1, 2, 4]
proof = solve(A, b)
assert proof.x == (Fraction(7, 3), 0)
assert proof.squared_error == Fraction(14, 3)
assert verify(A, b, proof)
```

- `solve(A, b, *, n_columns=None)` consumes a rectangular row iterable and
  a target iterable. Entries may be `int` or `fractions.Fraction`. Floats
  and booleans are deliberately rejected. Pass `n_columns` to retain width
  for a zero-row matrix; its default width is zero.
- `Certificate(x, residual, squared_error)` is immutable. Its vector fields
  are tuples. `verify(A, b, certificate, *, n_columns=None)` returns false
  for invalid certificates; a malformed matrix or target raises.
- Supports inconsistent, rank-deficient, wide, tall, zero-column, and empty
  systems. It neither chooses the minimum-norm minimizer nor computes a
  numerical approximation. The residual is unique, but minimizers need not
  be. The solver uses zero coefficients for dependent columns.

The solver forms an exact orthogonal basis of the column space while
tracking preimages in the original pivot columns. The verifier only checks
`r = b - Ax`, `A^T r = 0`, and `squared_error = r^T r`. For any
alternative (x+h), its squared error is `||r - Ah||² = ||r||² + ||Ah||²`;
orthogonality makes the cross term vanish. This proves global optimality.

For (m) rows, (n) columns, and rank (k), the solver uses
(O(mnk + nk² + mn)) rational operations (for nonempty matrices) and
(O(mn + mk + k² + m + n)) auxiliary rational storage including copied
input. Verification takes (O(mn + m + n)) operations. Integer bit growth
can be significant; this is an exact reference tool, not a replacement for a
numerical solver on large dense matrices.

Run `python3 -m unittest discover -s tests -v`. MIT licensed.
