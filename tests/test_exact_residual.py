import os
import random
import unittest
from dataclasses import replace
from fractions import Fraction as F

from exact_residual import Certificate, solve, verify


def normal_equation_residual(a, b, n):
    """Independent, exact Gauss–Jordan oracle for A^T A x = A^T b."""
    columns = [[F(row[j]) for row in a] for j in range(n)]
    matrix = [
        [sum((u * v for u, v in zip(col, other)), F(0)) for other in columns]
        + [sum((u * v for u, v in zip(col, b)), F(0))]
        for col in columns
    ]
    pivots = []
    for j in range(n):
        p = len(pivots)
        choices = [i for i in range(p, n) if matrix[i][j]]
        if not choices:
            continue
        i = choices[-1]
        matrix[i], matrix[p] = matrix[p], matrix[i]
        divisor = matrix[p][j]
        matrix[p] = [z / divisor for z in matrix[p]]
        for i in range(n):
            if i != p:
                scale = matrix[i][j]
                matrix[i] = [x - scale * y for x, y in zip(matrix[i], matrix[p])]
        pivots.append(j)
    x = [F(0)] * n
    for k, j in enumerate(pivots):
        x[j] = matrix[k][-1]
    return tuple(v - sum((p * q for p, q in zip(row, x)), F(0)) for row, v in zip(a, b))


class ExactResidualTests(unittest.TestCase):
    def test_readme_example(self):
        a, b = [[1, 2], [1, 2], [1, 2]], [1, 2, 4]
        c = solve(a, b)
        self.assertEqual(c.x, (F(7, 3), F(0)))
        self.assertEqual(c.squared_error, F(14, 3))
        self.assertTrue(verify(a, b, c))

    def test_dimension_boundaries(self):
        for a, b, n, expected in (
            ([], [], 0, 0),
            ([], [], 5, 0),
            ([[], [], []], [2, -5, 9], 0, 110),
            ([[0, 0]], [5], 2, 25),
            ([[0, 2, 7]], [5], 3, 0),
            ([[1], [3], [-7]], [3, 9, -21], 1, 0),
        ):
            with self.subTest(a=a, n=n):
                c = solve(a, b, n_columns=n)
                self.assertEqual((len(c.x), len(c.residual)), (n, len(b)))
                self.assertEqual(c.squared_error, expected)
                self.assertTrue(verify(a, b, c, n_columns=n))

    def test_generator_inputs_and_nonpivot_columns(self):
        def matrix():
            return (iter(row) for row in [[0, 1, 2], [0, 1, 2], [0, 1, 2]])

        c = solve(matrix(), iter([F(1, 2), 2, 3]))
        self.assertEqual(c.x, (F(0), F(11, 6), F(0)))
        self.assertTrue(verify(matrix(), iter([F(1, 2), 2, 3]), c))

    def test_equally_optimal_noncanonical_is_valid(self):
        a, b = [[1, 2], [1, 2]], [1, 3]
        c = solve(a, b)
        self.assertTrue(verify(a, b, replace(c, x=(F(0), F(1)))))
        self.assertFalse(verify(a, b, Certificate((0, 0), (1, 3), 10)))

    def test_bad_certificates(self):
        a, b = [[1, 2], [1, 2]], [1, 3]
        c = solve(a, b)
        bogus = [
            None, 0, list(c.x), object.__new__(Certificate),
            replace(c, x=(F(1),)), replace(c, x=[F(2), 0]),
            replace(c, x=(True, 0)), replace(c, x=(2.0, 0)),
            replace(c, x=(F(2), F(1))), replace(c, residual=(F(0), F(0))),
            replace(c, residual=(F(-1), None)), replace(c, residual=[-1, 1]),
            replace(c, squared_error=-2), replace(c, squared_error=2.0),
        ]
        for fake in bogus:
            self.assertFalse(verify(a, b, fake), fake.__class__)
        self.assertFalse(verify(a, [2, 4], c))

    def test_bad_inputs(self):
        for a, b, n, error in (
            ([[1], [1, 0]], [2, 3], None, ValueError),
            ([[1]], [], None, ValueError),
            ([[1]], [3], 2, ValueError),
            ([], [], True, ValueError),
            ([], [], -2, ValueError),
            ([[True]], [3], None, TypeError),
            ([[1]], [0.5], None, TypeError),
        ):
            with self.assertRaises(error):
                solve(a, b, n_columns=n)
            with self.assertRaises(error):
                verify(a, b, None, n_columns=n)

    def test_high_bit_length(self):
        q = 2**512
        a = [[q, 2*q], [q + 1, 2*(q+1)], [q - 1, 2*(q-1)]]
        b = [F(1, q+1), F(q, q-1), 0]
        c = solve(a, b)
        self.assertTrue(verify(a, b, c))
        self.assertEqual(c.residual, normal_equation_residual(a, b, 2))

    def test_randomized_normal_equations_and_perturbations(self):
        rng = random.Random(int(os.environ.get("EXACT_RESIDUAL_TEST_SEED", "701")))
        rat = lambda: F(rng.randint(-9, 9), rng.randint(1, 7))
        for k in range(1000):
            m, n = rng.randrange(8), rng.randrange(8)
            if k % 2:
                # A product with a variable inner rank forces dependencies.
                width = rng.randrange(min(m, n) + 1)
                left = [[rat() for _ in range(width)] for _ in range(m)]
                right = [[rat() for _ in range(n)] for _ in range(width)]
                a = [[sum((left[i][z] * right[z][j] for z in range(width)), F(0))
                      for j in range(n)] for i in range(m)]
            else:
                a = [[rat() for _ in range(n)] for _ in range(m)]
            b = [rat() for _ in range(m)]
            c = solve(a, b, n_columns=n)
            self.assertTrue(verify(a, b, c, n_columns=n))
            self.assertEqual(c.residual, normal_equation_residual(a, b, n))
            h = [rat() for _ in range(n)]
            delta = [sum((aij*hj for aij, hj in zip(row, h)), F(0)) for row in a]
            self.assertEqual(sum((ri-di)**2 for ri, di in zip(c.residual, delta)),
                             c.squared_error + sum(di**2 for di in delta))


if __name__ == "__main__":
    unittest.main()
