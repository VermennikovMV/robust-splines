import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.interpolate import CubicSpline, make_smoothing_spline

from data import DELTA, GRID, LAM, sample, truth
from spline import fit


class SplineTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([0, 0.12, 0.3, 1, 2, 2.1, 3.8, 5.1, 6])
        self.y = np.sin(self.x)
        self.y[3] += 3
        self.grid = np.linspace(0, 6, 101)

    def test_three_nodes(self):
        model = fit([0, 1, 2], [0, 10, 0], lam=1, delta=1)
        first, second = model.history[:2]
        self.assertIsNone(first.change)
        assert_allclose(first.values, [3, 4, 3])
        assert_allclose(second.weights, [1/3, 1/6, 1/3])
        assert_allclose(second.values, [45/23, 50/23, 45/23])

        self.assertTrue(model.converged)
        self.assertLessEqual(model.history[-1].change, 1e-8)
        assert_allclose(model.values, [1/2, 2/3, 1/2])
        assert_allclose(model.weights, [1, 3/28, 1])
        assert_allclose(model.second, [0, -1/2, 0])
        self.assertAlmostEqual(model.history[-1].objective, 55/6)
        costs = [step.objective for step in model.history]
        self.assertTrue(np.all(np.diff(costs) <= 1e-12))

    def test_straight_line(self):
        model = fit(self.x, 3 * self.x - 1, lam=10, delta=0.1)
        assert_allclose(model(self.grid), 3 * self.grid - 1, atol=1e-12)
        assert_allclose(model.second, 0, atol=1e-12)

    def test_interpolation(self):
        model = fit(self.x, self.y, lam=0)
        reference = CubicSpline(self.x, self.y, bc_type="natural")
        assert_allclose(model(self.x), self.y)
        assert_allclose(model(self.grid), reference(self.grid), atol=1e-12)

    def test_scipy_on_nonuniform_grid(self):
        for delta in (None, 0.2):
            with self.subTest(delta=delta):
                model = fit(self.x, self.y, lam=0.04, delta=delta)
                reference = make_smoothing_spline(self.x, self.y, w=model.weights, lam=0.04)
                self.assertTrue(model.converged)
                assert_allclose(model(self.grid), reference(self.grid), rtol=0, atol=1e-11)
                assert_allclose(model.second, reference(self.x, 2), rtol=0, atol=1e-11)

    def test_iteration_limit(self):
        model = fit(self.x, self.y, lam=1, delta=0.1, max_iter=1)
        self.assertFalse(model.converged)
        assert_allclose(model.weights, 1)
        assert_allclose(model.values, fit(self.x, self.y, lam=1).values)

    def test_report(self):
        x, y, _ = sample()
        for delta, expected in [(None, 0.17857309), (DELTA, 0.04487128)]:
            model = fit(x, y, LAM, delta)
            self.assertTrue(model.converged)
            rmse = np.sqrt(np.mean((model(GRID) - truth(GRID))**2))
            self.assertAlmostEqual(rmse, expected, places=7)
            ref = make_smoothing_spline(x, y, w=model.weights, lam=LAM)
            diff = np.max(np.abs(model(GRID) - ref(GRID)))
            self.assertLess(diff, 1e-11)

            # В точке минимума λ, умноженное на скачок S‴, равно ψ(y − z).
            cubic = CubicSpline(x, model.values, bc_type="natural")
            third = cubic((x[1:] + x[:-1]) / 2, 3)
            jumps = np.diff(np.r_[0, third, 0])
            psi = y - model.values
            if delta is not None:
                psi = np.clip(psi, -delta, delta)
            residual = np.max(np.abs(psi - LAM * jumps))
            self.assertLess(residual, 1e-8)
            name = "МНК" if delta is None else "Хьюбер"
            print(f"{name}: расхождение со SciPy {diff:.3e}, невязка {residual:.3e}")

    def test_repeated_node(self):
        with self.assertRaises(ValueError):
            fit([0, 1, 1], [1, 2, 3], lam=1)


if __name__ == "__main__":
    unittest.main()
