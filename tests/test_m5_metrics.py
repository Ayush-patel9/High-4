import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from m5_metrics import point_metrics, stocking_metrics, stock_quantity


class MetricConventionTest(unittest.TestCase):
    def test_row_errors_shortage_and_excess_reconcile(self):
        actual = np.array([0, 10], dtype=np.float32)
        predicted = np.array([5, 5], dtype=np.float32)
        point = point_metrics(actual, predicted)
        stock = stocking_metrics(actual, predicted)
        self.assertEqual(point["wape"], 1)
        self.assertEqual(stock["understock_units"], 5)
        self.assertEqual(stock["overstock_units"], 5)
        self.assertEqual(stock["nsc"], 1.5)
        self.assertEqual(point["absolute_error"], stock["understock_units"] + stock["overstock_units"])

    def test_zero_sales_keeps_totals_and_undefined_ratios(self):
        point = point_metrics([0, 0], [1, 2])
        stock = stocking_metrics([0, 0], [1, 2])
        self.assertEqual(point["absolute_error"], 3)
        self.assertIsNone(point["wape"])
        self.assertEqual(stock["overstock_units"], 3)
        self.assertIsNone(stock["nsc"])

    def test_operational_rounding_is_separate_from_continuous_forecast(self):
        predicted = np.array([-0.2, 0, 0.2, 2.0, 2.3])
        original = predicted.copy()
        np.testing.assert_array_equal(stock_quantity(predicted), [0, 0, 1, 2, 3])
        np.testing.assert_array_equal(stock_quantity(predicted, 0.25), [1, 1, 1, 3, 3])
        np.testing.assert_array_equal(predicted, original)

    def test_invalid_values_and_shapes_are_rejected(self):
        for actual, prediction in (([1], [1, 2]), ([1], [float("nan")]), ([-1], [0]), ([0.5], [1])):
            with self.subTest(actual=actual, prediction=prediction), self.assertRaises(ValueError):
                point_metrics(actual, prediction)
        with self.assertRaises(ValueError):
            stocking_metrics([1], [1], float("inf"), 1)
        with self.assertRaises(ValueError):
            stock_quantity([1], -1)
