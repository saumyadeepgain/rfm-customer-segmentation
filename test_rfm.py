import unittest

import pandas as pd

from rfm_segmentation import compute_rfm


class CustomerMetricsTest(unittest.TestCase):
    def setUp(self):
        self.lines = pd.DataFrame(
            [
                [27, "A", "2020-02-01 18:00", 1, 4],
                [27, "A", "2020-02-01 18:00", 3, 2],
                [27, "B", "2020-02-02 23:00", 1, 5],
                [84, "C", "2020-02-03 08:00", 1, 6],
            ],
            columns=["CustomerID", "InvoiceNo", "InvoiceDate", "Quantity", "UnitPrice"],
        )

    def test_multiple_lines_are_one_order(self):
        customer = compute_rfm(self.lines).loc[27]
        self.assertEqual(customer.Frequency, 2)
        self.assertEqual(customer.MonetaryValue, 15)
        self.assertNotIn("TotalSum", self.lines)

    def test_recency_uses_calendar_days(self):
        result = compute_rfm(self.lines)
        self.assertEqual(result.Recency.to_dict(), {27: 2, 84: 1})
