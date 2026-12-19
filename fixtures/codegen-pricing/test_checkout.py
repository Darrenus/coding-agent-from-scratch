import unittest

from checkout import total


class CheckoutTests(unittest.TestCase):
    def test_small_order_pays_shipping(self):
        self.assertEqual(total([5000]), 5800)

    def test_free_shipping_starts_at_80(self):
        self.assertEqual(total([8000]), 8000)
        self.assertEqual(total([7999]), 8799)

    def test_middle_tier(self):
        self.assertEqual(total([10000]), 9500)

    def test_top_tier_is_20_percent(self):
        self.assertEqual(total([30000, 20000]), 40000)

    def test_two_coupons_allowed(self):
        self.assertEqual(total([10000], coupons=[500, 300]), 8700)

    def test_three_coupons_rejected(self):
        with self.assertRaises(ValueError):
            total([10000], coupons=[1, 1, 1])

    def test_coupons_never_go_below_zero(self):
        self.assertEqual(total([8000], coupons=[9000]), 0)
