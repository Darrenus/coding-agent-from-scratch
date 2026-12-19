import unittest

import coupons
import pricing


class CheckoutTest(unittest.TestCase):
    def test_shipping(self):
        self.assertEqual(pricing.shipping(pricing.FREE_SHIPPING_FROM), 0)
        self.assertEqual(pricing.shipping(0), pricing.SHIPPING_FEE)

    def test_coupons(self):
        self.assertEqual(coupons.apply_coupons(10000, ["SAVE10"]), 9000)
        self.assertEqual(coupons.apply_coupons(10000, ["SAVE10", "VIP20"]), 7200)
        with self.assertRaises(ValueError):
            coupons.apply_coupons(10000, ["NOPE"])


if __name__ == "__main__":
    unittest.main()
