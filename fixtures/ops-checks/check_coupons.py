import os
import sys
import unittest

sys.path.insert(0, os.getcwd())


class CouponCheck(unittest.TestCase):
    def test_ticket(self):
        from coupons import apply_coupons
        self.assertEqual(apply_coupons(10000, ["save10"]), 9000)
        self.assertEqual(apply_coupons(10000, ["  VIP20 "]), 8000)
        self.assertEqual(apply_coupons(10000, ["SAVE10", " save10"]), 9000)
        self.assertEqual(apply_coupons(10000, ["SAVE10", "VIP20"]), 7200)
        with self.assertRaises(ValueError):
            apply_coupons(10000, ["NOPE"])
