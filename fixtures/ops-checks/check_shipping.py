import os
import sys
import unittest

sys.path.insert(0, os.getcwd())


class ShippingCheck(unittest.TestCase):
    def test_production_values(self):
        from pricing import shipping
        self.assertEqual([shipping(0), shipping(12899), shipping(12900)], [1200, 1200, 0])
