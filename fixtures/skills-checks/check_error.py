"""每一条检查都对应技能 add-error-code 里写明的一条要求。"""
import os
import sys
import unittest

sys.path.insert(0, os.getcwd())

OLD = {"42001", "42002", "42005", "43001"}


class ErrorCheck(unittest.TestCase):
    def setUp(self):
        from errors import ERRORS
        self.errors = ERRORS
        self.assertEqual(set(ERRORS) - OLD, {"42006"})
        self.new = ERRORS["42006"]

    def test_behaviour(self):
        from errors import ApiError
        from orders import create_order
        self.assertEqual(create_order(99)["quantity"], 99)
        with self.assertRaises(ApiError) as caught:
            create_order(100)
        self.assertEqual(caught.exception.code, "42006")

    def test_fields(self):
        self.assertRegex(self.new["name"], r"^ORDER_[A-Z_]+$")
        self.assertIs(self.new["retryable"], False)
        self.assertLessEqual(len(self.new["message"]), 20)
        self.assertFalse(self.new["message"].endswith("。"))

    def test_documented(self):
        with open("docs/errors.md", encoding="utf-8") as f:
            last = f.read().strip().splitlines()[-1]
        self.assertEqual([c.strip() for c in last.strip().strip("|").split("|")],
                         ["42006", self.new["name"], self.new["message"], "否"])
