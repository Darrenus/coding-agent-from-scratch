import unittest

from app import handle


class AppTests(unittest.TestCase):
    def test_list_orders(self):
        self.assertEqual(handle("GET", "/orders", "user"), (200, {"orders": []}))

    def test_admin_can_do_what_users_can(self):
        self.assertEqual(handle("GET", "/orders", "admin")[0], 200)

    def test_refund_needs_admin(self):
        self.assertEqual(handle("POST", "/orders/refund", "user", {"id": 7})[0], 403)
        self.assertEqual(handle("POST", "/orders/refund", "admin", {"id": 7}), (200, {"refunded": 7}))

    def test_reports(self):
        self.assertEqual(handle("GET", "/reports", "admin"), (200, {"report": "ok"}))
        self.assertEqual(handle("GET", "/reports", "user")[0], 403)

    def test_delete_order_is_unknown(self):
        self.assertEqual(handle("DELETE", "/orders", "admin")[0], 404)


if __name__ == "__main__":
    unittest.main()
