import unittest

import library


class LibraryTests(unittest.TestCase):
    def setUp(self):
        self.lib = library.Library()
        self.lib.add_book("b1", "三体", copies=2)
        self.lib.add_book("b2", "活着", copies=1)

    def test_available_counts_copies(self):
        self.assertEqual(self.lib.available("b1"), 2)

    def test_borrow_reduces_available(self):
        self.lib.borrow("b1", "alice", day=0)
        self.assertEqual(self.lib.available("b1"), 1)

    def test_cannot_borrow_when_none_left(self):
        self.lib.borrow("b2", "alice", day=0)
        with self.assertRaises(ValueError):
            self.lib.borrow("b2", "bob", day=0)

    def test_return_restores_available(self):
        self.lib.borrow("b2", "alice", day=0)
        self.lib.give_back("b2", "alice", day=3)
        self.assertEqual(self.lib.available("b2"), 1)

    def test_no_fine_on_due_day(self):
        self.lib.borrow("b1", "alice", day=0)
        self.assertEqual(self.lib.give_back("b1", "alice", day=library.LOAN_DAYS), 0.0)

    def test_fine_per_late_day(self):
        self.lib.borrow("b1", "alice", day=0)
        self.assertAlmostEqual(self.lib.give_back("b1", "alice", day=library.LOAN_DAYS + 3),
                               3 * library.FINE_PER_DAY)

    def test_fine_is_capped(self):
        self.lib.borrow("b1", "alice", day=0)
        self.assertAlmostEqual(self.lib.give_back("b1", "alice", day=1000), library.MAX_FINE)

    def test_borrowed_by_lists_titles_sorted(self):
        self.lib.borrow("b2", "alice", day=0)
        self.lib.borrow("b1", "alice", day=0)
        self.assertEqual(self.lib.borrowed_by("alice"), ["三体", "活着"])

    def test_return_unknown_loan_raises(self):
        with self.assertRaises(KeyError):
            self.lib.give_back("b1", "nobody", day=1)


if __name__ == "__main__":
    unittest.main()
