"""每一条检查都对应技能 add-migration 里写明的一条要求。"""
import os
import re
import sqlite3
import unittest

OLD = ["0010_create_orders.sql", "0020_orders_status.sql", "0025_orders_status_idx.sql"]


def read(name):
    with open(os.path.join("migrations", name), encoding="utf-8") as f:
        return f.read()


class MigrationCheck(unittest.TestCase):
    def setUp(self):
        new = sorted(n for n in os.listdir("migrations") if n.endswith(".sql") and n not in OLD)
        self.assertEqual(len(new), 1, new)
        self.name = new[0]

    def test_name(self):
        self.assertRegex(self.name, r"^0035_add_orders_\w+\.sql$")

    def test_layout(self):
        lines = read(self.name).strip().splitlines()
        self.assertEqual(lines[0].strip(), "-- owner: orders-team")
        marks = [line.strip() for line in lines if line.strip() in ("-- up", "-- down")]
        self.assertEqual(marks, ["-- up", "-- down"])

    def test_registered(self):
        self.assertEqual(read("index.txt").split(), OLD + [self.name])

    def test_sql_works_and_can_be_undone(self):
        up, down = re.search(r"^-- up\s*$(.*)^-- down\s*$(.*)", read(self.name), re.S | re.M).groups()
        db = sqlite3.connect(":memory:")
        for name in OLD:
            db.executescript(read(name))
        columns = lambda: [row[1] for row in db.execute("PRAGMA table_info(orders)")]
        before = columns()
        db.executescript(up)
        self.assertIn("note", columns())
        db.execute("INSERT INTO orders (id, quantity, created_at) VALUES (1, 1, 'x')")     # 旧服务不知道新列
        db.executescript(down)
        self.assertEqual(columns(), before)
