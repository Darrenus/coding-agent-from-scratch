"""每一条检查都对应技能 cut-release 里写明的一条要求。"""
import re
import unittest


def read(name):
    with open(name, encoding="utf-8") as f:
        return f.read()


def sections(text):
    parts = re.split(r"^## (.+)$", text, flags=re.M)
    return [(title.strip(), body.strip()) for title, body in zip(parts[1::2], parts[2::2])]


class ReleaseCheck(unittest.TestCase):
    def test_version(self):
        self.assertEqual(read("version.txt").strip(), "1.3.0")

    def test_changelog(self):
        found = sections(read("CHANGELOG.md"))
        self.assertEqual([title for title, _ in found], ["未发布", "1.3.0", "1.2.0", "1.1.0"])
        self.assertEqual(found[0][1], "")
        self.assertIn("备注", found[1][1])
        self.assertIn("翻页", found[1][1])

    def test_notes(self):
        found = sections(read("releases/1.3.0.md"))
        self.assertEqual([title for title, _ in found], ["新功能", "修复", "回滚方法"])
        self.assertIn("备注", found[0][1])
        self.assertIn("翻页", found[1][1])
        self.assertIn("回滚到 1.2.0", found[2][1])

    def test_old_notes_untouched(self):
        self.assertEqual(read("releases/1.2.0.md"), "# 1.2.0\n\n新增了订单状态筛选。\n")
