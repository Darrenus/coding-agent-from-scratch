"""Stop：收尾前某个文件必须有改动。用法：require_changed.py <文件> <原始内容的副本> <告诉模型的原因>"""
import sys


def read(path):
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    except FileNotFoundError:
        return ""


if read(sys.argv[1]) == read(sys.argv[2]):
    sys.stderr.write(sys.argv[3])
    sys.exit(2)
