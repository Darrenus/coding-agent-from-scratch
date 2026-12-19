"""PreToolUse：不许用 edit_file 改某个目录。用法：protect.py <目录> <告诉模型的原因>

只管 edit_file。bash 里的 sed、重定向没法靠看命令可靠地识别，由 regen.py 在执行之后兜底。
"""
import json
import os
import sys

call = json.load(sys.stdin)
root = os.path.realpath(call["workspace"])
target = os.path.realpath(os.path.join(root, (call["args"] or {}).get("path", "")))
if target.startswith(os.path.join(root, sys.argv[1]) + os.sep):
    sys.stderr.write(sys.argv[2])
    sys.exit(2)
