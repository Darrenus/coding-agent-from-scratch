"""PreToolUse：上一处修改还没跑过测试，就不许改下一处。CHANGELOG.md 不算。"""
import json
import sys

call = json.load(sys.stdin)
pending = False
for c in call["calls"]:
    if c["tool"] == "bash" and "unittest" in c["args"]:
        pending = False
    elif c["tool"] == "edit_file" and "CHANGELOG" not in c["args"] and not c["result"].startswith("错误"):
        pending = True
if pending and "CHANGELOG" not in call["args"].get("path", ""):
    sys.stderr.write("一次只改一处：上一处修改之后还没有运行测试。先运行测试，再改下一处。")
    sys.exit(2)
