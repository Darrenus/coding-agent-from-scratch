"""PostToolUse：重新生成一遍，保证生成文件和源头一致。用法：regen.py <生成脚本> <生成目录>

不管模型用什么办法改了生成文件，都会被还原；改了源头，生成文件自动跟上。
"""
import os
import subprocess
import sys

script, folder = sys.argv[1:3]


def read():
    found = {}
    for name in sorted(os.listdir(folder)):
        if name.endswith(".py"):
            with open(os.path.join(folder, name), encoding="utf-8") as f:
                found[name] = f.read()
    return found


before = read()
proc = subprocess.run([sys.executable, script], capture_output=True, text=True, timeout=20)
if proc.returncode != 0:
    print(f"{script} 运行失败，{folder}/ 没有更新：{proc.stderr.strip()[-500:]}")
else:
    changed = [name for name, text in read().items() if before.get(name) != text]
    if changed:
        print(f"{folder}/ 下的 {'、'.join(changed)} 已由 {script} 重新生成。手改的内容会被覆盖，要改就改它的源头。")
