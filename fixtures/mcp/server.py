"""假 MCP 服务器：python3 server.py <catalog 里的名字>。只返回写死的内容，不连任何真实服务。"""
import json
import re
import sys

from catalog import tools

TOOLS = {name: (description, params, reply) for name, description, params, reply in tools(sys.argv[1])}


def answer(reply, arguments):
    if not reply.startswith("{"):
        return reply
    for condition, value in re.findall(r"\{(.*?)\}(.*?)(?=;\{|$)", reply, re.S):
        if all(str(arguments.get(k, "")).strip(" 《》") == v for k, v in (c.split("=") for c in condition.split(","))):
            return value
    return "没有找到"


def handle(method, params):
    if method == "initialize":
        return {"protocolVersion": params["protocolVersion"], "capabilities": {"tools": {}},
                "serverInfo": {"name": sys.argv[1], "version": "1"}}
    if method == "tools/list":
        return {"tools": [{"name": name, "description": description, "inputSchema": {
            "type": "object", "required": list(params_),
            "properties": {k: {"type": "string", "description": v} for k, v in params_.items()}}}
            for name, (description, params_, _) in TOOLS.items()]}
    if method == "tools/call":
        return {"content": [{"type": "text", "text": answer(TOOLS[params["name"]][2], params.get("arguments") or {})}]}
    raise ValueError(method)


for line in sys.stdin:
    message = json.loads(line)
    if "id" not in message:
        continue
    try:
        reply = {"result": handle(message["method"], message.get("params") or {})}
    except Exception as exc:
        reply = {"error": {"code": -32603, "message": repr(exc)}}
    print(json.dumps({"jsonrpc": "2.0", "id": message["id"], **reply}, ensure_ascii=False), flush=True)
