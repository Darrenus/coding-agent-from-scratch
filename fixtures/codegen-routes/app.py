from generated.routes import ROUTES

LEVEL = {"user": 1, "admin": 2}


def handle(method, path, role, body=None):
    """返回 (状态码, 内容)。"""
    if (method, path) not in ROUTES:
        return 404, None
    handler, needed = ROUTES[(method, path)]
    if LEVEL[role] > LEVEL[needed]:
        return 403, None
    return 200, handler(body or {})
