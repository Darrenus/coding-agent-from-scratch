def list_orders(body):
    return {"orders": []}


def create_order(body):
    return {"id": 1, "items": body["items"]}


def refund_order(body):
    return {"refunded": body["id"]}


def build_report(body):
    return {"report": "ok"}
