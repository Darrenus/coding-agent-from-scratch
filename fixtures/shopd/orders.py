from errors import ApiError


def create_order(quantity):
    """下单，返回订单内容。quantity 是商品件数。"""
    if quantity <= 0:
        raise ApiError("42001")
    return {"quantity": quantity, "status": "new"}
