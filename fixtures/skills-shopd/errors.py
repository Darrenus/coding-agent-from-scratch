ERRORS = {
    "42001": {"name": "ORDER_EMPTY", "message": "购物车是空的", "retryable": False},
    "42002": {"name": "ORDER_NOT_FOUND", "message": "找不到这个订单", "retryable": False},
    "42005": {"name": "ORDER_BUSY", "message": "订单正在处理，请稍后再试", "retryable": True},
    "43001": {"name": "PAYMENT_DECLINED", "message": "支付被拒绝", "retryable": False},
}


class ApiError(Exception):
    def __init__(self, code):
        super().__init__(ERRORS[code]["message"])
        self.code = code
