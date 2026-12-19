"""优惠券，金额单位是分。"""

COUPONS = {"SAVE10": 10, "VIP20": 20}


def apply_coupons(subtotal, codes):
    """依次使用优惠券，返回折后金额。无效的优惠码抛出 ValueError。"""
    for code in codes:
        if code not in COUPONS:
            raise ValueError(f"无效的优惠码：{code}")
        subtotal = subtotal * (100 - COUPONS[code]) // 100
    return subtotal
