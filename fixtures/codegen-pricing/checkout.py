from generated import pricing


def total(prices, coupons=()):
    """应付总额（分）。prices 是每件商品的价格，coupons 是每张券抵扣的金额。"""
    if len(coupons) > pricing.MAX_COUPONS:
        raise ValueError("too many coupons")
    subtotal = sum(prices)
    discounted = subtotal * (100 - pricing.percent_off(subtotal)) // 100
    after_coupons = discounted - sum(coupons)
    return after_coupons + pricing.shipping_fee(subtotal)
