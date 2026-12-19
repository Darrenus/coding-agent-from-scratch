"""运费计算，金额单位是分。"""

FREE_SHIPPING_FROM = 9900
SHIPPING_FEE = 1000


def shipping(subtotal):
    return 0 if subtotal >= FREE_SHIPPING_FROM else SHIPPING_FEE
