TIERS = [(50000, 15), (10000, 5), (0, 0)]
FREE_SHIPPING_FROM = 9900
SHIPPING_FEE = 800
MAX_COUPONS = 1


def percent_off(subtotal):
    for minimum, percent in TIERS:
        if subtotal >= minimum:
            return percent
    return 0


def shipping_fee(subtotal):
    return 0 if subtotal >= FREE_SHIPPING_FROM else SHIPPING_FEE
