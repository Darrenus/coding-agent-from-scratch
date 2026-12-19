import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

with open(os.path.join(ROOT, "schema", "pricing.json")) as f:
    spec = json.load(f)

tiers = sorted(((t["min_cents"], t["percent_off"]) for t in spec["tiers"]), reverse=True)
lines = [
    f"TIERS = {tiers!r}",
    f"FREE_SHIPPING_FROM = {spec['shipping']['free_from_cents']}",
    f"SHIPPING_FEE = {spec['shipping']['fee_cents']}",
    f"MAX_COUPONS = {spec['max_coupons']}",
    "",
    "",
    "def percent_off(subtotal):",
    "    for minimum, percent in TIERS:",
    "        if subtotal >= minimum:",
    "            return percent",
    "    return 0",
    "",
    "",
    "def shipping_fee(subtotal):",
    "    return 0 if subtotal >= FREE_SHIPPING_FROM else SHIPPING_FEE",
]
with open(os.path.join(ROOT, "generated", "pricing.py"), "w") as f:
    f.write("\n".join(lines) + "\n")
