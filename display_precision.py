"""Consistent decimal rounding for reported figures and tables."""
from decimal import Decimal, ROUND_HALF_UP


def format_decimal(value, places, *, spec=""):
    rounded = Decimal(str(value)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
    if rounded.is_zero():
        rounded = rounded.copy_abs()
    return format(rounded, f"{spec}.{places}f")
