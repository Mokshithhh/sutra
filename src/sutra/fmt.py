"""Indian number formatting helpers (lakh / crore, ₹)."""

from __future__ import annotations

import math


def indian_grouping(n: float, decimals: int = 0) -> str:
    """12345678.9 -> '1,23,45,679' (Indian digit grouping)."""
    if n is None or (isinstance(n, float) and math.isnan(n)):
        return "-"
    neg = n < 0
    s = f"{abs(n):.{decimals}f}"
    whole, _, frac = s.partition(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        whole = ",".join(groups + [tail])
    return ("-" if neg else "") + whole + (f".{frac}" if frac else "")


def inr(n: float, compact: bool = True) -> str:
    """Format rupees: compact uses lakh/crore above 1 lakh (e.g. '₹4.2 lakh', '₹1.3 crore')."""
    if n is None or (isinstance(n, float) and math.isnan(n)):
        return "-"
    a = abs(n)
    sign = "-" if n < 0 else ""
    if compact and a >= 1e7:
        return f"{sign}₹{a / 1e7:.2f} crore"
    if compact and a >= 1e5:
        return f"{sign}₹{a / 1e5:.1f} lakh"
    return f"{sign}₹{indian_grouping(a)}"


def units(n: float) -> str:
    """Whole-number units with Indian grouping."""
    return indian_grouping(n, 0)
