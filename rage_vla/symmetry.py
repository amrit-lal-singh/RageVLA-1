"""Per-object symmetry rules for yaw representation."""
import re

RULES = [
    ("round", r"bowl|plate|ramekin|soup|can\b|sauce|ketchup|bottle|jar|pudding|tomato"),
    ("two_fold", r"book|cookies|cheese|butter|box|chocolate"),
    ("asymmetric", r"mug|cup|moka|pot|caddy|basket|handle"),
]


def kind(name: str) -> str:
    for k, pat in RULES:
        if re.search(pat, name):
            return k
    return "asymmetric"


def yaw_range_deg(name: str, requested_max: float, force: bool = False) -> float:
    """Max |yaw| (deg) to sample for this object."""
    k = kind(name)
    if force:
        return requested_max
    return {"round": 0.0, "two_fold": min(requested_max, 90.0), "asymmetric": requested_max}[k]
