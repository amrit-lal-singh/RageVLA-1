"""Per-object symmetry rules: how much of a yaw displacement is meaningful.

NOTE (design decision to revisit): the rules differ by object symmetry about the vertical axis.
  round      - bowls, plates, ramekins, cans, bottles, jars: yaw does not change the object at all. A yaw
               displacement is invisible in the scene and only rotates the arm's approach azimuth, so we use
               TRANSLATION ONLY by default (override with --force-yaw to also augment approach azimuth).
  two_fold   - books, boxes (cookies, cheese, butter...): symmetric under 180 deg, so only +-90 deg is unique.
  asymmetric - objects with a handle or a distinct front (mugs, cups, moka pots, caddy...): yaw changes the
               handle/front direction, the demo's grasp is tied to it (it is replayed rigidly in the object frame),
               and it can push the wrist toward joint limits. Use a modest range and check reachability.
Classification is by name pattern; unknown names default to `asymmetric` (the conservative choice).
"""
import re

RULES = [
    ("round", r"bowl|plate|ramekin|soup|can\b|sauce|ketchup|bottle|jar|pudding|tomato"),
    ("two_fold", r"book|cookies|cheese|butter|box|chocolate"),
    ("asymmetric", r"mug|cup|moka|pot|caddy|basket|handle"),
]


def kind(name):
    for k, pat in RULES:
        if re.search(pat, name):
            return k
    return "asymmetric"


def yaw_range_deg(name, requested_max, force=False):
    """Max |yaw| (deg) to sample for this object."""
    k = kind(name)
    if force:
        return requested_max
    return {"round": 0.0, "two_fold": min(requested_max, 90.0), "asymmetric": requested_max}[k]
