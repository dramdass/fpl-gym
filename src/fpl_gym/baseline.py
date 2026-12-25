"""Transparent, predeadline-only baseline (not an optimized strategy)."""
import json
import sys


def hold_policy(observation):
    """Select a fixed 4-4-2 from the existing squad, no transfer/chip.

    This deliberately simple rule supports the pinned synthetic fixture rules;
    it ranks by stable player ID, not by forecasting or realized points.
    """
    players = {p["id"]: p for p in observation["players"]}
    owned = sorted(h["id"] for h in observation["state"]["squad"])
    counts = {"GK": 1, "DEF": 4, "MID": 4, "FWD": 2}
    starters = []
    for pos, count in counts.items():
        group = [pid for pid in owned if players[pid]["pos"] == pos]
        if len(group) < count:
            raise ValueError("baseline requires a 4-4-2 squad")
        starters.extend(group[:count])
    bench = [pid for pid in owned if pid not in starters]
    captain, vice = [pid for pid in starters if players[pid]["pos"] == "MID"][:2]
    return {"transfers": [], "starters": starters, "bench": bench, "captain": captain, "vice": vice, "chip": None}


def main():
    # Candidate executable protocol: one visible JSON bundle on stdin and
    # exactly one named policy on stdout; no benchmark imports or outcome reads.
    bundle = json.load(sys.stdin)
    if bundle.get("schema") != "fpl-policy-inputs/v1":
        raise ValueError("unsupported input bundle")
    actions = {key: hold_policy(observation) for key, observation in bundle["observations"].items()}
    print(json.dumps({"schema": "fpl-policies/v1", "policies": {"hold442": actions}}, sort_keys=True))


if __name__ == "__main__":
    main()
