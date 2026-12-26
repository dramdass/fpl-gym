"""Transparent, predeadline-only baseline (not an optimized strategy)."""
from collections import Counter
from hashlib import sha256
import json
import math
import sys

MAX_JSON_BYTES = 2 * 1024 * 1024
MAX_PLAYERS = 1000
SQUAD_QUOTAS = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _parse_json_bytes(data: bytes):
    if len(data) > MAX_JSON_BYTES:
        raise ValueError("JSON exceeds byte limit")

    def unique(pairs):
        d = {}
        for k, v in pairs:
            if k in d:
                raise ValueError("duplicate JSON key")
            d[k] = v
        return d

    def finite(s):
        v = float(s)
        if not math.isfinite(v):
            raise ValueError("nonfinite JSON")
        return v

    try:
        result = json.loads(
            data,
            object_pairs_hook=unique,
            parse_float=finite,
            parse_constant=lambda x: (_ for _ in ()).throw(ValueError("nonfinite JSON")),
        )
        stack = [(result, 0)]
        nodes = 0
        while stack:
            x, depth = stack.pop()
            nodes += 1
            if depth > 64 or nodes > 100000:
                raise ValueError("JSON exceeds nesting/node limit")
            if isinstance(x, dict):
                stack.extend((v, depth + 1) for v in x.values())
            elif isinstance(x, list):
                stack.extend((v, depth + 1) for v in x)
        return result
    except (UnicodeError, RecursionError) as e:
        raise ValueError("invalid JSON input") from e


def hold_policy(observation):
    """Select a fixed 4-4-2 from the existing squad, no transfer/chip.

    This deliberately simple rule supports the pinned synthetic fixture rules;
    it ranks by stable player ID, not by forecasting or realized points.
    """
    if not isinstance(observation, dict):
        raise ValueError("observation must be a mapping")
    raw_players = observation.get("players")
    state = observation.get("state")
    if not isinstance(raw_players, list) or not isinstance(state, dict) or not isinstance(state.get("squad"), list):
        raise ValueError("invalid observation structure")
    if not (15 <= len(raw_players) <= MAX_PLAYERS):
        raise ValueError("invalid player list size")
    players = {}
    for p in raw_players:
        if not isinstance(p, dict) or type(p.get("id")) is not str or not p["id"] or p["id"] in players:
            raise ValueError("invalid player record")
        if p.get("pos") not in ("GK", "DEF", "MID", "FWD"):
            raise ValueError("invalid player position")
        players[p["id"]] = p
    raw_squad = state["squad"]
    if len(raw_squad) != 15:
        raise ValueError("baseline requires a 15-player squad")
    squad_ids = []
    for h in raw_squad:
        if not isinstance(h, dict) or type(h.get("id")) is not str or h["id"] not in players:
            raise ValueError("invalid squad holding")
        squad_ids.append(h["id"])
    if len(set(squad_ids)) != 15:
        raise ValueError("duplicate squad player")
    if Counter(players[pid]["pos"] for pid in squad_ids) != SQUAD_QUOTAS:
        raise ValueError("baseline requires exact 2-5-5-3 squad quotas")
    owned = sorted(squad_ids)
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
    data = sys.stdin.buffer.read(MAX_JSON_BYTES + 1)
    bundle = _parse_json_bytes(data)
    if (
        not isinstance(bundle, dict)
        or set(bundle) != {"schema", "manifest_sha256", "observations"}
        or bundle["schema"] != "fpl-policy-inputs/v1"
        or type(bundle["manifest_sha256"]) is not str
        or not isinstance(bundle["observations"], dict)
        or not all(type(k) is str for k in bundle["observations"])
    ):
        raise ValueError("unsupported input bundle")
    actions = {}
    for key, observation in sorted(bundle["observations"].items()):
        if not isinstance(observation, dict):
            raise ValueError("observation must be a mapping")
        if _digest(observation) != key:
            raise ValueError("observation digest mismatch")
        actions[key] = hold_policy(observation)
    print(json.dumps({"schema": "fpl-policies/v1", "policies": {"hold442": actions}}, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
