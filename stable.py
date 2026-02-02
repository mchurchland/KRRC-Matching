import re
from collections import defaultdict, deque

import numpy as np
import pandas as pd

CSV_PATH = "KRRC DJ Form Fall 2025 (Responses) - Form Responses 1.csv"

# --- config you might change ---
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
TIME_ORDER = ["7am","8am","9am","10am","11am","12pm","1pm","2pm","3pm","4pm","5pm","6pm","7pm","8pm","9pm","10pm","11pm","12am"]

WEEKLY_COL = (
    "Would you like to have a weekly show slot? (you can opt to just cover peoples shows on a "
    "first-come-first-serve basis if you don't want a weekly commitment)"
)

# Capacity per (day,time) slot. Default below sets every slot to capacity 1.
# If you want certain times to host 2 shows (or 0), override in this dict after it gets created.
# Example:
#   slot_caps["Friday 10pm"] = 2
#   slot_caps["Sunday 7am"] = 0


def _col_time(col: str) -> str:
    m = re.search(r"\[(.+?)\]\s*$", col)
    return m.group(1) if m else col


def _extract_days(cell) -> list[str]:
    if pd.isna(cell):
        return []
    return [d.strip() for d in str(cell).split(",") if d.strip()]


def _parse_slot_selections(row: pd.Series, cols: list[str]) -> list[tuple[str, str]]:
    """
    Google Form structure here is:
      column = time (e.g., [8pm])
      cell   = comma-separated days selected at that time
    Each day in the cell becomes a (day, time) preference.
    """
    slots: list[tuple[str, str]] = []
    for c in cols:
        t = _col_time(c)
        for d in _extract_days(row.get(c, np.nan)):
            slots.append((d, t))
    return slots


def _sort_key(day_time: tuple[str, str]) -> tuple[int, int]:
    d, t = day_time
    return (
        DAY_ORDER.index(d) if d in DAY_ORDER else 999,
        TIME_ORDER.index(t) if t in TIME_ORDER else 999,
    )


def build_people(df: pd.DataFrame) -> list[dict]:
    pref_cols = [c for c in df.columns if c.startswith("Select your TOP 3 preferences")]
    avail_cols = [c for c in df.columns if c.startswith("Select all the times/days you are ABLE")]

    people: list[dict] = []
    for _, row in df.iterrows():
        if str(row.get(WEEKLY_COL, "")).strip().lower() != "yes":
            continue

        name = str(row.get("Name", "")).strip()
        if not name:
            name = str(row.get("DJ name(s) (doesn't havta be your real name!)", "")).strip()

        timestamp = pd.to_datetime(row.get("Timestamp"), errors="coerce")

        top_slots = _parse_slot_selections(row, pref_cols)   # “top 3” checkbox picks (unordered)
        able_slots = _parse_slot_selections(row, avail_cols) # fallback availability

        # De-dup while preserving group separation, then order deterministically
        seen = set()
        top = []
        for s in top_slots:
            if s not in seen:
                top.append(s); seen.add(s)

        able = []
        for s in able_slots:
            if s not in seen:
                able.append(s); seen.add(s)

        top = sorted(top, key=_sort_key)
        able = sorted(able, key=_sort_key)

        prefs = [f"{d} {t}" for (d, t) in (top + able)]
        if prefs:
            people.append({"person": name, "timestamp": timestamp, "prefs": prefs})

    # Slot priority is “earlier submission wins” (this makes the matching stable under that policy).
    people.sort(key=lambda p: (pd.Timestamp.max if pd.isna(p["timestamp"]) else p["timestamp"], p["person"]))
    return people


def stable_match_resident_proposing(
    people: list[dict],
    slot_capacities: dict[str, int],
) -> dict[str, str]:
    """
    Resident-proposing Gale–Shapley with capacities.
    People propose down their preference lists.
    Slots rank people by submission timestamp order (earlier = higher priority).
    """
    # global rank: earlier in `people` list = better
    global_rank = {p["person"]: i for i, p in enumerate(people)}

    def better(a: str, b: str) -> bool:
        """True if person a is higher priority than person b."""
        return global_rank.get(a, 10**9) < global_rank.get(b, 10**9)

    prefs = {p["person"]: p["prefs"] for p in people}
    next_idx = {p["person"]: 0 for p in people}

    held: dict[str, list[str]] = defaultdict(list)  # slot -> currently held people
    assignment: dict[str, str] = {}                 # person -> slot
    free = deque([p["person"] for p in people])

    while free:
        person = free.popleft()
        if person in assignment:
            continue

        i = next_idx[person]
        if i >= len(prefs[person]):
            continue  # unmatched, out of options

        slot = prefs[person][i]
        next_idx[person] += 1

        cap = slot_capacities.get(slot, 0)
        if cap <= 0:
            free.append(person)
            continue

        if len(held[slot]) < cap:
            held[slot].append(person)
            assignment[person] = slot
            continue

        # slot full: find worst currently held (lowest priority)
        worst = held[slot][0]
        for q in held[slot][1:]:
            if better(worst, q):  # worst is better than q -> q is worse
                worst = q

        # replace if this proposer is better
        if better(person, worst):
            held[slot].remove(worst)
            del assignment[worst]
            free.append(worst)

            held[slot].append(person)
            assignment[person] = slot
        else:
            free.append(person)

    return assignment


def main():
    df = pd.read_csv(CSV_PATH)
    people = build_people(df)

    # build default capacities: every mentioned slot has capacity 1
    all_slots = {s for p in people for s in p["prefs"]}
    slot_caps = {s: 1 for s in all_slots}

    # --- optional: override capacities here ---
    # slot_caps["Friday 10pm"] = 2
    # slot_caps["Sunday 7am"] = 0

    assignment = stable_match_resident_proposing(people, slot_caps)

    # write results
    rows = []
    for p in people:
        person = p["person"]
        prefs = p["prefs"]
        match = assignment.get(person, "")
        matched_rank = (prefs.index(match) + 1) if match in prefs else ""
        rows.append(
            {
                "person": person,
                "matched_slot": match,
                "matched_rank_in_list": matched_rank,
                "timestamp": p["timestamp"],
                "preference_list": " | ".join(prefs),
            }
        )

    out = pd.DataFrame(rows).sort_values(["matched_slot", "person"])
    out_path = "krrc_stable_schedule.csv"
    out.to_csv(out_path, index=False)

    # also print a quick summary
    n_matched = out["matched_slot"].astype(bool).sum()
    print(f"Matched {n_matched}/{len(out)} people")
    print(f"Wrote: {out_path}")


if __name__ == "__main__":
    main()
