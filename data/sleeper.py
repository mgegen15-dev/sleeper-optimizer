"""Read-only HTTP client for Sleeper (+ ESPN tip times) with retries, timeouts and a file cache.

Every call degrades gracefully: on failure it falls back to the last cached copy (if any) and
records the problem in `client.failures`, which ends up in the email's Assumptions section.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import requests

APP = "https://api.sleeper.app/v1"
COM = "https://api.sleeper.com"
ESPN = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"


class SleeperClient:
    def __init__(self, cache_dir: str | Path, timeout: float = 30, retries: int = 3, offline: bool = False):
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.timeout, self.retries, self.offline = timeout, retries, offline
        self.s = requests.Session()
        self.s.headers["User-Agent"] = "fantasy-optimizer/0.2"
        self.failures: list[str] = []
        self.fetched: dict[str, str] = {}   # fname -> "live" | "cache" | "stale-cache"

    # -------------------------------------------------------------- core
    def get(self, url: str, fname: str, max_age_h: float | None = 0):
        """max_age_h=0 -> always fetch; None -> any cached copy is fine; N -> refetch if older."""
        path = self.cache / fname
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and (self.offline or max_age_h is None or
                              (max_age_h and time.time() - path.stat().st_mtime < max_age_h * 3600)):
            self.fetched[fname] = "cache"
            return json.loads(path.read_text(encoding="utf-8"))
        err = None
        for attempt in range(self.retries):
            try:
                r = self.s.get(url, timeout=self.timeout)
                if r.status_code == 200:
                    data = r.json()
                    path.write_text(json.dumps(data), encoding="utf-8")
                    self.fetched[fname] = "live"
                    return data
                err = f"HTTP {r.status_code}"
                if r.status_code in (403, 404):
                    break
            except (requests.RequestException, ValueError) as e:
                err = type(e).__name__
            time.sleep(1.5 * 2 ** attempt)
        if path.exists():
            age = (time.time() - path.stat().st_mtime) / 3600
            self.failures.append(f"{url} failed ({err}); used cached copy {age:.1f}h old")
            self.fetched[fname] = "stale-cache"
            return json.loads(path.read_text(encoding="utf-8"))
        self.failures.append(f"{url} failed ({err}); no cache")
        return None

    # -------------------------------------------------------------- Sleeper
    def state(self):
        return self.get(f"{APP}/state/nba", "state_nba.json")

    def league(self, lid):
        return self.get(f"{APP}/league/{lid}", "league.json")

    def rosters(self, lid):
        return self.get(f"{APP}/league/{lid}/rosters", "rosters.json")

    def users(self, lid):
        return self.get(f"{APP}/league/{lid}/users", "users.json", max_age_h=24)

    def matchups(self, lid, week, current=True):
        return self.get(f"{APP}/league/{lid}/matchups/{week}", f"matchups/week_{week}.json", 0 if current else 12)

    def matchups_consensus(self, lid, week, tries: int = 5):
        """Sleeper's matchup endpoint serves DIFFERENT versions of the same week on consecutive requests.
        Fetch `tries` cache-busted copies and use a version only if a strict majority agree. Otherwise
        fall back to the last version that did have a majority (saved as ..._stable.json) and flag it.

        Records `self.matchup_meta[week]` = {live, how, uncertain, observable}: `observable` is True only when
        our own lineup in the returned data comes from this run's live copies and every live copy agrees on
        it. Only then may it be recorded as a lineup observation (data/eligibility.observe)."""
        import collections
        import random
        seen, old = [], []
        for i in range(tries):
            fname = f"matchups/week_{week}_try{i}.json"
            d = self.get(f"{APP}/league/{lid}/matchups/{week}?nc={random.randrange(10**9)}", fname)
            if d is not None:
                # a failed request returns the copy an EARLIER run cached under this name: it must not vote
                (seen if self.fetched.get(fname) == "live" else old).append(json.dumps(sorted(d, key=lambda m: m["roster_id"]), sort_keys=True))
        live = list(seen)           # this run's fresh copies, in request order
        seen = seen or old          # nothing live at all: the cached copies are all there is (each is flagged above)
        stable = self.cache / f"matchups/week_{week}_stable.json"
        if not seen:
            data = self.matchups(lid, week)
            one = [json.dumps(sorted(data, key=lambda m: m["roster_id"]), sort_keys=True)] \
                if data is not None and self.fetched.get(f"matchups/week_{week}.json") == "live" else []
            self._note_matchup(week, data, one, "plain request")
            return data
        best, cnt = collections.Counter(seen).most_common(1)[0]
        if cnt * 2 <= len(seen):
            merged = _per_team_majority([json.loads(v) for v in seen])
            if merged is not None:     # versions disagree on different teams, but every team has a clear majority
                stable.write_text(json.dumps(merged), encoding="utf-8")
                self.failures.append(f"matchups week {week}: {len(set(seen))} versions in {len(seen)} requests; "
                                     f"no full-copy majority, used each team's majority entry")
                (self.cache / f"matchups/week_{week}.json").write_text(json.dumps(merged), encoding="utf-8")
                self._note_matchup(week, merged, live, "per-team majority")
                return merged
            self.__dict__.setdefault("unstable_weeks", set()).add(int(week))
        current = week == getattr(self, "current_week", week)
        how, uncertain = "majority", False
        if cnt * 2 > len(seen):
            data = json.loads(best)
            stable.write_text(json.dumps(data), encoding="utf-8")
            if cnt < len(seen):
                self.failures.append(f"matchups week {week}: {len(set(seen))} versions in {len(seen)} requests; used the majority ({cnt}/{len(seen)})")
        elif current and not stable.exists() and (getattr(self, "live_games", False) or _only_scores_differ([json.loads(v) for v in seen])):
            # Dec 19: with 5 different copies in 5 requests, "newest by request order" served a bogus copy (two LOCKED
            # slots at wrong values, P(win) 50% vs ~71%). The last majority copy is safer; this branch only runs
            # when there is none.
            # The week being played, in a lock-in league: an unlocked slot's score is his LATEST game, which can be
            # LOWER than the one it replaced, so neither "highest total" nor an hours-old stable copy is the newest.
            # Only this run's live copies count; cached ones carry no request order.
            data, how, uncertain = self._current_week_pick(week, live, stable, best, cnt, len(seen))
        elif stable.exists():
            data = json.loads(stable.read_text(encoding="utf-8"))
            how = "last stable"
            uncertain = current           # an hours-old copy is no evidence of where anyone sits now
            self.failures.append(f"matchups week {week}: no majority ({cnt}/{len(seen)} best of {len(set(seen))} versions); "
                                 f"used the last stable version")
        elif _only_scores_differ([json.loads(v) for v in seen]):
            # a finished week: copies differ only in scores while stats post; take the copy with the most points
            data = max((json.loads(v) for v in seen), key=lambda d: sum(float(m.get("points") or 0) for m in d))
            how = "highest total"
            stable.write_text(json.dumps(data), encoding="utf-8")
            self.failures.append(f"matchups week {week}: no majority ({cnt}/{len(seen)}), no stable copy; copies differ only in "
                                 f"scores, used the highest total")
        else:
            data = json.loads(best)
            how = "most common"
            self.failures.append(f"matchups week {week}: no majority ({cnt}/{len(seen)}) and no stable copy; used the most common - numbers may be off"
                                 f" (copies differ in: {_diff_fields([json.loads(v) for v in seen])})")
        (self.cache / f"matchups/week_{week}.json").write_text(json.dumps(data), encoding="utf-8")
        self._note_matchup(week, data, live, how, uncertain)
        return data

    def _current_week_pick(self, week, live, stable, best, cnt, n):
        """No majority for the week being played. 1) the newest live copy when request order is reliable (no
        version comes back after being replaced); 2) else the strict-majority entry for OUR roster among the live
        copies (latest copy carrying it); 3) else our entry is uncertain: the stable copy (or the most common)."""
        head = f"matchups week {week}: no majority ({cnt}/{n})"
        if _request_order_reliable(live):
            self.failures.append(f"{head}; copies change in request order, used the newest of {len(live)} live copies")
            return json.loads(live[-1]), "newest live", False
        rid = getattr(self, "my_roster_id", None)
        if live and rid is not None:
            import collections
            ours = [json.dumps(next((m for m in json.loads(v) if m["roster_id"] == rid), None), sort_keys=True) for v in live]
            entry, k = collections.Counter(ours).most_common(1)[0]
            if json.loads(entry) is not None and k * 2 > len(live):
                pick = max(i for i, e in enumerate(ours) if e == entry)
                self.failures.append(f"{head}; live copies flap, used our team's majority entry ({k}/{len(live)} live copies)")
                return json.loads(live[pick]), "our majority", False
        if stable.exists():
            self.failures.append(f"{head}; our team's entry is uncertain ({len(live)} live copies disagree, order unreliable): "
                                 f"used the last stable version, lineup not recorded")
            return json.loads(stable.read_text(encoding="utf-8")), "uncertain: last stable", True
        self.failures.append(f"{head}; our team's entry is uncertain ({len(live)} live copies disagree, order unreliable) "
                             f"and no stable copy: used the most common - numbers may be off, lineup not recorded")
        return json.loads(best), "uncertain: most common", True

    def _note_matchup(self, week, data, live, how, uncertain=False):
        """Provenance of the week's served copy. `observable`: our lineup in `data` is what EVERY live copy of
        this run shows (a copy cached by an earlier run, the stable copy, or a lineup still flapping between
        copies is not evidence of where a player sat right now)."""
        rid = getattr(self, "my_roster_id", None)
        def ours(d):
            m = next((x for x in d or [] if x.get("roster_id") == rid), None)
            return None if m is None else [str(p) for p in m.get("starters") or []]
        lineups = [ours(json.loads(v)) for v in live]
        observable = (not uncertain and rid is not None and bool(lineups) and lineups[0] is not None
                      and all(x == lineups[0] for x in lineups) and ours(data) == lineups[0])
        # per-slot credited score across this run's live copies: a value every copy agrees on is Sleeper's real number
        # even when the copies flap elsewhere (Dec 20: every copy credited a locked slot 0, two others flapped)
        # (every roster: the opponent's scores drive P(win) as much as ours; a player is on one roster only)
        slot_vals, by_roster = {}, {}
        for v in live:
            for e in json.loads(v):
                by_roster.setdefault(e.get("roster_id"), []).append([str(p) for p in e.get("starters") or []])
                for i, (p, sp) in enumerate(zip(e.get("starters") or [], e.get("starters_points") or [])):
                    if p not in (None, "0", 0):
                        slot_vals.setdefault(f"{i}:{p}", []).append(float(sp or 0))
        agreed = {r: ls[0] for r, ls in by_roster.items() if len(ls) == len(live) and all(x == ls[0] for x in ls)}
        self.__dict__.setdefault("matchup_meta", {})[int(week)] = dict(live=len(live), how=how, uncertain=uncertain,
                                                                      observable=observable, slot_values=slot_vals,
                                                                      agreed_starters=agreed)

    def transactions(self, lid, week):
        return self.get(f"{APP}/league/{lid}/transactions/{week}", f"transactions_week_{week}.json")

    def players(self, max_age_h: float = 24):
        """~5MB and the ONLY source of Sleeper injury_status: its age is the age of every injury tag."""
        d = self.get(f"{APP}/players/nba", "players_nba.json", max_age_h=max_age_h)
        f = self.cache / "players_nba.json"
        self.players_age_h = (time.time() - f.stat().st_mtime) / 3600 if f.exists() else None
        return d

    def week_stats(self, season, week, current=True):
        """Per-GAME stat lines: one row per player-game (date, game_id, opponent, stats{...})."""
        return self.get(f"{COM}/stats/nba/{season}/{week}?season_type=regular", f"stats/week_{week}.json",
                        0 if current else 12)

    def week_proj(self, season, week, current=True):
        """Per-game projections (rotowire) for the week, including games not yet played."""
        return self.get(f"{COM}/projections/nba/{season}/{week}?season_type=regular", f"projections/week_{week}.json",
                        0 if current else None)

    def schedule(self, season):
        return self.get(f"{COM}/schedule/nba/regular/{season}", "schedule_nba.json", max_age_h=0.25)

    # -------------------------------------------------------------- ESPN (tip times + live status)
    def espn_scoreboard(self, date_iso: str, max_age_h: float | None = 0):
        return self.get(f"{ESPN}?dates={date_iso.replace('-', '')}", f"espn/scoreboard_{date_iso}.json", max_age_h)


def _per_team_majority(versions):
    """Sleeper's flapping usually touches one team's entry at a time, so five full copies can all differ
    while each team's own entry agrees in most of them. Take each roster's strict-majority entry; None if
    any roster lacks one (or the versions don't list the same rosters)."""
    import collections
    ids = [sorted(m["roster_id"] for m in v) for v in versions]
    if any(i != ids[0] for i in ids):
        return None
    out = []
    for rid in ids[0]:
        c = collections.Counter(json.dumps(next(m for m in v if m["roster_id"] == rid), sort_keys=True) for v in versions)
        entry, n = c.most_common(1)[0]
        if n * 2 <= len(versions):
            return None
        out.append(json.loads(entry))
    return out


def _request_order_reliable(copies) -> bool:
    """True when this run's live copies (in request order) only ever move forward: once a version is replaced it
    never comes back. Then the last copy is the newest. A, A, B, C -> True; A, B, A -> False; none -> False."""
    if not copies:
        return False
    runs = [c for i, c in enumerate(copies) if i == 0 or c != copies[i - 1]]
    return len(runs) == len(set(runs))


def _diff_fields(versions) -> str:
    """Field names (never values) that differ between copies of the same week, per team entry, to see what
    Sleeper's feed flaps on. E.g. 'players_points x2, starters_points'."""
    import collections
    cnt = collections.Counter()
    ids = {m["roster_id"] for v in versions for m in v}
    for rid in ids:
        entries = [next((m for m in v if m["roster_id"] == rid), None) for v in versions]
        if any(e is None for e in entries):
            cnt["roster list"] += 1
            continue
        for k in set().union(*(e.keys() for e in entries)):
            if len({json.dumps(e.get(k), sort_keys=True) for e in entries}) > 1:
                cnt[k] += 1
    return ", ".join(f"{k}" + (f" x{n}" if n > 1 else "") for k, n in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))) or "nothing"


SCORE_FIELDS = {"points", "players_points", "starters_points", "custom_points"}


def _only_scores_differ(versions) -> bool:
    d = _diff_fields(versions)
    return d != "nothing" and all(part.split(" x")[0] in SCORE_FIELDS for part in d.split(", "))
