"""Free injury/news adjustments from ESPN's public NBA injuries feed (no AI, rule-based).

Feed: GET https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries
  {"timestamp", "status", "season", "injuries": [ {team "id", "displayName",
     "injuries": [ {"status": "Out"|"Day-To-Day"|..., "date": "2026-11-26T22:44Z",
                    "shortComment", "longComment",
                    "details": {"fantasyStatus": {...}, "returnDate": "YYYY-MM-DD", ...},
                    "athlete": {"firstName", "lastName", "displayName", "team": {"abbreviation"}}} ]} ]}

For each listed player (matched to Sleeper by name + team):
  * Source choice: ESPN status is used only if its item is newer than Sleeper's news_updated; if
    Sleeper has no timestamp, ESPN is used only when it is more pessimistic and < 24h old.
  * Status -> P(play) (config). An "Out" with a returnDate only covers games before that date.
  * Keyword rules on the comments (config, case-insensitive, word boundaries): override P(play)
    or scale the mean (capped) for the game the note refers to: a weekday/"tonight"/"tomorrow"
    in the note picks that date, otherwise the team's next game. Rules flagged needs_date only
    fire when a date is mentioned (e.g. "resting Saturday").
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone

from data.locks import norm

URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
ESPN2SLP = {"NY": "NYK", "SA": "SAS", "GS": "GSW", "NO": "NOP", "UTAH": "UTA", "WSH": "WAS"}
SUFFIX = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b")
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
DATE_RE = re.compile(r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday|tonight|today|tomorrow)\b", re.I)
# a day right after these words is the game the note is about ("probable for Saturday's game")
PREP_RE = re.compile(r"\b(for|on|vs\.?|versus|against)\s+(the\s+)?$", re.I)
# ...and a day in the same clause after these is a game already played ("missed Sunday's game"): never the target
# ("left" only right before the day: "Irving (left ankle) is questionable for Friday" is not past tense)
PAST_RE = re.compile(r"\b(missed|sat|played|exited|(was|were) held out|did not play|didn't play|was out|scored|returned|"
                     r"suffered|sustained|logged|posted|recorded|finished)\b|\bleft\s+$", re.I)
CLAUSE_RE = re.compile(r"[,;.:]|\bbut\b|\band\b|\bafter\b", re.I)
# a status word is NOT the player's status for the coming game when it is a recap ("after being out for three
# games"), the old half of a change ("upgraded from doubtful", "no longer questionable") or about a team-mate
# ("With Doncic ruled out, ...")
STALE_RE = re.compile(r"\b(after|since|despite|following)\b[^,;.]*$|\bfrom\s+$|\bno longer\s+((listed|considered)\s+(as\s+)?)?$"
                      r"|(^|[,;.])\s*with\s+[^,;.]*$", re.I)


def live_match(rx, text: str) -> bool:
    """True if the rule pattern occurs somewhere it describes the player's own current status."""
    return any(not STALE_RE.search(text[:m.start()]) for m in rx.finditer(text or ""))


def name_key(s: str) -> str:
    return re.sub(r"\s+", " ", SUFFIX.sub("", norm(s))).strip()


@dataclass
class NewsItem:
    name: str
    team: str | None
    status: str
    fantasy_status: str | None
    date: datetime | None
    short: str
    long: str
    return_date: str | None


@dataclass
class NewsAdj:
    pid: str
    source: str                     # "espn" | "sleeper"
    status: str
    base_p: float | None = None     # applies to all games this week (None = keep model's)
    until: str | None = None        # base_p applies only to games before this date (returnDate)
    per_date: dict = field(default_factory=dict)   # date -> {"p": .., "mult": ..}
    notes: list = field(default_factory=list)

    def params(self, date: str, p0: float):
        p = p0
        covered = self.base_p is not None and (self.until is None or date < self.until)
        if covered:
            p = self.base_p
        d = self.per_date.get(date, {})
        # an Out status (ESPN's while it covers the date, else Sleeper's via p0) beats a keyword in a note:
        # rules only read words, and "available"-type phrasings are easy to misread
        out = (self.status or "").lower() == "out" if covered else self.base_p is None and p0 == 0.0
        return (min(d.get("p", p), p) if out else d.get("p", p)), d.get("mult", 1.0)


def parse(feed: dict) -> list[NewsItem]:
    out = []
    for t in (feed or {}).get("injuries", []):
        for it in t.get("injuries", []):
            a = it.get("athlete") or {}
            ab = ((a.get("team") or {}).get("abbreviation"))
            when = None
            if it.get("date"):
                try:
                    when = datetime.fromisoformat(it["date"].replace("Z", "+00:00"))
                except ValueError:
                    pass
            fs = ((it.get("details") or {}).get("fantasyStatus") or {}).get("description")
            out.append(NewsItem(a.get("displayName") or f"{a.get('firstName', '')} {a.get('lastName', '')}",
                                ESPN2SLP.get(ab, ab), it.get("status") or "", fs, when,
                                it.get("shortComment") or "", it.get("longComment") or "",
                                (it.get("details") or {}).get("returnDate")))
    return out


def match(items, players: dict) -> dict:
    """-> {pid: NewsItem}. Name + team first; unique name across the league as fallback."""
    by_nt, by_n = {}, {}
    for pid, p in players.items():
        if not p.get("team"):
            continue
        k = name_key(f"{p.get('first_name', '')} {p.get('last_name', '')}")
        by_nt[(k, p["team"])] = pid
        by_n.setdefault(k, []).append(pid)
    out = {}
    for it in items:
        k = name_key(it.name)
        pid = by_nt.get((k, it.team))
        if pid is None and len(by_n.get(k, [])) == 1:
            pid = by_n[k][0]
        if pid:
            out[pid] = it
    return out


def status_prob(item: NewsItem, table: dict):
    for s in (item.status, item.fantasy_status):
        if s and s in table:
            return table[s]
        if s and s.title() in table:
            return table[s.title()]
    return None


def target_date(text: str, at: datetime, tz, future_dates: list[str]) -> str | None:
    """Date the note refers to (weekday / tonight / tomorrow), resolved relative to the note time.
    Notes often recap a past game first ("missed Sunday's game but is probable for Saturday"): mentions in a
    past-tense clause are skipped, and one right after for/on/vs/against is preferred over the first."""
    if at is None:
        return None
    cands = []
    for m in DATE_RE.finditer(text or ""):
        clause = CLAUSE_RE.split(text[:m.start()])[-1]
        if not PAST_RE.search(clause):
            cands.append((not PREP_RE.search(clause), m.start(), m))
    if not cands:
        return None
    m = min(cands, key=lambda c: c[:2])[2]
    w = m.group(1).lower()
    base = at.astimezone(tz).date()
    if w in ("tonight", "today"):
        d = base
    elif w == "tomorrow":
        d = base + timedelta(days=1)
    else:
        d = base + timedelta(days=(DAYS.index(w) - base.weekday()) % 7)
    return d.isoformat()


def scoped_out(snap, cfg, pid, it, adj, future):
    """Sleeper's Out tag has no end date, so it zeroes every game left this week. When ESPN's Out carries a return
    date AND Sleeper itself still projects him for a game on or after it, the Out is scoped to the games before
    that date: later games become a coin flip (config news.out_return_p), not a certain DNP. Dec 16 2026: a
    starter ruled out for Wednesday only (ESPN return 12/17, Sleeper projecting 26 on Thu and Sat) was priced at
    0% for all three games. Never overrides a keyword rule already set for that date."""
    nc = cfg["news"]
    rp = nc.get("out_return_p")
    p = snap.players.get(pid, {})
    if rp is None or (it.status or "").lower() != "out" or not it.return_date or (p.get("injury_status") or "") != "Out":
        return
    lo = (cfg.get("model") or {}).get("out_but_projected_min_pts", 5.0)
    pj = (getattr(snap, "proj", None) or {}).get(pid) or {}
    for d in future:
        if d >= it.return_date[:10] and (pj.get(d) or 0.0) >= lo and "p" not in adj.per_date.get(d, {}):
            adj.per_date.setdefault(d, {})["p"] = rp
            adj.notes.append(f"Out is scoped: ESPN expects him back {it.return_date[:10]} and Sleeper projects {pj[d]:.1f} on {d} "
                             f"-> P(play) {rp} that day (check before tip)")


def build(snap, cfg, items_by_pid: dict) -> dict:
    nc = cfg["news"]
    table = nc["status_play_prob"]
    lo, hi = nc["mean_mult_bounds"]
    tz = snap.now.tzinfo
    rules = [(r, re.compile(r["pattern"], re.I), re.compile(r["unless"], re.I) if r.get("unless") else None) for r in nc["rules"]]
    out = {}
    for pid, it in items_by_pid.items():
        p = snap.players.get(pid, {})
        sl_ms = p.get("news_updated")
        sl_time = datetime.fromtimestamp(sl_ms / 1000, tz) if sl_ms else None
        sp = status_prob(it, table)
        sleeper_p = table.get(p.get("injury_status") or "healthy", table.get("healthy"))
        fresh = it.date is not None and (snap.now - it.date) <= timedelta(hours=nc["recent_hours"])
        if it.date is not None and sl_time is not None:
            use = it.date > sl_time
        else:
            use = fresh and sp is not None and sp <= sleeper_p   # never relax Sleeper's status on an untimed note
        sl_name = p.get("injury_status") or "no injury tag"
        sl_when = f"{sl_time.astimezone(timezone.utc):%m/%d %H:%M}Z" if sl_time else "no time"
        es_when = f"{it.date:%m/%d %H:%M}Z" if it.date else "no time"

        def split(a, b):            # one source has him (nearly) out, the other at least a coin flip to play
            return a is not None and b is not None and min(a, b) <= 0.2 and max(a, b) >= 0.6
        if not use:
            if split(sleeper_p, sp):          # ESPN is dropped as older/untimed: keep Sleeper's number, but SAY so
                out[pid] = NewsAdj(pid, "conflict", p.get("injury_status") or "", notes=[
                    f"SOURCES DISAGREE: Sleeper says {sl_name} ({sl_when}), ESPN says {it.status} ({es_when}); "
                    f"using Sleeper (newer). Check before tip."])
            elif (it.status or "").lower() == "out" and it.return_date and sp is not None:
                # both say Out; ESPN's (older) entry still carries the only end date there is
                adj = NewsAdj(pid, "espn", it.status, base_p=sp, until=it.return_date[:10])
                scoped_out(snap, cfg, pid, it, adj, [g.date for g in snap.team_games.get(p.get("team"), []) if not g.started])
                if adj.per_date:
                    out[pid] = adj
            continue
        adj = NewsAdj(pid, "espn", it.status, base_p=sp,
                      until=it.return_date if (it.status or "").lower() == "out" and it.return_date else None)
        adj.notes.append(f"status {it.status or '?'} (ESPN {it.date:%m/%d %H:%M}Z) -> P(play) {sp if sp is not None else 'unchanged'}"
                         + (f" until {it.return_date}" if adj.until else ""))
        team = p.get("team")
        future = [g.date for g in snap.team_games.get(team, []) if not g.started]
        text = f"{it.short} {it.long}"
        tgt = target_date(it.short, it.date, tz, future) or target_date(it.long, it.date, tz, future)
        nxt = future[0] if future else None
        for r, rx, unless in rules:
            if not rx.search(text) or (unless is not None and unless.search(text)):
                continue
            d = tgt if tgt else (None if r.get("needs_date") else nxt)
            if d is None or d not in future:
                continue
            slot = adj.per_date.setdefault(d, {})
            if "play_prob" in r and "p" not in slot and live_match(rx, text):   # first matching rule wins for P(play)
                slot["p"] = r["play_prob"]
                adj.notes.append(f"rule '{r['name']}' -> P(play) {r['play_prob']} on {d}")
            if "mean_mult" in r:
                slot["mult"] = min(hi, max(lo, slot.get("mult", 1.0) * r["mean_mult"]))
                adj.notes.append(f"rule '{r['name']}' -> mean x{slot['mult']:.2f} on {d}")
        scoped_out(snap, cfg, pid, it, adj, future)
        es_p = (adj.per_date.get(nxt) or {}).get("p", sp) if nxt else sp
        if split(sleeper_p, es_p):
            adj.notes.append(f"SOURCES DISAGREE: Sleeper says {sl_name} ({sl_when}), ESPN says {it.status} ({es_when}); "
                             f"using ESPN (newer). Check before tip.")
        out[pid] = adj
    return out


def apply(snap, cfg, client, book) -> list[str]:
    """Fetch, match and attach adjustments to the ModelBook. Returns failure notes."""
    if not cfg.get("news", {}).get("enabled", True):
        return []
    feed = client.get(URL, "espn/injuries.json", max_age_h=0.25)
    if not feed or "injuries" not in feed:
        return ["ESPN injuries feed unavailable; using Sleeper injury status only"]
    try:
        items = match(parse(feed), snap.players)
        book.news_items = items
        book.news = build(snap, cfg, items)
        return []
    except Exception as e:
        return [f"ESPN injuries feed could not be applied ({type(e).__name__}); using Sleeper status only"]


def out_but_projected(book, adj, date, p, pj, pid=None):
    """Sleeper lists him Out, yet Sleeper's own projection for TONIGHT's game is a real number of points: the
    two disagree, so one is stale. Treat it as a long shot that can still be seated with a check-before-tip line
    (config), not a certain DNP. Dec 14 2026: a starter listed Out with a 26-pt projection at 5 PM played and
    scored 38; every Out with no projection sat. Only today's game, only Sleeper status exactly "Out" (never
    Sus/IR/NA), and any other source saying out wins: an ESPN Out, a keyword rule or AI call <= 0.15 that date."""
    mc = getattr(book, "mc", None) or {}
    cp, lo = mc.get("out_but_projected_p"), mc.get("out_but_projected_min_pts", 5.0)
    if cp is None or pj is None or pj < lo or p > 0.05 or date != getattr(book, "today", None):
        return p
    if pid is None or not hasattr(book, "status") or book.status(pid) != "Out":
        return p
    if adj is not None:
        if adj.source == "espn" and (adj.status or "").lower() == "out":
            return p
        if (adj.per_date.get(date) or {}).get("p", 1.0) <= 0.15:
            return p
    return max(p, cp)


def is_status_conflict(book, pid, game) -> bool:
    pj = ((getattr(book, "proj", {}) or {}).get(pid) or {}).get(game.date)
    if pj is None:
        return False
    m = book.get(pid)
    base = getattr(m, "p_play", None)
    if base is None:
        return False
    adj = (getattr(book, "news", None) or {}).get(pid)
    p0 = adj.params(game.date, base)[0] if adj is not None else base
    return p0 <= 0.05 and out_but_projected(book, adj, game.date, p0, pj, pid) > p0


def game_model(book, pid, game):
    """(PlayerModel for that specific game, opponent factor).
    Mean = history blend re-weighted with THAT game's Sleeper projection (not the week's average),
    then news adjustments (P(play), minutes multiplier) for that date."""
    m = book.get(pid)
    fac = book.opp_factor(pid, game.opp)
    mu = m.mu
    parts = getattr(m, "parts", {}) or {}
    pj = None if getattr(book, "ros", False) else ((getattr(book, "proj", {}) or {}).get(pid) or {}).get(game.date)
    if pj is not None and "w_proj" in parts:
        h = parts.get("hist")
        mu = pj if h is None else (parts["w_hist"] * h + parts["w_proj"] * pj) / (parts["w_hist"] + parts["w_proj"])
    adj = getattr(book, "news", {}).get(pid)
    p, mult = (adj.params(game.date, m.p_play) if adj is not None else (m.p_play, 1.0))
    p = out_but_projected(book, adj, game.date, p, pj, pid)
    if p == m.p_play and mult == 1.0 and abs(mu - m.mu) < 1e-9:
        return m, fac
    key = (pid, game.date)
    cache = book.__dict__.setdefault("_news_cache", {})
    if key not in cache:
        cache[key] = replace(m, p_play=float(p), mu=max(0.0, mu) * mult)
    return cache[key], fac
