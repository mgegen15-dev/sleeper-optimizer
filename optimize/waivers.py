"""Waiver / free-agent add-drop evaluation.

For each candidate (top free agents by blended FP/G) paired with my lowest-value droppable player:
  * dP(win this week): rerun the week engine with the swapped roster, counting only the
    candidate's games he can actually be started for (after he is available, not yet tipped).
  * d playoff odds: season sim with the swapped roster (common random numbers).
Availability: league has waiver_type 2 (FAAB), waiver_clear_days, waiver_after_game_start.
  Assumption: a free agent is an instant add unless (a) he was dropped within waiver_clear_days, or
  (b) his team's game today has already tipped; then he is on waivers and available after
  waiver_clear_days (bid required).
FAAB bid = clamp(k * dPlayoff_pp * remaining_budget / weeks_left, min_bid, max_frac * remaining).
  Intuition: spend in proportion to how many playoff percentage points the player buys, relative
  to what the remaining budget has to cover.
"""
from __future__ import annotations

from datetime import timedelta

from optimize.montecarlo import Draws, p_win, solve_team, team_inputs


def free_agents(snap):
    rostered = {str(p) for r in snap.rosters for p in (r.get("players") or [])}
    return [pid for pid, p in snap.players.items()
            if p.get("team") and p.get("active", True) and pid not in rostered and p.get("sport", "nba") == "nba"]


def open_spots(snap, rid) -> int:
    """Empty roster spots (IR players don't take one): this many pickups need no drop."""
    r = snap.roster(rid)
    reserve = set(map(str, r.get("reserve") or []))
    active = sum(str(p) not in reserve for p in r.get("players") or [])
    return max(0, len(snap.league["roster_positions"]) - active)


def claim_deadline(ws: dict):
    """When a claim must be in: Sleeper's exact waiver_clears_at when we have it (it can fall later the
    same day, e.g. 6 PM CT), else the night before the clear date."""
    at = ws.get("clears_at")
    if at is not None:
        return f"{at:%a} {at:%I:%M %p}".replace(" 0", " ")
    if ws.get("clears"):
        return f"{ws['clears'] - timedelta(days=1):%a} 11:59 PM"
    return None


def waiver_status(snap, pid, cfg) -> dict:
    """Free-agent availability right now.
    - dropped within waiver_clear_days -> on waivers until drop + waiver_clear_days
    - waiver_after_game_start: once his game TODAY tips he goes on waivers (observed: clears the next day)
    - otherwise an instant add - but only until his next tip today, if he plays today
    Returns {"instant": bool, "until": datetime|None (instant-add deadline), "clears": date|None}."""
    from datetime import datetime as _dt
    clear = int(snap.league["settings"].get("waiver_clear_days", 2))
    # 1) Sleeper's own stored window (set when a player is dropped): authoritative when we can read it
    wc = (getattr(snap, "waiver_clears", None) or {}).get(pid)
    if wc and wc > snap.now.timestamp():
        at = _dt.fromtimestamp(wc, snap.now.tzinfo)
        return {"instant": False, "until": None, "clears": at.date(), "clears_at": at}
    for t in ([] if getattr(snap, "waiver_clears", None) is not None else (snap.transactions or [])):
        created = t.get("created") or 0
        if (t.get("drops") or {}).get(pid) is not None and created >= (snap.now - timedelta(days=clear)).timestamp() * 1000:
            when = _dt.fromtimestamp(created / 1000, snap.now.tzinfo)
            return {"instant": False, "until": None, "clears": (when + timedelta(days=clear)).date()}
    team = snap.players.get(pid, {}).get("team")
    today = snap.now.date().isoformat()
    todays = [g for g in snap.week_games(team) if g.date == today] if team else []
    # 2) waiver_after_game_start: once his game today tips he's on waivers until the next daily waiver run
    #    (Sleeper's app: next processing day at daily_waivers_hour + 5 min; this league processes every day at 0:00)
    if snap.league["settings"].get("waiver_after_game_start") and any(g.started for g in todays):
        return {"instant": False, "until": None, "clears": snap.now.date() + timedelta(days=1)}
    nxt = next((g for g in todays if not g.started and g.tip), None)
    return {"instant": True, "until": nxt.tip if nxt else None, "clears": None}


def on_waivers(snap, pid, cfg) -> bool:
    return not waiver_status(snap, pid, cfg)["instant"]


def evaluate(snap, cfg, book, book_ros, me_week, opp_week, season, base_po, today_lineup: set, value_ros: dict):
    wc, sims = cfg["waivers"], cfg["sims"]
    rid = cfg["roster_id"]
    r = snap.roster(rid)
    reserve = set(r.get("reserve") or [])
    frozen_p = {s.pid for s in me_week.states if s.locked}
    droppable = [p for p in r["players"] if p not in reserve and p not in frozen_p
                 and not (wc["protect_starters_today"] and p in today_lineup)]
    spots = open_spots(snap, rid)
    if not droppable and not spots:
        return []
    # an empty roster spot is always the cheapest: nobody has to go
    drops = [None] * spots + sorted(droppable, key=lambda p: value_ros.get(p, 0.0))
    drop = drops[0]
    fas = [p for p in free_agents(snap) if book.get(p).gp >= wc["min_gp"]]
    fas.sort(key=lambda p: -book.get(p).mu)
    fas = fas[: wc["candidates"]]
    clear = int(snap.league["settings"].get("waiver_clear_days", 2))
    budget = snap.league["settings"].get("waiver_budget", 0) - (r["settings"].get("waiver_budget_used") or 0)
    weeks_left = max(1, cfg["season"]["last_regular_week"] - snap.week + 1)
    base_pw = p_win(me_week.totals, opp_week.totals)

    # IR instead of a drop: an open IR slot + an IR-eligible active player (per league reserve_allow_* settings).
    # Cost: he can't start while on IR (his games this week are removed); he stays on the roster for later.
    st_ = snap.league["settings"]
    allowed = {"Out": st_.get("reserve_allow_out"), "Sus": st_.get("reserve_allow_sus"), "DTD": st_.get("reserve_allow_dtd"),
               "GTD": st_.get("reserve_allow_dtd"), "Questionable": st_.get("reserve_allow_dtd"), "Doubtful": st_.get("reserve_allow_doubtful"),
               "COV": st_.get("reserve_allow_cov"), "DNR": st_.get("reserve_allow_dnr"), "NA": st_.get("reserve_allow_na")}
    open_ir = int(st_.get("reserve_slots", 0)) - len(reserve)
    stash = None
    if open_ir > 0:
        min_pts = cfg["model"].get("out_but_projected_min_pts", 5.0)

        def still_projected(p):      # Sleeper projects him for a game left this week: his tag may be stale, don't stash
            team = snap.players.get(p, {}).get("team")
            pj = (getattr(snap, "proj", None) or {}).get(p) or {}
            return any((pj.get(g.date) or 0.0) >= min_pts for g in (snap.week_games(team) if team else []) if not g.started)
        elig = [p for p in r["players"] if p not in reserve and p not in frozen_p and p not in today_lineup
                and allowed.get(snap.players.get(p, {}).get("injury_status") or "", 0) and not still_projected(p)]
        if elig and not spots:       # with an empty spot there is nothing to make room for
            stash = min(elig, key=lambda p: value_ros.get(p, 0.0) * book.get(p).p_play)

    def run(cand, n, use_ir=False):
        if use_ir and stash:
            roster = list(r["players"]) + [cand]
        else:
            roster = [p for p in r["players"] if p != drop] + [cand]
        ws_ = waiver_status(snap, cand, cfg)
        wait = not ws_["instant"]
        avail = {cand: (ws_["clears"].isoformat() if wait and ws_.get("clears") else snap.now.date().isoformat())}
        inp = team_inputs(snap, rid, roster_override=roster, available_from=avail,
                          extra_reserve=([stash] if (use_ir and stash) else []))
        dr = Draws(book, n, sims["seed"], live=getattr(snap, "live_points", None))
        opp_tot = opp_week.totals[:n]
        tw = solve_team(snap, rid, book, dr, vs=opp_tot, inp=inp, passes=1)
        return tw, roster, wait

    screened = []
    base_small = solve_team(snap, rid, book, Draws(book, sims["n_screen"], sims["seed"], live=getattr(snap, "live_points", None)),
                            vs=opp_week.totals[: sims["n_screen"]], inp=team_inputs(snap, rid), passes=1)
    base_small_pw = p_win(base_small.totals, opp_week.totals[: sims["n_screen"]])
    for c in fas:
        tw, roster, wait = run(c, sims["n_screen"])
        dpw = p_win(tw.totals, opp_week.totals[: sims["n_screen"]]) - base_small_pw
        d_ros = value_ros_of(book_ros, snap, c) - value_ros.get(drop, 0.0)
        screened.append((dpw * 100 + d_ros, c))
    screened.sort(reverse=True)
    # Baseline for the finalists on the SAME solver, sims and season run as each candidate, so a delta is only the
    # pickup (Dec 29 2026: the main engine's totals as the baseline made a drop with nobody added read ~+1pp).
    base_full = solve_team(snap, rid, book, Draws(book, sims["n_week"], sims["seed"], live=getattr(snap, "live_points", None)),
                           vs=opp_week.totals, inp=team_inputs(snap, rid), passes=1)
    base_pw = p_win(base_full.totals, opp_week.totals)
    try:
        po0, _ = season.run(rosters={rid: list(r["players"])}, week_totals={rid: base_full.totals})
        base_po = dict(base_po, **{rid: po0[rid]})
    except Exception:
        pass
    out = []
    for _, c in screened[: wc["finalists"]]:
        options = []
        for use_ir in ([False, True] if stash else [False]):
            tw_, roster_, wait = run(c, sims["n_week"], use_ir)
            dpw_ = p_win(tw_.totals, opp_week.totals) - base_pw
            po_, _ = season.run(rosters={rid: roster_}, week_totals={rid: tw_.totals})
            options.append((po_[rid] - base_po[rid] + dpw_ / 10, use_ir, tw_, roster_, dpw_, po_[rid] - base_po[rid]))
        _, use_ir, tw, roster, dpw, dpo = max(options, key=lambda o: o[0])
        bid, p_claim = 0, 1.0
        if wait:
            raw = wc["faab_k"] * dpo * 100 * budget / weeks_left
            bid = int(max(wc["faab_min_bid"], min(raw, wc["faab_max_frac"] * budget)))
            p_claim = claim_probability(snap, cfg, bid)
        # a claim may fail: judge it on its expected gain
        # a pickup that costs nobody a roster spot only has to beat noise, not the bar for giving a player up
        bar_po, bar_pw = ((wc["free_spot_playoff_pp"], wc["free_spot_pwin_pp"]) if drop is None else
                          (wc["drop_threshold_playoff_pp"], wc["drop_threshold_pwin_pp"]))
        rec = (dpo * p_claim * 100 >= bar_po or dpw * p_claim * 100 >= bar_pw)
        ws = waiver_status(snap, c, cfg)
        out.append(dict(add=c, drop=(None if use_ir else drop), ir_stash=(stash if use_ir else None),
                        dpwin=dpw, dplayoff=dpo, bid=bid, waivers=wait, recommend=rec, p_claim=p_claim,
                        claim_deadline=claim_deadline(ws) if wait else None,
                        clears=ws["clears"].strftime("%a") if ws.get("clears") else None,
                        until=ws["until"].strftime("%I:%M %p").lstrip("0") if ws.get("until") else None,
                        add_mu=book.get(c).mu, drop_mu=(book.get(drop).mu if drop else None),
                        plan=plan_text(tw.plan, c, snap.now.date().isoformat()),
                        tonight={tw.plan.slots[k].slot + f"#{k}": p for k, p in
                                 tw.plan.day_assign.get(snap.now.date().isoformat(), {}).items()}))
    for d in out:
        d["budget_left"] = budget - d["bid"]
        d["exp_dplayoff"] = d["dplayoff"] * d["p_claim"]
        d["exp_dpwin"] = d["dpwin"] * d["p_claim"]
    if drop is None:
        _price_free_spots(out, spots, wc, budget, weeks_left, lambda b: claim_probability(snap, cfg, b))
    # rank on what you can expect to get: a claim that may fail counts at p_claim
    out.sort(key=lambda d: -(d["exp_dplayoff"] + d["exp_dpwin"] / 10))

    def run_roster(roster, avail):
        inp = team_inputs(snap, rid, roster_override=roster, available_from=avail)
        tw = solve_team(snap, rid, book, Draws(book, sims["n_week"], sims["seed"], live=getattr(snap, "live_points", None)),
                        vs=opp_week.totals, inp=inp, passes=1)
        po, _ = season.run(rosters={rid: roster}, week_totals={rid: tw.totals})
        return p_win(tw.totals, opp_week.totals) - base_pw, po[rid] - base_po[rid]

    def avail_from(pid):
        ws_ = waiver_status(snap, pid, cfg)
        return ws_["clears"].isoformat() if not ws_["instant"] and ws_.get("clears") else snap.now.date().isoformat()

    if drop is None:
        # the first pickup is priced alone; a second one only counts for what it adds on top of the first
        picked, had = [], (0.0, 0.0)
        for d in out:
            if not d["recommend"]:
                continue
            if len(picked) >= min(spots, 2):
                d.update(recommend=False, spots_full=spots)   # no empty spot left for him
                continue
            if picked:
                adds = [x["add"] for x in picked] + [d["add"]]
                both = run_roster(list(r["players"]) + adds, {a: avail_from(a) for a in adds})
                more = (both[0] - had[0], both[1] - had[1])
                if more[1] * d["p_claim"] * 100 < wc["free_spot_playoff_pp"] and more[0] * d["p_claim"] * 100 < wc["free_spot_pwin_pp"]:
                    # show what he adds on top of the pickups already recommended, not his stand-alone gain
                    d.update(recommend=False, dpwin=more[0], dplayoff=more[1], exp_dpwin=more[0] * d["p_claim"],
                             exp_dplayoff=more[1] * d["p_claim"], on_top_of=[x["add"] for x in picked])
                    continue
                d.update(dpwin=more[0], dplayoff=more[1], exp_dpwin=more[0] * d["p_claim"], exp_dplayoff=more[1] * d["p_claim"])
                had = both
            else:
                had = (d["dpwin"], d["dplayoff"])
            picked.append(d)
        return out
    # Combo: best waiver claim (dropping the lowest-value player) + best instant add (dropping the 2nd-lowest).
    # If the claim fails you still have the instant add, so value = p*both + (1-p)*instant-only.
    claims = [d for d in out if d["waivers"] and not d.get("ir_stash")]
    instants = [d for d in out if not d["waivers"] and not d.get("ir_stash")]
    rest = [p for p in drops if p != drop]
    if claims and instants and rest:
        cl, ins, drop2 = claims[0], instants[0], rest[0]
        today_s = snap.now.date().isoformat()
        ws_c = waiver_status(snap, cl["add"], cfg)
        both = [p for p in r["players"] if p not in (drop, drop2)] + [cl["add"], ins["add"]]
        dpw_b, dpo_b = run_roster(both, {cl["add"]: ws_c["clears"].isoformat() if ws_c.get("clears") else today_s,
                                         ins["add"]: today_s})
        only = [p for p in r["players"] if p != drop2] + [ins["add"]]
        dpw_i, dpo_i = run_roster(only, {ins["add"]: today_s})
        pc = cl["p_claim"]
        out.append(dict(combo=True, add=f"{snap.pname(cl['add'])} (claim) + {snap.pname(ins['add'])} (now)",
                        drop=(snap.pname(drop) if drop else None), drop2=(snap.pname(drop2) if drop2 else None), claim=snap.pname(cl["add"]), instant=snap.pname(ins["add"]), bid=cl["bid"], p_claim=pc, budget_left=budget - cl["bid"],
                        dpwin=pc * dpw_b + (1 - pc) * dpw_i, dplayoff=pc * dpo_b + (1 - pc) * dpo_i,
                        exp_dpwin=pc * dpw_b + (1 - pc) * dpw_i, exp_dplayoff=pc * dpo_b + (1 - pc) * dpo_i,
                        instant_only=(dpw_i, dpo_i), both=(dpw_b, dpo_b), waivers=True, recommend=False,
                        claim_deadline=cl.get("claim_deadline"), add_mu=None, drop_mu=None))
    return out


def plan_text(plan, pid, today) -> str:
    """Where the plan that priced this pickup plays him, e.g. "UTIL tonight 7:00 PM, SG Thu 6:30 PM"."""
    parts = []
    for sp in plan.slots:
        for st in sp.seq:
            if st.pid != pid or not getattr(st.game, "tip", None):
                continue
            t = st.game.tip.strftime("%I:%M %p").lstrip("0")
            when = f"tonight {t}" if st.game.date == today else f"{st.game.tip:%a} {t}"
            parts.append((st.game.tip, f"{sp.slot} {when}"))
    return ", ".join(x for _, x in sorted(parts))


def _price_free_spots(out, spots, wc, budget, weeks_left, p_win_claim):
    """Bids when there are empty spots. The alternative to a claim is not an empty spot but the free agent we could
    add there right now for $0, so a claim is worth (and bids) only what it adds over that player."""
    free = sorted((d["dplayoff"] for d in out if not d["waivers"]), reverse=True)
    free_pw = sorted((d["dpwin"] for d in out if not d["waivers"]), reverse=True)
    if len(free) < spots:
        return
    for d in out:
        if not d["waivers"]:
            continue
        gain, gain_pw = d["dplayoff"] - max(0.0, free[spots - 1]), d["dpwin"] - max(0.0, free_pw[spots - 1])
        raw = wc["faab_k"] * gain * 100 * budget / weeks_left
        d["bid"] = int(max(wc["faab_min_bid"], min(raw, wc["faab_max_frac"] * budget)))
        d["p_claim"] = p_win_claim(d["bid"])
        d["budget_left"] = budget - d["bid"]
        d["exp_dplayoff"], d["exp_dpwin"] = d["dplayoff"] * d["p_claim"], d["dpwin"] * d["p_claim"]
        d["recommend"] = bool(gain * d["p_claim"] * 100 >= wc["free_spot_playoff_pp"]
                              or gain_pw * d["p_claim"] * 100 >= wc["free_spot_pwin_pp"])


def value_ros_of(book_ros, snap, pid):
    from optimize.trades import player_week_value
    return player_week_value(book_ros, snap, pid)



def claim_probability(snap, cfg, bid: int) -> float:
    """Chance a FAAB claim at `bid` wins. Simple and explicit: each other team that can afford to outbid us
    (remaining budget > bid) is assumed to put in a competing higher claim with probability rival_interest
    (config, default 0.15). Equal bids go to the better waiver position (lower number), so a rival who can
    only match counts only if his waiver_position is better than ours."""
    wc = cfg["waivers"]
    q = getattr(snap, "rival_interest", None) or wc.get("rival_interest", 0.15)
    total = snap.league["settings"].get("waiver_budget", 0)
    me = snap.roster(cfg["roster_id"])
    my_pos = (me.get("settings") or {}).get("waiver_position", 99)
    p = 1.0
    for r in snap.rosters:
        if r["roster_id"] == cfg["roster_id"]:
            continue
        st = r.get("settings") or {}
        left = total - (st.get("waiver_budget_used") or 0)
        if left > bid or (left == bid and st.get("waiver_position", 99) < my_pos):
            p *= (1 - q)
    return p



def calibrate_rival_interest(transactions, n_rivals: int, prior=0.15, prior_n=4):
    """From this season's waiver claims: share of claimed players that drew a competing (failed) claim,
    turned into a per-rival chance: q = 1 - (1 - share)^(1/rivals). Shrunk toward the prior with prior_n
    pseudo-claims because the sample is small."""
    won, contested = set(), set()
    for t in transactions or []:
        if t.get("type") != "waiver":
            continue
        for p in (t.get("adds") or {}):
            key = (p, t.get("leg"))
            if t.get("status") == "complete":
                won.add(key)
            else:
                contested.add(key)
    n = len(won)
    if n == 0:
        return prior
    share = len(won & contested) / n
    q = 1 - (1 - share) ** (1 / max(1, n_rivals))
    return (q * n + prior * prior_n) / (n + prior_n)
