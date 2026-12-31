"""'Also considered': every candidate for every slot that is open tonight, ranked by P(win).

For each starting slot that can take a new player before the next decision point (tonight's games):
  candidates = every non-IR player on my bench who plays tonight
             + every free agent who can be added AND play tonight (instant add: not on waivers, game not
               started), paired with the drop the waiver logic would make
For each candidate we force him into that slot tonight (the slot's current occupant is benched, which
forfeits his counting score - priced in), let the planner re-optimise everything else, and simulate
with the same random numbers as the main run, so P(win) differences are paired comparisons.
"""
from __future__ import annotations

from optimize.lock import eligible
from optimize.montecarlo import build_plan, p_win, simulate_plan, team_inputs

TIE_PP = 0.5


def fa_label(drop):
    return f"FA, drop {drop}" if drop else "FA, no drop needed"


def _tonight(snap, pid, day):
    team = snap.players.get(pid, {}).get("team")
    return next((g for g in snap.week_games(team) if g.date == day and not g.started), None) if team else None


def evaluate(snap, cfg, book, me, opp_totals, draws, values_ros: dict, max_fa: int = 8):
    from data.news import game_model
    from optimize.waivers import free_agents, on_waivers
    rid = cfg["roster_id"]
    day = snap.now.date().isoformat()
    later = sorted(d for d in me.plan.day_assign if d >= day)
    day = later[0] if later else day
    inp = me.inputs or team_inputs(snap, rid)
    r = snap.roster(rid)
    reserve = set(r.get("reserve") or [])
    starters = {s.pid for s in inp["states"] if s.pid}
    choices = {d.slot_index: d.choice for d in me.decisions}
    frozen = set(inp["frozen"]) | {i for i, c in choices.items() if c == "lock"}
    tonight_assign = me.plan.day_assign.get(day, {})

    def run(inp_x, slot, pid, bench_occupant):
        ch = dict(choices)
        occ = next((s for s in inp_x["states"] if s.index == slot), None)
        if bench_occupant and occ is not None and occ.open_decision:
            ch[slot] = "ride"                      # benching him forfeits his counting score
        inp2 = dict(inp_x)
        inp2["pinned"] = {**inp_x["pinned"], (pid, day): slot}
        pl = build_plan(book, inp2, ch)
        tot = simulate_plan(pl, draws)
        run.plans[(slot, pid)] = pl
        return p_win(tot, opp_totals), pl.ev, tot

    run.plans = {}
    bench = [p for p in map(str, r["players"]) if p not in reserve and p not in starters and _tonight(snap, p, day)]
    bench_idle = [p for p in map(str, r["players"]) if p not in reserve and p not in starters and not _tonight(snap, p, day)]
    droppable = [p for p in map(str, r["players"]) if p not in reserve and p not in starters]
    from optimize.waivers import open_spots
    free_spot = open_spots(snap, rid) > 0
    fas = []
    for p in free_agents(snap):
        g = _tonight(snap, p, day)
        if g is None or book.get(p).gp < cfg["waivers"]["min_gp"] or on_waivers(snap, p, cfg):
            continue
        m, f = game_model(book, p, g)
        fas.append((m.expected(f), p))
    fas = [p for _, p in sorted(fas, reverse=True)[:max_fa]]

    out = []
    for s in inp["states"]:
        if s.index in frozen:
            continue
        moved_here = tonight_assign.get(s.index) not in (None, s.pid)
        bench_occ = not moved_here          # moved slot: keep the engine's choices (it already benches whoever it drops)
        occupant_plays = s.pid and _tonight(snap, s.pid, day) is not None
        cands = []
        seated_elsewhere = {p_ for sl, p_ in tonight_assign.items() if sl != s.index}
        for p in bench:
            # already starting tonight in another slot (Dec 31 2026: Giannis and Bam both into UTIL): moving him here
            # is only a seat swap, not an alternative; listing him made each UTIL card say "start the other instead"
            if p in seated_elsewhere:
                continue
            if eligible(s.slot, inp["positions"].get(p) or snap.players.get(p, {}).get("fantasy_positions")):
                pw, ev, tot = run(inp, s.index, p, bench_occ)
                cands.append(dict(pid=p, name=snap.pname(p), source="bench", drop=None, pwin=pw, ev=ev, tot=tot))
        for p in fas:
            if not eligible(s.slot, snap.players.get(p, {}).get("fantasy_positions")):
                continue
            drop = None if free_spot else min((d for d in droppable if d != p), key=lambda d: values_ros.get(d, 0.0), default=None)
            if drop is None and not free_spot:
                continue
            roster = [x for x in map(str, r["players"]) if x != drop] + [p]
            inp_f = team_inputs(snap, rid, roster_override=roster)
            pw, ev, tot = run(inp_f, s.index, p, bench_occ)
            from optimize.waivers import waiver_status
            ws = waiver_status(snap, p, cfg)
            cands.append(dict(pid=p, name=snap.pname(p), source="FA", drop=(snap.pname(drop) if drop else None), pwin=pw, ev=ev, tot=tot,
                              until=ws["until"].strftime("%I:%M %p").lstrip("0") if ws.get("until") else None))
        if not cands:
            continue
        for c in cands:                      # E[pts] tonight (our blend) and Sleeper's own projection, for tie-breaks
            g = _tonight(snap, c["pid"], day)
            m, f = game_model(book, c["pid"], g)
            c["e_pts"] = m.expected(f)
            c["sleeper_proj"] = (snap.proj.get(c["pid"]) or {}).get(g.date)
        cands.sort(key=lambda c: -c["pwin"])
        pick_pid = tonight_assign.get(s.index)
        keep = dict(pid=s.pid, name=snap.pname(s.pid) if s.pid else "—", source="keep", drop=None,
                    pwin=p_win(me.totals, opp_totals), ev=me.ev, tot=me.totals)
        moved = pick_pid is not None and pick_pid != s.pid and pick_pid not in starters
        pick = next((c for c in cands if c["pid"] == pick_pid), None) if moved else keep
        if pick is None:
            pick = keep
        elif moved:                          # the pick IS tonight's plan: price it as the plan, not a pinned re-plan
            pick = dict(pick, pwin=p_win(me.totals, opp_totals), ev=me.ev, tot=me.totals)
        from optimize.selfcheck import paired
        pick_plan = run.plans.get((s.index, pick.get("pid"))) or me.plan
        later_use = {}
        for d_, a_ in pick_plan.day_assign.items():
            for sl, p_ in a_.items():
                if d_ > day:
                    later_use.setdefault(p_, (d_, inp["slot_names"][sl]))
        rest = [c for c in cands if c["pid"] != pick.get("pid")]
        for c in rest:
            c["delta"] = c["pwin"] - pick["pwin"]
            c["se"] = paired(c["tot"], pick["tot"], opp_totals)[1] if pick.get("tot") is not None else 0.0
            c["tie"] = abs(c["delta"]) * 100 < TIE_PP
            m_ = game_model(book, c["pid"], _tonight(snap, c["pid"], day))[0]
            c["ruled_out"] = m_.p_play <= 0.05
            if c["source"] == "FA":
                c["reason"] = (f"free agent: costs a roster spot (drop {c['drop']})" if c["drop"] else
                               "free agent: fits your open roster spot, no drop needed")
            elif m_.p_play < 0.9:
                c["reason"] = f"{snap.players.get(c['pid'], {}).get('injury_status') or 'questionable'}, {m_.p_play * 100:.0f}% to play"
            elif c["pid"] in later_use:
                d_, sl = later_use[c["pid"]]
                c["reason"] = f"more valuable as the {d_[5:]} fallback for {sl}"
            elif c.get("e_pts", 0) < pick.get("e_pts", 0):
                c["reason"] = f"lower E tonight ({c['e_pts']:.1f} vs {pick.get('e_pts', 0):.1f})"
            else:
                c["reason"] = "lower P(win) once the rest of the week is re-planned"
        # a ruled-out player is never an option, not even a priced runner-up ("+0.0, tie" for a player who can't play)
        rest = [c for c in rest if not c.get("ruled_out")]
        idle = [dict(pid=p, name=snap.pname(p), source="bench", drop=None, pwin=None, delta=None, se=None, tie=False,
                     reason="no game tonight" + (f"; used {later_use[p][0][5:]} in {later_use[p][1]}" if p in later_use else ""))
                for p in bench_idle if eligible(s.slot, inp["positions"].get(p) or snap.players.get(p, {}).get("fantasy_positions"))]
        keep_opt = []
        occ_state = next((x for x in inp["states"] if x.index == s.index), None)
        if moved:      # the starter actually displaced tonight (slots can be shuffled, e.g. two UTILs)
            in_tonight = set(tonight_assign.values()) | {x.pid for x in inp["states"] if x.locked}
            displaced = [x for x in inp["states"] if x.pid and x.pid not in in_tonight and x.index not in frozen
                         and _tonight(snap, x.pid, day) and eligible(s.slot, inp["positions"].get(x.pid))]
            if displaced:
                occ_state = displaced[0]
        if moved and occ_state is not None and occ_state.pid and (occ_state.open_decision or _tonight(snap, occ_state.pid, day)):
            if occ_state.open_decision:
                pl_k = build_plan(book, inp, {**choices, s.index: "hold"})
            else:                                    # keep him: he plays his game tonight in this slot
                inp_k = dict(inp)
                inp_k["pinned"] = {**inp["pinned"], (occ_state.pid, day): s.index}
                pl_k = build_plan(book, inp_k, choices)
            t_k = simulate_plan(pl_k, draws)
            pk = p_win(t_k, opp_totals)
            g_k = _tonight(snap, occ_state.pid, day)
            m_k = game_model(book, occ_state.pid, g_k)[0] if g_k else None
            why = (f"{snap.players.get(occ_state.pid, {}).get('injury_status') or 'healthy'}, {m_k.p_play * 100:.0f}% to play; "
                   f"his own game tonight uses the slot") if m_k else "no game tonight; keeping him blocks the slot"
            keep_opt = [dict(pid=occ_state.pid, name=snap.pname(occ_state.pid), source="keep", drop=None, pwin=pk,
                             delta=pk - pick["pwin"], se=paired(t_k, pick["tot"], opp_totals)[1] if pick.get("tot") is not None else 0.0,
                             tie=abs(pk - pick["pwin"]) * 100 < TIE_PP, reason=why)]
        all_bench = keep_opt + [c for c in rest if c["source"] == "bench"] + idle
        best_fa = [c for c in rest if c["source"] == "FA"][:2]
        runners = rest[:3]
        tiebreak = None
        top = runners[0] if runners else None
        if moved and top and top["tie"] and top.get("e_pts", 0) > pick.get("e_pts", 0) and top.get("source") != "FA":
            tiebreak = (f"Statistical tie with {top['name']} ({top['pwin'] * 100:.1f}% vs {pick['pwin'] * 100:.1f}%); "
                        f"he projects higher tonight ({top['e_pts']:.1f} vs {pick['e_pts']:.1f}). Either start is the same on P(win); "
                        f"the lineup above uses {pick['name']}.")
        sl_note = None
        if moved and top and pick.get("sleeper_proj") is not None and top.get("sleeper_proj") is not None:
            ours = pick.get("e_pts", 0) >= top.get("e_pts", 0)
            theirs = pick["sleeper_proj"] >= top["sleeper_proj"]
            if ours != theirs:
                sl_note = (f"Sleeper's projection disagrees: {top['name']} {top['sleeper_proj']:.1f} vs {pick['name']} {pick['sleeper_proj']:.1f} "
                           f"(ours {top.get('e_pts', 0):.1f} vs {pick.get('e_pts', 0):.1f}).")
        out.append(dict(all_options=all_bench + best_fa, tiebreak=tiebreak, sleeper_note=sl_note, slot=s.slot, slot_index=s.index, occupant=snap.pname(s.pid) if s.pid else None,
                        occupant_plays_tonight=bool(occupant_plays), moved=moved, pick=pick, runners_up=runners,
                        # a ruled-out player is never the "best alternative" (Dec 19: "<Out player> (bench) into G")
                        best_alternative=None if moved else next((c for c in runners if not c.get("ruled_out")), None)))
    return out


def describe(c, pick_name=None):
    src = "bench" if c["source"] == "bench" else fa_label(c["drop"])
    tie = " (tie)" if c.get("tie") else ""
    return f"{c['name']} ({src}) {c['pwin'] * 100:.1f}% ({c['delta'] * 100:+.1f}pp){tie}"



def conditional_swaps(snap, cfg, book, me, opp_totals, draws_seed, n, bench_ok=0.95):
    """'If X is confirmed active, swap him in': for questionable bench players with a game tonight, compare
    (on common random numbers) keeping the plan vs pinning X into the slot of the starter he'd replace,
    with X's P(play) set to healthy. Returns [{player, replaces, slot, gain, se, before}]."""
    import copy as _copy
    from data.news import NewsAdj, game_model
    from optimize.montecarlo import Draws
    from optimize.selfcheck import beats, paired
    rid = cfg["roster_id"]
    day = snap.now.date().isoformat()
    inp = me.inputs
    r = snap.roster(rid)
    reserve = set(r.get("reserve") or [])
    starters = {s.pid for s in inp["states"] if s.pid}
    tonight = me.plan.day_assign.get(day, {})
    choices = {d.slot_index: d.choice for d in me.decisions}
    locked = {x.pid for x in inp["states"] if x.locked}
    out = []
    for pid in map(str, r["players"]):
        if pid in starters or pid in reserve or pid in tonight.values():
            continue
        g = _tonight(snap, pid, day)
        if g is None:
            continue
        m, _ = game_model(book, pid, g)
        if m.p_play >= bench_ok:
            continue
        b2 = _copy.copy(book)
        b2.news = dict(getattr(book, "news", {}))
        a = _copy.deepcopy(b2.news[pid]) if pid in b2.news else NewsAdj(pid, "conditional", "Active")
        a.per_date.setdefault(g.date, {})["p"] = cfg["model"]["injury_play_prob"]["healthy"]
        b2.news[pid] = a
        b2._news_cache = {}
        dr = Draws(b2, n, draws_seed, live=getattr(snap, "live_points", None))
        keep_inp = dict(inp)                       # baseline = tonight's planned lineup, held fixed
        keep_inp["pinned"] = {**inp["pinned"], **{(p_, day): sl_ for sl_, p_ in tonight.items()}}
        base = simulate_plan(build_plan(b2, keep_inp, choices), dr)
        best = None
        for sl, occ in tonight.items():
            if occ in locked:
                continue
            if not eligible(inp["slot_names"][sl], inp["positions"].get(pid) or snap.players.get(pid, {}).get("fantasy_positions")):
                continue
            inp2 = dict(inp)
            inp2["pinned"] = {**inp["pinned"], **{(p_, day): sl_ for sl_, p_ in tonight.items() if sl_ != sl}, (pid, day): sl}
            tot = simulate_plan(build_plan(b2, inp2, choices), dr)
            d, se = paired(tot, base, opp_totals)
            if best is None or d > best[0]:
                best = (d, se, sl, occ, _tonight(snap, occ, day))
        if best and beats(best[0], best[1]):
            d, se, sl, occ, og = best
            out.append(dict(player=snap.pname(pid), replaces=snap.pname(occ), slot=inp["slot_names"][sl], gain=d, se=se,
                            before=og.tip.strftime("%I:%M %p").lstrip("0") if og and og.tip else None))
    return out



def why_not_pull(snap, cfg, book, me, opp_totals, draws, values_ros: dict | None = None):
    """For each unlocked starter: P(win) if he stays vs if he is pulled right now (his current / live points
    and his lock option for this game are forfeited; the slot goes to the best player who still has a game
    later, re-planned on the same simulated paths). Returns {pid: {...}}."""
    from data.news import game_model
    from optimize.selfcheck import beats, paired
    rid = cfg["roster_id"]
    inp = me.inputs
    choices = {d.slot_index: d.choice for d in me.decisions}
    keep = me.totals
    out = {}
    lock_now = {d.pid for d in me.decisions if d.choice == "lock"}
    planned = {p for a in me.plan.day_assign.values() for p in a.values()}
    for s in inp["states"]:
        if not s.pid or s.locked or s.index in inp["frozen"] or s.pid in lock_now:
            continue
        if s.x is None and s.in_progress is None:
            continue        # no score and not playing now: sitting him is free; the planner already decides his seat
        inp2 = _pulled(inp, s.pid)
        inp2["options"] = {k: v for k, v in inp["options"].items() if k != s.index}
        inp2["states"] = [x if x.index != s.index else _no_option(x) for x in inp["states"]]
        ch = {k: v for k, v in choices.items() if k != s.index}
        pl = build_plan(book, inp2, ch)
        tot = simulate_plan(pl, draws)
        d, se = paired(keep, tot, opp_totals)
        nxt = pl.slots[s.index].seq[0] if pl.slots[s.index].seq else None
        live = (getattr(snap, "live_points", None) or {}).get(s.pid)
        cur = s.x if s.x is not None else (live if s.in_progress is not None else None)
        rep = None
        starters_now = {x.pid for x in inp["states"] if x.pid}
        if nxt and nxt.pid not in starters_now:     # never name a current starter as the bench replacement
            m, f = game_model(book, nxt.pid, nxt.game)
            rep = dict(name=snap.pname(nxt.pid), tip=nxt.game.tip.strftime("%I:%M %p").lstrip("0") if nxt.game.tip else nxt.game.date,
                       day=nxt.game.date, e=m.expected(f))
        # free agents who can still be added and play later: pull + add + start him in this slot
        from optimize.waivers import free_agents, waiver_status
        from optimize.montecarlo import team_inputs
        r_ = snap.roster(rid)
        reserve_ = set(r_.get("reserve") or [])
        starters_ = {x.pid for x in inp["states"] if x.pid}
        # drop the least valuable bench player the plan doesn't use this week: by rest-of-season value when given
        # (an injured star is worth 0 THIS week but must not be the drop), then by this week's expected points
        droppable = sorted((p for p in map(str, r_["players"]) if p not in reserve_ and p not in starters_ and p not in planned),
                           key=lambda p: (values_ros.get(p, 0.0) if values_ros else 0.0, book.get(p).mu * book.get(p).p_play))
        from optimize.waivers import open_spots
        free_spot = open_spots(snap, rid) > 0
        best_fa = None
        fa_pool = []
        for p in free_agents(snap):
            ws = waiver_status(snap, p, cfg)
            team = snap.players.get(p, {}).get("team")
            g_ = next((g for g in snap.week_games(team) if not g.started), None) if team else None
            if not ws["instant"] or g_ is None or book.get(p).gp < cfg["waivers"]["min_gp"]:
                continue
            m_, f_ = game_model(book, p, g_)
            fa_pool.append((m_.expected(f_), p, g_))
        for _, p, g_ in sorted(fa_pool, key=lambda z: z[0], reverse=True)[:3]:
            if not droppable and not free_spot:
                break
            drop = None if free_spot else droppable[0]
            roster = [x for x in map(str, r_["players"]) if x != drop] + [p]
            inp3 = _pulled(team_inputs(snap, rid, roster_override=roster), s.pid)
            inp3["pinned"] = {**inp3["pinned"], (p, g_.date): s.index}
            inp3["options"] = {k: v for k, v in inp3["options"].items() if k != s.index}
            inp3["states"] = [x if x.index != s.index else _no_option(x) for x in inp3["states"]]
            t3 = simulate_plan(build_plan(book, inp3, ch), draws)
            d3, se3 = paired(keep, t3, opp_totals)
            if best_fa is None or d3 < best_fa["keep_minus"]:
                best_fa = dict(name=snap.pname(p), tip=g_.tip.strftime("%I:%M %p").lstrip("0") if g_.tip else g_.date,
                               keep_minus=d3, se=se3, drop=(snap.pname(drop) if drop else None))
        out[s.pid] = dict(keep_minus_pull=d, se=se, current=cur, in_progress=s.in_progress is not None,
                          replacement=rep, pull_better=beats(-d, se), best_fa=best_fa,
                          self_refill=bool(nxt and nxt.pid == s.pid),
                          fa_better=bool(best_fa and beats(-best_fa["keep_minus"], best_fa["se"])))
    return out


def _pulled(inp, pid):
    """Inputs after benching `pid` right now: he loses his current score (caller drops his option) and the
    game in progress, but stays on the roster, so his later games this week can still be planned."""
    out = dict(inp)
    out["games"] = {p: (gl if p != pid else [g for g in gl if not g.started]) for p, gl in inp["games"].items()}
    out["pinned"] = {k: v for k, v in inp["pinned"].items() if k[0] != pid}
    return out


def _no_option(state):
    import copy as _copy
    x = _copy.copy(state)
    x.x, x.open_decision = None, False
    return x
