"""Sleeper NBA decision engine.

  python main.py --mode pregame|postgame|auto [--dry-run]
  python main.py --backtest --weeks 1-5
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import re
import traceback

QUIET = False   # CI / --quiet: never print league data (public Actions logs)


def scrub(msg: str) -> str:
    msg = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "<email>", str(msg))
    return re.sub(r"eyJ[A-Za-z0-9_.-]+", "<token>", msg)[:200]
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from data.loader import load  # noqa: E402
from model.distributions import ModelBook, completed_logs  # noqa: E402
from optimize import backtest as bt  # noqa: E402
from optimize import trades as tr  # noqa: E402
from optimize import waivers as wv  # noqa: E402
from optimize.montecarlo import Draws, p_win, solve_team  # noqa: E402
from optimize.season import SeasonSim  # noqa: E402
from optimize import selfcheck as _sc  # noqa: E402
from report import email as em  # noqa: E402
from data import locks as lk  # noqa: E402


def load_cfg(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_state(cfg):
    p = ROOT / cfg["state_file"]
    try:
        return json.loads(p.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


def save_state(cfg, st):
    p = ROOT / cfg["state_file"]
    p.parent.mkdir(parents=True, exist_ok=True)
    st["pregame_sent"] = st.get("pregame_sent", [])[-30:]
    st["finals_alerted"] = st.get("finals_alerted", [])[-300:]
    st["lock_alerts"] = st.get("lock_alerts", [])[-300:]
    st["status_alerts"] = st.get("status_alerts", [])[-100:]
    p.write_text(json.dumps(st, indent=1), encoding="utf-8")


def tip_str(g):
    return g.tip.strftime("%a %-I:%M%p") if g and g.tip and sys.platform != "win32" else (g.tip.strftime("%a %#I:%M%p") if g and g.tip else "?")


def game_str(g):
    return ("vs " if g.home else "@") + g.opp if g else ""


# ---------------------------------------------------------------------------------------- engine
class _SkipTrades(Exception):
    pass


def analyse(snap, cfg, mode, timings, state=None):
    sims = cfg["sims"]
    rid = cfg["roster_id"]
    snap.my_rid = rid               # lock.infer_slots needs to know which roster is ours
    W = snap.week
    wdates = {g.date for gs in snap.team_games.values() for g in gs if g.week == W}
    book = ModelBook(completed_logs(snap.logs, snap.team_games), snap.players, snap.proj, cfg, proj_dates=wdates)
    book.today = snap.now.date().isoformat()      # "Out but still projected" only applies to tonight's game
    from data import news as nw
    from data.sleeper import SleeperClient
    news_client = SleeperClient(cfg["cache_dir"], cfg["http"]["timeout_s"], cfg["http"]["retries"], offline=getattr(snap, "offline", False))
    snap.failures += nw.apply(snap, cfg, news_client, book)
    from model import news_llm
    llm_status, llm_notes = "skipped", []
    if mode == "pregame" and cfg.get("news_llm", {}).get("enabled"):
        try:
            feed = news_client.get(news_llm.NEWS_URL, "espn/news.json", max_age_h=0.25)
            llm_status, llm_notes = news_llm.run(snap, cfg, book, state if state is not None else {}, mode, news_feed=feed)
        except Exception as e:
            llm_status, llm_notes = "failed", [f"AI news step failed ({type(e).__name__}); rule-based news only."]
    timings["news_llm"] = llm_status
    if llm_status == "ok":
        timings["news_llm_adjusted"] = len(llm_notes)
        u = getattr(book, "news_llm_usage", None)
        if u and not QUIET:
            print(f"news_llm usage: {u['input_tokens']} in / {u['output_tokens']} out tokens, ~${u['usd']}")
    else:
        snap.lock_notes = list(getattr(snap, "lock_notes", [])) + llm_notes   # shown under Assumptions
    draws = Draws(book, sims["n_week"], sims["seed"], live=getattr(snap, "live_points", None))
    t = time.time()
    opp_rid = snap.opponent_rid(rid)
    teams = {}
    for r in snap.rosters:
        if r["roster_id"] != rid:
            teams[r["roster_id"]] = solve_team(snap, r["roster_id"], book, draws)
    opp = teams[opp_rid]
    me = solve_team(snap, rid, book, draws, vs=opp.totals)
    # self-check: re-test every lock/ride/bench call against all its options on the same paths
    from optimize import selfcheck as sc
    try:
        dec_checks = sc.check_decisions(snap, book, me, opp.totals, draws)
    except Exception as e:
        dec_checks = []
        snap.failures.append(f"Self-check of lock calls failed ({type(e).__name__})")
    # "also considered" + swap self-check BEFORE anything is rendered; an overturned swap becomes the plan
    t_alt = time.time()
    from optimize import alternatives as alt
    considered, swap_checks, vals = [], [], None
    try:
        book_ros_alt = ModelBook(completed_logs(snap.logs, snap.team_games), snap.players, snap.proj, cfg, proj_dates=wdates, ros=True)
        from optimize.season import return_dates as _rdates0
        book_ros_alt.return_dates = _rdates0(getattr(book, "news_items", None), snap.players)
        vals = {str(p): tr.player_week_value(book_ros_alt, snap, str(p)) for p in snap.roster(rid)["players"]}
        considered = alt.evaluate(snap, cfg, book, me, opp.totals, draws, vals)
        swap_checks = sc.check_swaps(considered, opp.totals)
        flips = [(c, w) for c, w in zip([c for c in considered if c["runners_up"] and c["pick"].get("tot") is not None], swap_checks)
                 if w["overturned"]]
        if flips:
            from optimize.montecarlo import build_plan, simulate_plan
            day0 = min(d for d in me.plan.day_assign) if me.plan.day_assign else snap.now.date().isoformat()
            for c, w in flips:
                best = max(c["runners_up"], key=lambda r: r["pwin"])
                if best["source"] == "bench":
                    me.inputs["pinned"][(best["pid"], day0)] = c["slot_index"]
            me.plan = build_plan(book, me.inputs, {d.slot_index: d.choice for d in me.decisions})
            me.totals = simulate_plan(me.plan, draws)
            considered = alt.evaluate(snap, cfg, book, me, opp.totals, draws, vals)
            swap_checks = sc.check_swaps(considered, opp.totals)
            for w in swap_checks:
                w["applied"] = True
            snap.lock_notes = list(getattr(snap, "lock_notes", [])) + [f"Self-check replaced {len(flips)} swap(s) with a better option."]
    except Exception as e:
        snap.failures.append(f"'Also considered' analysis failed ({type(e).__name__})")
    timings["alternatives_s"] = round(time.time() - t_alt, 1)
    teams[rid] = me
    # backstop: the engine's counting score per slot must match what Sleeper credits (Dec 19 2026: x=None vs 35)
    from optimize import scorecheck as scc
    try:
        score_mismatches = scc.cross_check(snap, me.states, rid, W)
    except Exception as e:
        score_mismatches = []
        snap.failures.append(f"Score cross-check failed ({type(e).__name__})")
    if score_mismatches:
        snap.failures.append(f"Score cross-check: {len(score_mismatches)} slot(s) disagree with Sleeper; bench calls for them held")
    timings["week_engine_s"] = round(time.time() - t, 1)
    pw = p_win(me.totals, opp.totals)
    margin = me.totals - opp.totals
    m_me, m_opp = snap.matchup(rid), snap.matchup(opp_rid)

    # ---------------- tonight's lineup
    tl = build_tonight_lineup(snap, me, book, rid, wdates)
    today, lineup_date, plays_on = tl["today"], tl["lineup_date"], tl["plays_on"]
    lineup, moves, tonight, used = tl["lineup"], tl["moves"], tl["tonight"], tl["used"]
    try:
        streams = same_night_streams(snap, me, draws, opp.totals, lineup_date, book)
    except Exception as e:
        streams = []
        snap.failures.append(f"Same-night stream pricing failed ({type(e).__name__})")
    for st_ in streams:
        if st_["applied"]:
            moves.append(st_["text"])

    locked_list = [f"{snap.pname(s.pid)} {s.x:.1f} ({s.lock_source or 'inferred'})" for s in me.states if s.locked]

    # ---------------- lock / ride calls
    locks = []
    LABEL = {"lock": "LOCK", "hold": "RIDE", "ride": "BENCH"}
    for d in me.decisions:
        pwmap = {"lock": d.pwin_lock, "hold": d.pwin_hold, "ride": d.pwin_bench}
        chosen = pwmap[d.choice]
        others = [v for k, v in pwmap.items() if k != d.choice and v is not None]
        dp = chosen - max(others) if others else 0.0
        note = "" if d.lockable else "not lockable (benched since that game began)"
        if d.choice == "ride":
            note = (note + "; " if note else "") + f"benching {snap.pname(d.pid)} forfeits his {d.x:.1f}"
        locks.append(dict(decision=LABEL[d.choice], player=snap.pname(d.pid), slot=d.slot, x=d.x,
                          threshold=d.threshold if d.lockable else None, pw_lock=d.pwin_lock, pw_hold=d.pwin_hold,
                          pw_bench=d.pwin_bench, pw_ride=d.pwin_ride, dpwin=dp, note=note, deadline=tip_str(d.next_game)))
    locks.sort(key=lambda d: -abs(d["dpwin"]))

    assumptions = []
    waivers = trades = None
    playoff = None
    # Pickups run in every email while a roster spot is empty (Dec 29 2026: the 5:03 AM post-game email had none);
    # trades stay pre-game only.
    spots_open = wv.open_spots(snap, rid)
    if mode == "pregame" or spots_open > 0:
        try:
            t = time.time()
            book_ros = ModelBook(completed_logs(snap.logs, snap.team_games), snap.players, snap.proj, cfg, proj_dates=wdates, ros=True)
            from optimize.season import return_dates as _rdates
            book_ros.return_dates = _rdates(getattr(book, "news_items", None), snap.players)
            wt = {k: v.totals for k, v in teams.items()}
            full = SeasonSim(snap, cfg, book_ros, wt, sims["n_season"], sims["seed"])
            base = full.run()[0]
            playoff = base[rid]
            timings["season_base_s"] = round(time.time() - t, 1)
            values = {str(p): tr.player_week_value(book_ros, snap, str(p)) for p in snap.roster(rid)["players"]}
            t = time.time()
            try:
                res = wv.evaluate(snap, cfg, book, book_ros, me, opp, full, base, tonight | used, values)
                waivers = [dict(w, add=snap.pname(w["add"]), drop=(snap.pname(w["drop"]) if w.get("drop") else None),
                                ir_stash_name=(snap.pname(w["ir_stash"]) if w.get("ir_stash") else None)) for w in res]
            except Exception as e:
                assumptions.append(f"Waiver analysis failed: {type(e).__name__}: {e}")
            timings["waivers_s"] = round(time.time() - t, 1)
            t = time.time()
            try:
                if mode != "pregame":
                    raise _SkipTrades
                screen = SeasonSim(snap, cfg, book_ros, wt, sims["n_season_screen"], sims["seed"] + 1)
                screen.mu_cache = full.mu_cache
                base_s = screen.run()[0]
                res, ncand = tr.search(snap, cfg, book_ros, screen, base_s, full, base, rid)
                trades = [dict(t_, team=snap.team_name(t_["rid"]), give=" + ".join(map(snap.pname, t_["give"])),
                               get=" + ".join(map(snap.pname, t_["get"]))) for t_ in res[: cfg["trades"]["show"]]]
                timings["trade_candidates_screened"] = ncand
            except _SkipTrades:
                pass
            except Exception as e:
                assumptions.append(f"Trade search failed: {type(e).__name__}: {e}")
            timings["trades_s"] = round(time.time() - t, 1)
            sd = full.sd
            assumptions.append(f"Playoff odds now {playoff * 100:.1f}% (season sim {sims['n_season']:,} runs; team weekly SD {sd:.1f} from league history; "
                               f"top {cfg['season']['playoff_teams']}, division winners in, tiebreak record then PF).")
        except Exception as e:
            assumptions.append(f"Season sim failed: {type(e).__name__}: {e}")
            if not QUIET:
                traceback.print_exc()

    # ---------------- assumptions / freshness
    ip = cfg["model"]["injury_play_prob"]
    inj = [f"{snap.pname(s)} {snap.players[s].get('injury_status')}" for s in snap.roster(rid)["players"]
           if snap.players.get(s, {}).get("injury_status") and s not in (snap.roster(rid).get("reserve") or [])]
    assumptions += [
        f"P(play): healthy {ip['healthy']}, Questionable/GTD/DTD {ip['GTD']}, Doubtful {ip['Doubtful']}, Out/Sus 0 "
        f"(Out but still projected by Sleeper for tonight: {cfg['model'].get('out_but_projected_p', 0)}, check before tip). DNP = 0 pts.",
        "My active players with an injury tag: " + (", ".join(inj) if inj else "none"),
        ("Locks read from Sleeper (matchup_legs.starters_games, read-only)." if snap.api_locks is not None else
         "Locks are inferred (public API has no lock field). A counting score whose next game hasn't tipped is shown as an open call; if you already locked it, ignore the call."),
        f"Mean = blend recency (half-life {cfg['model']['half_life_games']} g) / season / Sleeper projection "
        f"({cfg['model']['blend_weights']['recency']}/{cfg['model']['blend_weights']['season']}/{cfg['model']['blend_weights']['projection']}); "
        f"opponent adj capped ±{cfg['model']['opp_adjust_cap'] * 100:.0f}%. {sims['n_week']:,} week sims, seed {sims['seed']}.",
        "Opponent modelled as best lineup + threshold lock policy (expected-points optimal).",
        f"Data as of {snap.now:%a %b %d %I:%M %p} CT. {sum(v == 'live' for v in snap.freshness.values())} feeds live; from cache by design: "
        + (", ".join(sorted({k.split('/')[0].replace('.json', '') for k, v in snap.freshness.items() if v == 'cache'})) or "none")
        + " (players <=24h, schedule <=15 min, completed weeks <=12h)"
        + ("; STALE fallback: " + ", ".join(k for k, v in snap.freshness.items() if v == 'stale-cache') if 'stale-cache' in snap.freshness.values() else "") + ".",
    ]
    assumptions += [s.conflict.strip() for s in me.states if s.conflict]
    age_note = status_age_note(snap)
    if age_note:
        assumptions.insert(0, age_note)
    from optimize.selfcheck import proj_crosscheck
    flags = proj_crosscheck(snap, book, [str(p) for p in snap.roster(rid)["players"] + snap.roster(opp_rid)["players"]])
    my_pids = {str(p) for p in snap.roster(rid)["players"]}
    if flags:
        assumptions.append("Projection cross-check (ours vs Sleeper, >15% apart; ours follows actual season scoring): " + "; ".join(
            f"{snap.pname(f['pid'])}{'' if f['pid'] in my_pids else ' (opponent)'} {f['date'][5:]} {f['ours']:.1f} vs {f['sleeper']:.1f} (season avg {f['season']}, {f['gp']} GP)" for f in flags))
    mine_opp = [str(p) for p in snap.roster(rid)["players"] + snap.roster(opp_rid)["players"]]
    for pid in mine_opp:
        adj = getattr(book, "news", {}).get(pid)
        if adj:
            pass          # shown in the "News that moved the odds" section
    assumptions += getattr(snap, "lock_notes", [])
    stale = [s for s in me.states if s.pending]
    if stale:
        assumptions.append("Stats not yet posted for: " + ", ".join(snap.pname(s.pid) for s in stale) + " (treated as unknown).")
    assumptions += [f"SOURCE FAILURE: {f}" for f in snap.failures]

    # deadlines for the scheduler: instant pickups close at the player's tip; claims at the nightly run
    dl = []
    for w in (waivers or []):
        if not w.get("recommend"):
            continue
        if w.get("waivers") and w.get("claim_deadline"):
            dl.append({"kind": "claim", "at": datetime.combine(snap.now.date(), datetime.min.time(), tzinfo=snap.now.tzinfo).replace(hour=23, minute=59).isoformat()})
        elif w.get("until"):
            team = snap.players.get(next((p for p, v in snap.players.items() if snap.pname(p) == w["add"]), ""), {}).get("team")
            g = next((g for g in snap.week_games(team) if g.date == snap.now.date().isoformat() and g.tip and not g.started), None) if team else None
            if g:
                dl.append({"kind": "pickup", "at": g.tip.isoformat()})
    if state is not None:
        state["deadlines"] = dl
    n_actions = len(moves) + sum(1 for d in locks if d["decision"] == "LOCK") + sum(1 for w in waivers or [] if w["recommend"])
    ctx = dict(date=snap.now.strftime("%a %b %d"), pwin=pw, n_actions=n_actions, lineup_date=lineup_date,
               tonight_recs=tonight_recs(snap, tl, book, rid),
               snapshot=dict(week=W, me=snap.team_name(rid), opp=snap.team_name(opp_rid), opp_owner=snap.owner_name(opp_rid),
                             my_score=m_me["points"], opp_score=m_opp["points"], my_ev=me.ev, opp_ev=opp.ev,
                             margin=float(margin.mean()), margin_p10=float(np.percentile(margin, 10)),
                             margin_p90=float(np.percentile(margin, 90))),
               lineup=lineup, bench_tonight=tl["bench_tonight"],
               moves=moves, locks=locks, locked_list=locked_list, waivers=waivers, trades=trades, assumptions=assumptions,
               playoff=playoff, streams=streams)
    # forward calibration test: log our P(win) and a Sleeper-style one (state only; scored at week end)
    from optimize import calibration as cal
    try:
        if state is not None:
            cal.log_run(snap, cfg, state, pw, cal.sleeper_style_pwin(snap, cfg))
            ctx["calibration"] = cal.footer_line(state)
    except Exception as e:
        snap.failures.append(f"Calibration logging failed ({type(e).__name__})")
    snap._cfg = cfg
    ctx.update(build_view(snap, cfg, mode, me, book, locks, moves, tonight | used, lineup_date, plays_on, ctx))
    for card in pickup_cards(snap, waivers, tonight, lineup_date, today):
        ctx.setdefault("move_cards", []).insert(0, card)
    # "Why not pull him?" for every unlocked starter, on the same paths
    try:
        wnp = alt.why_not_pull(snap, cfg, book, me, opp.totals, draws, values_ros=vals)
    except Exception as e:
        wnp = {}
        snap.failures.append(f"'Why not pull' check failed ({type(e).__name__})")
    for row in ctx.get("players") or []:
        pid = next((s.pid for s in me.states if s.pid and snap.pname(s.pid) == row["name"]), None)
        w = wnp.get(pid)
        if row["group"] != "OPEN" or not w:
            continue
        row["why_not_pull"] = why_not_pull_text(row["name"], w, w.get("best_fa"))
        if w.get("fa_better") and not w["pull_better"]:
            b = w["best_fa"]
            ctx.setdefault("move_cards", []).append(dict(
                text=f"Pull {row['name']} now: pick up {b['name']} (instant until his {b['tip']} tip){for_drop(b['drop'])} and start him",
                dpwin=-b["keep_minus"], also_text=row["why_not_pull"],
                kind="pull_fa", out=row["name"], **{"in": b["name"]}, drop=b["drop"], tip=b["tip"], game=""))
        if w["pull_better"] and w["replacement"]:
            ctx.setdefault("move_cards", []).append(dict(
                text=f"Pull {row['name']} now for {w['replacement']['name']} ({w['replacement']['tip']})",
                dpwin=-w["keep_minus_pull"], also_text=row["why_not_pull"],
                kind="pull_bench", out=row["name"], **{"in": w["replacement"]["name"]}, drop=None,
                tip=w["replacement"]["tip"], game=""))
    try:
        ctx["conditional"] = alt.conditional_swaps(snap, cfg, book, me, opp.totals, sims["seed"], sims["n_week"])
    except Exception as e:
        ctx["conditional"] = []
        snap.failures.append(f"Conditional-swap check failed ({type(e).__name__})")
    from optimize import ir as irw        # IR watch: activation needed / close to returning / open IR slot
    try:
        for c in irw.ir_actions(snap, rid):
            if c["kind"] in ("activate", "check"):
                ctx.setdefault("move_cards", []).insert(0, dict(text=c["text"], dpwin=None, also_text=c["also_text"]))
            else:
                ctx["assumptions"].insert(0, f"IR: {c['text']}. {c['also_text']}")
    except Exception as e:
        snap.failures.append(f"IR watch failed ({type(e).__name__})")
    attach_alternatives(ctx, considered, snap)
    timings["selfcheck"] = sc.counts(dec_checks, swap_checks)
    today_s = snap.now.date().isoformat()
    proofs = {r["pid"]: sc.proof_line(r, today_s) for r in dec_checks}
    for row in ctx.get("players") or []:
        pid = next((p for p, nm in ((p, snap.pname(p)) for p in proofs) if nm == row["name"]), None)
        if pid and row["group"] == "OPEN":
            row["proof"] = proofs[pid]
    from data.news import game_model as _gm

    def _d(g):
        t_ = g.tip.strftime("%I:%M").lstrip("0") if g.tip else "?"
        return (t_ if g.date == today_s else f"{g.tip:%a} {t_}") if g.tip else g.date
    for row in ctx.get("players") or []:
        if row["group"] != "OPEN" or row.get("proof"):
            continue
        pid = next((s.pid for s in me.states if s.pid and snap.pname(s.pid) == row["name"]), None)
        if not pid:
            continue
        team = snap.players.get(pid, {}).get("team")
        gl = [g for g in snap.week_games(team) if not g.started] if team else []
        steps = sorted((st for sp in me.plan.slots for st in sp.seq if st.pid == pid),   # he may use several slots
                       key=lambda st: (st.game.date, st.game.tip.isoformat() if getattr(st.game, "tip", None) else ""))
        bar = next((st.threshold for st in steps if st.threshold is not None), None)
        parts = ["Games left: " + (", ".join(f"{_d(g)} ({_sc.game_pct(_gm(book, pid, g)[0].p_play)})" for g in gl) or "none")]
        parts.append(f"lock after tonight if >= {bar:.1f}" if bar is not None else "his last game counts if he stays in")
        row["proof"] = " · ".join(parts)
    for d in ctx.get("do_now") or []:
        pid = next((p for p in proofs if snap.pname(p) == d["player"]), None)
        if pid:
            d["proof"] = proofs[pid]
    rec_adds = {w["add"] for w in ctx.get("waivers") or [] if w.get("recommend") and not w.get("combo") and not w.get("drop")}
    for card in ctx.get("move_cards") or []:
        hit = next((w for w in swap_checks if f"Move {w['pick']} into" in card["text"]), None)
        if hit and hit.get("fa_better") and hit["best"] in rec_adds:
            best_card = max((w for w in swap_checks if w.get("fa_better") and w["best"] == hit["best"]),
                            key=lambda w: w["best_pwin"] - w["pick_pwin"])
            if best_card is not hit:       # one pickup starts in one slot: name it only where it gains the most
                hit = dict(hit, fa_better=False)
        if hit:
            card["proof"] = (f"pick {hit['pick_pwin'] * 100:.1f}% vs {hit['best']} {hit['best_pwin'] * 100:.1f}% "
                             f"({hit['diff'] * 100:+.1f} ± {hit['se'] * 100:.1f}{', tie' if hit['tie'] else ''})"
                             + (f" · self-check: {hit['best']} is better beyond noise, start him instead" if hit["overturned"] else "")
                             + ((f" · {hit['best']} fits your open roster spot (no drop): add him (WAIVERS) and start him here "
                                 f"instead of {hit['pick']}" if not hit.get("best_drop") and hit["best"] in rec_adds else
                                 f" · {hit['best']} scores higher but is a free-agent pickup ({'drop ' + hit['best_drop'] if hit.get('best_drop') else 'no drop needed'}); "
                                 f"roster moves are judged in WAIVERS, so {hit['pick']} is tonight's start") if hit.get("fa_better") else ""))
    from optimize import consistency as cons   # one email, one plan: reconcile to tonight's lineup, then check
    try:
        ctx["reconciled"] = cons.reconcile(ctx, bar_pp=cfg.get("waivers", {}).get("drop_threshold_pwin_pp", 3.0))
        ctx["contradictions"] = cons.contradictions(ctx)
        if ctx["contradictions"]:
            ctx["assumptions"].insert(0, "CHECK FAILED, conflicting instructions: " + "; ".join(ctx["contradictions"])
                                      + ". Follow TONIGHT'S LINEUP.")
            snap.failures.append(f"Consistency check: {len(ctx['contradictions'])} conflict(s)")
    except Exception as e:
        snap.failures.append(f"Consistency check failed ({type(e).__name__})")
    try:                                   # after reconcile: hold every bench/sit/DON'T for a flagged player
        scc.apply(ctx, snap, score_mismatches)
    except Exception as e:
        snap.failures.append(f"Score cross-check hold failed ({type(e).__name__})")
    from optimize import journal as jr     # what this email predicted/recommended, graded by --mode review later
    try:
        ctx["_journal"] = jr.build_entry(snap, cfg, book, me, ctx, mode)
    except Exception as e:
        snap.failures.append(f"Journal entry failed ({type(e).__name__})")
    for f in snap.failures:          # failures raised after the assumptions list was built must still reach the owner
        if f"SOURCE FAILURE: {f}" not in ctx["assumptions"]:
            ctx["assumptions"].insert(0, f"SOURCE FAILURE: {f}")
    return ctx, me


def for_drop(name):
    return f" for {name}" if name else " (no drop needed, you have an open roster spot)"


def attach_alternatives(ctx, considered, snap):
    """Structured 'also considered' data for the renderer: runner-ups per move card, or the best rejected option."""
    from optimize import alternatives as alt
    from optimize.alternatives import describe
    ctx["considered"] = considered
    for card in ctx.get("move_cards") or []:
        hit = next((c for c in considered if c["moved"] and c["pick"]["name"] and f"Move {c['pick']['name']} into" in card["text"]), None)
        if hit:
            card["also"] = [dict(name=r["name"], source=r["source"], drop=r["drop"], pwin=r["pwin"], delta=r["delta"], tie=r["tie"])
                            for r in hit["runners_up"]]
            opts = hit.get("all_options") or hit["runners_up"]
            def one(r):
                if r.get("pwin") is None:
                    return f"{r['name']}: {r['reason']}"
                src = {"bench": "bench", "keep": "keep in slot"}.get(r["source"], alt.fa_label(r["drop"]))
                return (f"{r['name']} ({src}) {r['pwin'] * 100:.1f}% ({r['delta'] * 100:+.1f} ± {(r.get('se') or 0) * 100:.1f}"
                        f"{', tie' if r.get('tie') else ''}): {r.get('reason', '')}")
            card["also_options"] = opts
            card["also_text"] = ("Also considered: " + "; ".join(one(r) for r in opts)) if opts else ""
            extra = [x for x in (hit.get("tiebreak"), hit.get("sleeper_note")) if x]
            if extra:
                card["also_text"] = (card["also_text"] + " " if card["also_text"] else "") + " ".join(extra)
            card["tiebreak"] = hit.get("tiebreak")
    if not ctx.get("move_cards"):
        # a free agent who beats the lineup beyond noise AND clears the pickup bar is an ACTION, not an alternative
        bar = ((getattr(snap, "_cfg", None) or {}).get("waivers") or {}).get("drop_threshold_pwin_pp", 3.0)
        fa_best = None
        for c in considered:
            for r in c.get("runners_up") or []:
                if r["source"] == "FA" and r["delta"] * 100 >= bar and r["delta"] > 2 * (r.get("se") or 0)                         and (fa_best is None or r["delta"] > fa_best[1]["delta"]):
                    fa_best = (c, r)
        if fa_best:
            c, r = fa_best
            dl = f", instant add until his {r['until']} tip" if r.get("until") else ", instant add"
            ctx["move_cards"] = [dict(text=f"Pick up {r['name']} (free agent{dl}){for_drop(r['drop'])} and start him in {c['slot']} tonight",
                                      dpwin=r["delta"], pickup=True,
                                      also_text=f"{r['pwin'] * 100:.1f}% vs {c['pick']['pwin'] * 100:.1f}% keeping the lineup "
                                                f"({r['delta'] * 100:+.1f} ± {(r.get('se') or 0) * 100:.1f}pp; pickup bar +{bar:.1f}pp)")]
            return
        best = None
        for c in considered:
            b = c.get("best_alternative")
            if b and (best is None or b["delta"] > best[1]["delta"]):
                best = (c, b)
        if best:
            c, b = best
            src = "bench" if b["source"] == "bench" else alt.fa_label(b["drop"])
            dpp = b["delta"] * 100
            bar = ((getattr(snap, "_cfg", None) or {}).get("waivers") or {}).get("drop_threshold_pwin_pp", 3.0)
            if b["source"] == "FA":
                why = [f"it's a pickup and {dpp:+.1f}pp this week doesn't clear the +{bar:.1f}pp bar (beyond noise) for a roster move; " + (f"it costs {b['drop']}" if b["drop"] else "no drop needed")]
            elif b.get("tie") or dpp <= 0:
                why = [f"{dpp:+.1f}pp vs keeping the lineup" + (" (within noise)" if b.get("tie") else "")]
            else:
                why = [f"{dpp:+.1f}pp, not beyond noise once the rest of the week is re-planned"]
            ctx["best_alternative"] = dict(slot=c["slot"], name=b["name"], source=b["source"], drop=b["drop"], pwin=b["pwin"],
                                           delta=b["delta"], tie=b["tie"],
                                           text=f"Best alternative: {b['name']} ({src}) into {c['slot']} — {b['pwin'] * 100:.1f}%; lost because " + ", ".join(why) + ".")


def why_not_pull_text(name, w, fa=None):
    """One comparison only: keeping him vs the BEST realistic alternative (a roster player who plays later, or an
    addable free agent). An empty-slot comparison appears only when no replacement exists."""
    last = name.split()[-1]
    cur = w.get("current")
    forfeit = (f"pulling {last} throws away his {cur:.1f}" + (" (live)" if w.get("in_progress") else "")) if cur         else f"pulling {last} gives up his remaining games"
    rep = w.get("replacement")
    options = []
    if rep:   # roster replacement: the pull scenario re-plans with him in the slot
        options.append((w["keep_minus_pull"], w["se"], f"{rep['name']} from your bench ({rep['tip']}, ~{rep['e']:.0f})"))
    if fa:
        options.append((fa["keep_minus"], fa["se"], f"picking up {fa['name']} ({fa['tip']}){for_drop(fa.get('drop', 'your last bench player'))}"))
    if options:
        d, se, who = min(options, key=lambda o: o[0])          # the alternative that comes closest to (or beats) keeping
        verdict = (f"keeping him beats it by {d * 100:+.1f} ± {se * 100:.1f}pp" if d >= 0
                   else f"that is better by {(-d) * 100:+.1f} ± {se * 100:.1f}pp")
        return f"Why not pull him? {forfeit}; the best alternative is {who} - {verdict}."
    d, se = w["keep_minus_pull"], w["se"]
    if w.get("self_refill"):      # the re-plan seats HIM again: "nobody can replace him" would be untrue
        return (f"Why not pull him? {forfeit}, and the re-planned lineup puts him straight back in this slot for his "
                f"next game, so pulling changes nothing ({d * 100:+.1f} ± {se * 100:.1f}pp).")
    return (f"Why not pull him? {forfeit} and nobody can replace him in time; if you bench him with no one to "
            f"replace him, you lose {d * 100:.1f} ± {se * 100:.1f}pp.")


def clock(g, today):
    if not g or not g.tip:
        return "?"
    t = g.tip.strftime("%I:%M %p").lstrip("0")
    return t if g.date == today else f"{g.tip:%a} {t}"


def _ruled_out(book, pid, g):
    """He won't play this game (news-adjusted P(play) <= 0.05, the planner's own cutoff)."""
    from data.news import game_model
    try:
        return game_model(book, pid, g)[0].p_play <= 0.05
    except Exception:
        return False


def _ruled_out_on(snap, book, pid, date):
    if not date:
        return False
    p, g = tonight_p_play(snap, book, pid, date)
    return g is not None and p is not None and p <= 0.05


def tonight_p_play(snap, book, pid, date):
    """(P(play), game) for pid's unstarted game on `date` (None, None if he has none). Uses the news-adjusted
    per-game model; falls back to the player's base P(play)."""
    g = next((g for g in snap.week_games(snap.players.get(pid, {}).get("team")) if g.date == date and not g.started), None)
    if g is None:
        return None, None
    status = (snap.players.get(pid, {}).get("injury_status") or "").lower()
    from data.news import game_model, is_status_conflict
    if status in ("sus", "suspension"):
        return 0.0, g
    if status == "out":
        try:
            if not is_status_conflict(book, pid, g):      # Out and Sleeper doesn't project him either
                return 0.0, g
        except Exception:
            return 0.0, g
    try:
        m, _ = game_model(book, pid, g)
        return (1.0 if m is None else float(m.p_play)), g
    except Exception:
        return float(getattr(book.get(pid), "p_play", 1.0) or 0.0), g


RULED_OUT_P = 0.05      # at or below this P(play) a player is treated as out: never put in tonight's lineup
CHECK_P = 0.9           # below this (GTD / questionable) every move that starts him says to check before tip


def build_tonight_lineup(snap, me, book, rid, wdates):
    """Tonight's lineup table + the moves that get there from the current Sleeper lineup.
    Pure w.r.t. analyse(): reads snap/me/book (and re-seats me.plan chains via reseat_chains).
    Returns dict(today, lineup_date, plays_on, lineup, moves, tonight, used, bench_tonight)."""
    today = snap.now.date().isoformat()
    later_today = sorted(d for d in wdates if d >= today)
    lineup_date = later_today[0] if later_today else today
    plays_on = lambda pid, d: any(g.date == d and not g.started for g in snap.week_games(snap.players.get(pid, {}).get("team")))
    reseat_chains(snap, me, lineup_date, plays_on)
    assign = me.plan.day_assign.get(lineup_date, {})
    plays_on = lambda pid, d: any(g.date == d and not g.started for g in snap.week_games(snap.players.get(pid, {}).get("team")))
    lineup, moves, tonight, changed = [], [], set(), []
    free_shots = []
    used = set()
    open_idx = []
    for sp, stt in zip(me.plan.slots, me.states):
        row = dict(slot=sp.slot, player="—", game="", tip="", lock="", note="")
        if sp.frozen is not None:
            row.update(player=snap.pname(stt.pid), lock="—",
                       note=(f"LOCKED {sp.frozen:.1f} ({stt.lock_source or 'inferred'})" if stt.locked else f"LOCK NOW at {sp.frozen:.1f}"))
            used.add(stt.pid)
        elif sp.keep:
            row.update(player=snap.pname(sp.option_pid), note=f"keep {sp.option:.1f}", lock="—")
            used.add(sp.option_pid)
            if plays_on(sp.option_pid, lineup_date):
                row["note"] += " (has game: LOCK it)"
        elif sp.index in assign and (tonight_p_play(snap, book, assign[sp.index], lineup_date)[0] or 0.0) > RULED_OUT_P:
            pid = assign[sp.index]
            step = next(s for s in sp.seq if s.pid == pid and s.game.date == lineup_date)
            row.update(player=snap.pname(pid), game=game_str(step.game), tip=tip_str(step.game),
                       lock="last game" if step.threshold is None else f"{step.threshold:.1f}")
            used.add(pid)
            tonight.add(pid)
            sw = next((w for w in getattr(me.plan, "swaps", []) or [] if w.applied and w.slot_index == sp.index
                       and w.date == lineup_date and w.early == pid), None)
            if sw is not None:              # same-night stream: the late player goes in after this game
                row["note"] = (f"then: if he scores under {sw.bar:.1f}, bench him and start {snap.pname(sw.late)} "
                               f"before {tip_str(sw.late_game)}")
                used.add(sw.late)
        else:
            open_idx.append(len(lineup))       # nobody planned here tonight: filled in the second pass below
        new_pid = assign.get(sp.index)
        if new_pid and (tonight_p_play(snap, book, new_pid, lineup_date)[0] or 0.0) <= RULED_OUT_P:
            new_pid = None               # ruled out tonight: the planner's pick is dropped, the slot is refilled below
        if new_pid and new_pid != stt.pid:
            changed.append((sp.slot, new_pid, stt))
        tn_step = next((st for st in sp.seq if st.game.date == lineup_date and st.pid == new_pid), None)
        row["then"] = ", ".join(f"{snap.pname(st.pid).split()[-1]} {clock(st.game, today)}" for st in sp.seq
                                if st.game.date > lineup_date or (tn_step is not None and st is not tn_step
                                and st.game.date == lineup_date and st.game.tip and tn_step.game.tip
                                and st.game.tip > tn_step.game.tip))
        lineup.append(row)
    # Second pass: slots nobody is planned into tonight. Fill them so no tonight game is wasted and the fewest
    # moves are needed, in this order: (1) occupant who plays tonight, (2) a displaced starter who plays tonight,
    # (3) a bench player who plays tonight (free shots), (4) occupant without a game, (5) a displaced starter
    # without a game, (6) the slot's next planned player, else "any player w/o game tonight".
    from optimize.lock import eligible as _elig
    tonight_pids = {p for p in assign.values() if (tonight_p_play(snap, book, p, lineup_date)[0] or 0.0) > RULED_OUT_P}
    reserve_now = set(snap.roster(rid).get("reserve") or [])
    starters_now = [x.pid for x in me.states if x.pid]
    elig = lambda p, k: _elig(me.plan.slots[k].slot, snap.players.get(p, {}).get("fantasy_positions"))
    free = lambda p: p and p not in used and p not in tonight_pids and p not in reserve_now
    pick = {}
    from data.news import game_model as _gm

    def plays_tn(p):                     # has a game tonight AND isn't ruled out for it
        pp, g = tonight_p_play(snap, book, p, lineup_date)
        return g is not None and pp > RULED_OUT_P

    def take(k, p, shot):
        pick[k] = (p, shot)
        used.add(p)
        if shot:
            tonight.add(p)
    # The plan chose to keep these starters in: their score stands until their next tip (and is what counts if they are
    # ruled out of it). Seating someone over them forfeits that score, an option the plan already priced as worse, so
    # it is not a "free" shot (Dec 26 2026: the email benched two such starters for bench players).
    held = {d.slot_index: d.x for d in me.decisions or [] if d.choice == "hold" and d.x is not None}
    for k in open_idx:
        stt = me.states[k]
        if k in held and free(stt.pid) and not plays_tn(stt.pid):
            take(k, stt.pid, False)
    for level in range(1, 6):
        for k in open_idx:
            if k in pick:
                continue
            stt = me.states[k]
            if level == 1 and free(stt.pid) and not stt.locked and plays_tn(stt.pid):
                take(k, stt.pid, True)
            elif level == 2:
                c = [p for p in starters_now if free(p) and p != stt.pid and plays_tn(p) and elig(p, k)]
                if c:
                    take(k, max(c, key=lambda p: book.get(p).mu), True)
            elif level == 3:
                c = [p for p in map(str, snap.roster(rid)["players"]) if free(p) and p not in starters_now
                     and plays_tn(p) and elig(p, k)]
                if c:
                    take(k, max(c, key=lambda p: book.get(p).mu), True)
            elif level == 4 and free(stt.pid) and not plays_tn(stt.pid):
                take(k, stt.pid, False)
            elif level == 5:
                c = [p for p in starters_now if free(p) and not plays_tn(p) and elig(p, k)]
                if c:
                    take(k, c[0], False)
    for k in open_idx:
        sp, stt, row = me.plan.slots[k], me.states[k], lineup[k]
        p, shot = pick.get(k, (None, False))
        if p is None:
            p = next((x.pid for x in sp.seq if free(x.pid) and not plays_on(x.pid, lineup_date) and elig(x.pid, k)), None)
            if p:
                used.add(p)
        if shot:
            g_ = next(g for g in snap.week_games(snap.players.get(p, {}).get("team")) if g.date == lineup_date and not g.started)
            bar = f"{sp.value:.1f}" if sp.value else None
            row.update(player=snap.pname(p), game=game_str(g_), tip=tip_str(g_), lock=bar or "—",
                       note="free shot: nobody else plays here tonight")
            free_shots.append(f"start {snap.pname(p)} at {sp.slot}: free shot (nobody else plays there tonight); "
                              + (f"lock him only if he beats {bar}" if bar else "don't lock him unless he has a huge night"))
        else:
            out_tn = bool(p) and plays_on(p, lineup_date)      # has a game tonight but is ruled out for it
            row.update(player=(snap.pname(p) if p else "any player w/o game tonight"), lock="—",
                       note=(f"ruled out tonight; placeholder, nobody else can play {sp.slot} tonight" if out_tn
                             else f"keep in, holding {held[k]:.1f}; no game tonight" if k in held and p == stt.pid
                             else "no game tonight"))
        if p and p != stt.pid:
            changed.append((sp.slot, p, stt))
    for row, stt in zip(lineup, me.states):
        row["was"] = snap.pname(stt.pid) if stt.pid and snap.pname(stt.pid) != row["player"] else ""
    current = {s.pid for s in me.states if s.pid}
    in_lineup = used | tonight
    for slot, pid, stt in changed:       # net changes only: a swap between two UTIL slots isn't a move
        shot_msg = next((m for m in free_shots if m.startswith(f"start {snap.pname(pid)} at {slot}:")), None)
        if pid in current and slot == "UTIL" and next(s.slot for s in me.states if s.pid == pid) == "UTIL":
            continue                     # UTIL <-> UTIL is the same seat for the user
        if shot_msg:
            moves.append(shot_msg)
        elif pid not in current:
            moves.append(f"start {snap.pname(pid)} at {slot}")
        elif not (slot == "UTIL" and next(s.slot for s in me.states if s.pid == pid) == "UTIL"):
            moves.append(f"move {snap.pname(pid)} to {slot}")
    frozen_idx = {sp.index for sp in me.plan.slots if sp.frozen is not None}
    for s in me.states:                  # anyone leaving the lineup: say what it costs
        if not s.pid or s.locked or s.index in frozen_idx or s.pid in in_lineup:
            continue
        cost = f": benching him forfeits his {s.x:.1f}" if s.x is not None else ""
        if s.x is None and not plays_on(s.pid, lineup_date):
            continue
        moves.append(f"bench {snap.pname(s.pid)}" + (cost or " tonight (his game shouldn't count)"))
    # anyone moved in tonight who isn't a sure thing: the move itself says to check his status before tip
    moved_in, conflicts = [], []
    for slot, pid, stt in changed:
        pp, g = tonight_p_play(snap, book, pid, lineup_date)
        if g is None:
            continue
        moved_in.append(pid)
        if pp >= CHECK_P:
            continue
        tag = snap.players.get(pid, {}).get("injury_status") or "questionable"
        from data.news import is_status_conflict
        if is_status_conflict(book, pid, g):
            tag = "listed Out but Sleeper still projects him"
            conflicts.append(pid)
        fallback = snap.pname(stt.pid) if stt.pid and stt.pid != pid else "your current player"
        warn = (f"{tag}, check he's active before his {tip_str(g)} tip; if he's ruled out, leave {fallback} in "
                f"(~{pp:.0%} to play)")
        nm = snap.pname(pid)
        for i, m in enumerate(moves):
            if m.startswith(f"start {nm} at ") or m.startswith(f"move {nm} to "):
                moves[i] = m + ("; " if ": " in m else ": ") + warn
        for row in lineup:
            if row["player"] == nm:
                row["note"] = ((row.get("note") or "") + f" · {tag}: check before tip").lstrip(" ·")
    from data.news import is_status_conflict
    for pid in set(tonight) - set(moved_in):     # starters who stay in while listed Out but still projected
        pp, g = tonight_p_play(snap, book, pid, lineup_date)
        if g is None or not is_status_conflict(book, pid, g):
            continue
        conflicts.append(pid)
        for row in lineup:
            if row["player"] == snap.pname(pid) and "check before tip" not in (row.get("note") or ""):
                row["note"] = ((row.get("note") or "") + f" · listed Out but Sleeper still projects him (~{pp:.0%} to play): "
                               f"check he's active before his {tip_str(g)} tip").lstrip(" ·")
    bench_tonight = [snap.pname(p) for p in map(str, snap.roster(rid)["players"])
                     if snap.pname(p) not in {r["player"] for r in lineup}
                     and p not in set(snap.roster(rid).get("reserve") or [])]
    return dict(today=today, lineup_date=lineup_date, plays_on=plays_on, lineup=lineup, moves=moves,
                tonight=tonight, used=used, bench_tonight=bench_tonight, moved_in=moved_in, conflicts=conflicts)

def pickup_cards(snap, waivers, tonight_pids, lineup_date, today):
    """A recommended pickup for an open roster spot who plays tonight goes on the lineup, as an exact move: who to
    add, which slot, and who sits for him (Dec 29 2026: the pickup was in WAIVERS but tonight's lineup ignored him)."""
    cards = []
    if lineup_date != today:
        return cards
    for w in waivers or []:
        if not w.get("recommend") or w.get("combo") or w.get("drop") or w.get("ir_stash") or w.get("waivers"):
            continue
        tn = w.get("tonight") or {}
        pid = next((p for k, p in tn.items() if snap.pname(p) == w["add"]), None)
        if pid is None:
            continue
        slot = next(k for k, p in tn.items() if p == pid).split("#")[0]
        sits = [snap.pname(p) for p in tonight_pids if p not in set(tn.values())]
        cards.append(dict(text=f"Pick up {w['add']} (open roster spot, no drop) and start him at {slot} tonight"
                               + (f"; {', '.join(sits)} sits" if sits else "")
                               + (f" (instant add until his {w['until']} tip)" if w.get("until") else ""),
                          dpwin=w.get("dpwin"), proof=f"Priced with the whole week re-planned: {w.get('plan', '')}"))
    return cards


def same_night_streams(snap, me, draws, opp_totals, lineup_date, book=None):
    """Tonight's same-night streams (two players, one slot): the ones the plan uses, as an instruction, and the
    best ones it priced but skipped, so the option is always on the page. P(win) on the same paths."""
    from optimize.lineup import with_swap, without_swap
    from optimize.montecarlo import simulate_plan
    out = []
    base = p_win(me.totals, opp_totals)
    shown = 0
    for w in getattr(me.plan, "swaps", []) or []:
        if w.date != lineup_date:
            continue
        if not w.applied:
            shown += 1
            if shown > 3:
                continue
        other = without_swap(me.plan, w) if w.applied else with_swap(me.plan, w)
        pw_o = p_win(simulate_plan(other, draws), opp_totals)
        dp = (base - pw_o) if w.applied else (pw_o - base)
        slot = me.plan.slots[w.slot_index].slot
        e, l_ = snap.pname(w.early), snap.pname(w.late)
        spill = ""
        if w.spill:
            t_slot, t_name = me.plan.slots[w.spill["t"]].slot, snap.pname(w.spill["T"])
            spill = (f"; if you lock him, {l_} still plays: put him into {t_slot} for {t_name} unless "
                     f"{t_name.split()[-1]} scored {w.spill['W']:.1f}+ (then lock {t_name.split()[-1]} too)")
            rs = w.spill.get("reseat")
            if rs:
                b_slot = me.plan.slots[rs["b"]].slot
                spill = (f"; seat {t_name} at {t_slot} and {snap.pname(rs['into_b'])} at {b_slot} tonight so {l_} has "
                         f"a slot to go to" + spill)
        if getattr(w, "freed", None) and w.freed.get("mods"):
            moves = []
            for t, steps in sorted(w.freed["mods"].items()):
                had = {(st.pid, st.game.date) for st in me.plan.slots[t].seq}
                for st in steps:
                    if (st.pid, st.game.date) not in had:
                        moves.append(f"{snap.pname(st.pid)} ({tip_str(st.game)}) at {me.plan.slots[t].slot}")
            if moves:
                spill += f"; if you lock him, {slot}'s later games still count elsewhere: " + ", ".join(moves)
        if w.applied:
            txt = (f"stream {slot} tonight: start {e} ({tip_str(w.early_game)}); after his game, lock him if he scores "
                   f"{w.bar:.1f}+, otherwise bench him and start {l_} before his {tip_str(w.late_game)} tip"
                   f"{spill} ({dp * 100:+.1f}pp vs {l_} alone)")
        else:
            p_lock = None
            if book is not None:
                from data.news import game_model as _gm
                m_, f_ = _gm(book, w.early, w.early_game)
                p_lock = float(m_.p_play * np.mean(m_.mu * f_ * m_.R >= w.bar))
            chance = (f" ({e.split()[-1]} clears {w.bar:.1f} {p_lock:.0%} of the time)" if p_lock is not None else "")
            txt = (f"Also priced: {e} ({tip_str(w.early_game)}) in {slot} before {l_} ({tip_str(w.late_game)}): it only "
                   f"pays if {e.split()[-1]} scores {w.bar:.1f}+ so you lock him{chance}{spill}; {dp * 100:+.1f}pp. "
                   f"Not worth a mid-night swap")
        out.append(dict(slot=slot, early=e, late=l_, bar=w.bar, applied=w.applied, dpwin=dp, gain=w.gain, text=txt,
                        late_tip=tip_str(w.late_game), early_tip=tip_str(w.early_game)))
    return out


def reseat_chains(snap, me, lineup_date, plays_on):
    """The planner numbers its slot chains arbitrarily, which can ask for cosmetic reshuffles (e.g. Bam F->UTIL,
    Queen UTIL->F when both just play tonight). Re-seat each open chain in the slot that needs the fewest moves
    tonight, only where every player in the chain is eligible there. Week value is unchanged."""
    from scipy.optimize import linear_sum_assignment
    from optimize.lock import eligible
    slots = me.plan.slots
    free = [k for k, sp in enumerate(slots) if sp.frozen is None and not sp.keep and sp.option is None
            and me.states[k].x is None and getattr(me.states[k], "in_progress", None) is None]
    if len(free) < 2:
        return
    pos = lambda pid: snap.players.get(pid, {}).get("fantasy_positions")
    tonight = me.plan.day_assign.get(lineup_date, {})
    BIG = 1e6
    cost = []
    for c in free:
        chain = {st.pid for st in slots[c].seq}
        row = []
        for k in free:
            occ = me.states[k].pid
            if not all(eligible(slots[k].slot, pos(p)) for p in chain):
                row.append(BIG)
            elif tonight.get(c) and tonight.get(c) == occ:
                row.append(0)                                  # tonight's player is already in this slot
            elif not tonight.get(c) and (not occ or not plays_on(occ, lineup_date)):
                row.append(0)                                  # nobody plays here tonight; occupant can stay
            else:
                row.append(1)                                  # needs a move
        cost.append([v - (1e-3 if free[i] == c else 0) for i, v in enumerate(row)])
    ri, ci = linear_sum_assignment(cost)
    perm = {free[r]: free[c] for r, c in zip(ri, ci)}         # chain from slot r -> seat k
    if any(cost[r][c] >= BIG for r, c in zip(ri, ci)) or all(a == b for a, b in perm.items()):
        return
    old = {k: (slots[k].seq, slots[k].fallback, slots[k].value) for k in free}
    for src, dst in perm.items():
        slots[dst].seq, slots[dst].fallback, slots[dst].value = old[src]
    for d, a in me.plan.day_assign.items():
        me.plan.day_assign[d] = {perm.get(k, k): v for k, v in a.items()}
    for w in getattr(me.plan, "swaps", []) or []:
        w.slot_index = perm.get(w.slot_index, w.slot_index)
        if w.spill:
            w.spill["t"] = perm.get(w.spill["t"], w.spill["t"])
            if w.spill.get("reseat"):
                w.spill["reseat"]["b"] = perm.get(w.spill["reseat"]["b"], w.spill["reseat"]["b"])
        if getattr(w, "freed", None):
            w.freed["mods"] = {perm.get(k, k): v for k, v in w.freed["mods"].items()}


def build_view(snap, cfg, mode, me, book, locks, moves, in_lineup, lineup_date, plays_on, ctx):
    """Structured, data-driven content for the email layout (report/email.py)."""
    from data.news import game_model, is_status_conflict
    rid = cfg["roster_id"]
    r = snap.roster(rid)
    today = snap.now.date().isoformat()
    dec = {d.pid: d for d in me.decisions}
    callmap = {c["player"]: c for c in locks}
    frozen_idx = {sp.index for sp in me.plan.slots if sp.frozen is not None}
    rows, do_now, dont = [], [], []
    starters = {s.pid for s in me.states if s.pid}
    reserve = set(r.get("reserve") or [])

    def nxt(pid):
        team = snap.players.get(pid, {}).get("team")
        return next((g for g in snap.week_games(team) if not g.started), None) if team else None

    for s in me.states:
        if not s.pid:
            continue
        name = snap.pname(s.pid)
        d = dec.get(s.pid)
        g = s.next_game or nxt(s.pid)
        if s.locked:
            rows.append(dict(group="LOCKED", slot=s.slot, name=name, pill="LOCKED", pts=s.x,
                             reason=f"Banked {s.x:.1f}" + (f" ({s.note.split()[1]})" if s.note.startswith("locked ") else "") + "."))
            continue
        if d is not None and d.choice == "lock":
            team = snap.players.get(s.pid, {}).get("team")
            left = [x for x in snap.week_games(team) if not x.started] if team else []
            left = _sc.playable([(x, game_model(book, s.pid, x)[0].p_play) for x in left])   # never "riding" a ruled-out game
            ride_games = " + ".join(clock(x, today) for x in left) or "no games"
            rows.append(dict(group="OPEN", slot=s.slot, name=name, pill="LOCK NOW", pts=s.x,
                             reason=f"Lock {s.x:.1f} before {clock(g, today)} tip: riding his {len(left)} remaining game(s) ({ride_games}) is worth ~{d.threshold:.1f}."))
            do_now.append(dict(player=name, x=s.x, before=clock(g, today), next_value=d.threshold, ride_games=ride_games,
                               dpwin=callmap.get(name, {}).get("dpwin", 0)))
            continue
        if d is not None and not d.lockable:
            m, _ = game_model(book, s.pid, g) if g else (None, None)
            adj = getattr(book, "news", {}).get(s.pid)
            inj = (adj.status if adj and adj.status else None) or snap.players.get(s.pid, {}).get("injury_status") or "healthy"
            if g and is_status_conflict(book, s.pid, g):
                inj = "listed Out but still projected"
            rows.append(dict(group="OPEN", slot=s.slot, name=name, pill="CAN'T LOCK", pts=s.x,
                             reason=f"Benched after tip earlier, so no lock. {clock(g, today)} counts ({inj}, {m.p_play * 100:.0f}% to play)." if m else
                             "Benched after tip earlier, so no lock."))
            continue
        if d is not None and d.choice == "ride":
            rows.append(dict(group="OPEN", slot=s.slot, name=name, pill="BENCH", pts=s.x,
                             reason=f"Bench him: frees {s.slot} for a player who plays sooner. Forfeits his {s.x:.1f}."))
            continue
        if d is not None:
            rows.append(dict(group="OPEN", slot=s.slot, name=name, pill="RIDE", pts=s.x,
                             reason=f"Has {s.x:.1f}, needs {d.threshold:.1f} to lock. {clock(g, today)} is his better shot."))
            continue
        live_now = (getattr(snap, "live_points", None) or {}).get(s.pid)
        rows.append(dict(group="OPEN", slot=s.slot, name=name, pill="RIDE", pts=(live_now if s.in_progress is not None else s.x),
                         reason=(f"Playing now: {live_now:.1f} so far." if s.in_progress is not None and live_now is not None else
                                 (f"Next game {clock(g, today)}." if g else "No games left; his score stands if he stays in.")),
                         live=s.in_progress is not None))
    slot_of = {sp.index: sp.slot for sp in me.plan.slots}
    for row_ in rows:
        pid_ = next((s_.pid for s_ in me.states if s_.pid and snap.pname(s_.pid) == row_["name"]), None)
        nxt_ = next(((d_, k_) for d_, a_ in sorted(me.plan.day_assign.items()) if d_ > lineup_date
                     for k_, p_ in a_.items() if p_ == pid_), None) if pid_ else None
        if nxt_:
            g_ = next((x for x in snap.week_games(snap.players.get(pid_, {}).get("team")) if x.date == nxt_[0]), None)
            row_["back_in"] = f"{slot_of.get(nxt_[1], '?')} for his {clock(g_, today) if g_ else nxt_[0]} game"
    for pid in map(str, r["players"]):
        if pid in starters:
            continue
        name = snap.pname(pid)
        if pid in reserve:
            from optimize.ir import allowed_statuses
            st_ = snap.players.get(pid, {}).get("injury_status")
            ok = bool(st_ and allowed_statuses((getattr(snap, "league", None) or {}).get("settings", {})).get(st_))
            rows.append(dict(group="IR", slot="IR", name=name, pill="BENCH", pts=None,
                             reason=(f"{st_}." if ok else f"{st_ or 'Healthy'}: no longer IR-eligible, activate him.")))
            continue
        g = nxt(pid)
        starts = pid in in_lineup
        plays_tonight = g is not None and g.date == today
        later = next((d_ for d_, a_ in sorted(me.plan.day_assign.items()) if pid in a_.values() and d_ > today), None)
        team_ = snap.players.get(pid, {}).get("team")
        g_in = next((x for x in snap.week_games(team_) if x.date == later), None) if later and team_ else None
        late_sw = next((x for x in ctx.get("streams") or [] if x["applied"] and x["late"] == name), None)
        if late_sw is not None:
            reason = (f"Goes into {late_sw['slot']} after {late_sw['early']}'s game if {late_sw['early'].split()[-1]} "
                      f"scores under {late_sw['bar']:.1f} (before his {late_sw['late_tip']} tip).")
        elif starts and plays_tonight:
            reason = "Moves into the lineup tonight."
        elif g_in is not None:
            reason = (f"Sits tonight; goes in for his {clock(g_in, today)} game." if plays_tonight else
                      f"Goes in for his {clock(g_in, today)} game.")
        else:
            reason = f"Next game {clock(g, today)}." if g else "No games left this week."
        if g is not None and _ruled_out(book, pid, g):   # Dec 19: "Next game 7:00 PM" for a player ruled out tonight
            nxt_ok = next((x for x in snap.week_games(team_) if not x.started and x.date > g.date
                           and not _ruled_out(book, pid, x)), None) if team_ else None
            reason = f"Ruled out for his {clock(g, today)} game." + (f" Next game he can play: {clock(nxt_ok, today)}."
                                                                     if nxt_ok else " No playable games left this week.")
        rows.append(dict(group="BENCH", slot="BN", name=name, pill="BENCH", pts=None, reason=reason))
    # DON'T cards: tempting swaps that would bench an unlocked starter whose score still counts
    bench_tonight = [p for p in map(str, r["players"]) if p not in starters and p not in reserve and p not in in_lineup
                     and plays_on(p, lineup_date)]
    from optimize.lock import eligible
    for s in me.states:
        d = dec.get(s.pid)
        if not s.pid or s.locked or s.x is None or s.index in frozen_idx or d is None or d.choice == "ride":
            continue
        cands = [p for p in bench_tonight if eligible(s.slot, snap.players.get(p, {}).get("fantasy_positions"))
                 and not _ruled_out_on(snap, book, p, lineup_date)]       # never a "tempting swap" he can't play
        if not cands:
            continue
        best = max(cands, key=lambda p: book.get(p).mu)
        last = snap.players.get(s.pid, {}).get("last_name", snap.pname(s.pid))
        what = "lock option" if s.lockable else "score"
        dont.append(f"Swap {snap.pname(best)} in for {snap.pname(s.pid)} ({s.slot}): benching {last} throws away his {s.x:.1f} {what} for good.")
    rid_opp = snap.opponent_rid(rid)
    news = []
    for pid in [str(p) for p in r["players"]] + [str(p) for p in snap.roster(rid_opp)["players"]]:
        adj = getattr(book, "news", {}).get(pid)
        if adj:
            news.append(f"{snap.pname(pid)}{' (opp)' if pid not in map(str, r['players']) else ''}: " + "; ".join(adj.notes))
    # pair "start X at SLOT" with "bench Y" into one card: "Move X into SLOT, Y to bench"
    import re as _re
    starts = [m for m in moves if m.startswith("start ")]
    benches = [m for m in moves if m.startswith("bench ")]
    others = [m for m in moves if m not in starts and m not in benches]
    move_cards = []

    def pp_for(name):
        for d in me.decisions:
            if d.choice == "ride" and snap.pname(d.pid) == name:
                return callmap.get(name, {}).get("dpwin")
        return None
    from optimize import scorecheck as _scc
    bench_by_name = {_re.match(r"bench (.+?)(:| tonight|$)", b).group(1): b for b in benches}
    lineup_rows_ = ctx.get("lineup") or []
    in_tn = {r_["player"] for r_ in lineup_rows_}
    for st_m in starts:
        mm = _re.match(r"start (.+?) at (\w+)(?:: (.*))?$", st_m)
        x, slot, extra = mm.group(1), mm.group(2), mm.group(3)
        # pair by SLOT: the player tonight's lineup displaces from this seat (not whichever bench line came first)
        lr = next((r_ for r_ in lineup_rows_ if r_["slot"] == slot and r_["player"] == x), None)
        y = lr.get("was") if lr else None
        y = y if y and y not in in_tn else None
        if extra:
            move_cards.append(dict(text=f"Move {x} into {slot}" + (f", {y} to bench" if y else "") + f": {extra}", dpwin=None))
            bench_by_name.pop(y, None)
            continue
        if y:
            bm = bench_by_name.pop(y, None)
            cost = bm.split("forfeits his ")[1] if bm and "forfeits his " in bm else None
            st_y = next((s_ for s_ in me.states if s_.pid and snap.pname(s_.pid) == y), None)
            live_y = st_y is not None and st_y.in_progress is not None
            # say what Sleeper shows for him in this slot (pts is not None: 0.0 is a score, None is none)
            sp_y = _scc.sleeper_points(snap, rid, st_y.pid, index=st_y.index) if st_y is not None else None
            as_of = snap.now.strftime("%I:%M %p").lstrip("0")
            none = (" (his game is in progress: benching him now forfeits it)" if live_y
                    else f" (forfeits the {sp_y:.1f} Sleeper credits him in this slot as of {as_of})" if sp_y is not None and sp_y > 0
                    else f" (Sleeper shows no score for him in this slot as of {as_of})")
            move_cards.append(dict(text=f"Move {x} into {slot}, {y} to bench"
                                   + (f" (forfeits his {cost})" if cost else none), dpwin=pp_for(y)))
        else:
            move_cards.append(dict(text=f"Move {x} into {slot}", dpwin=None))
    benches = list(bench_by_name.values())
    for m in benches + others:
        move_cards.append(dict(text=m[0].upper() + m[1:], dpwin=None))
    return dict(mode=mode, players=rows, do_now=do_now, move_cards=move_cards, dont=dont[:3], news=news,
                lock_source=("Sleeper" if snap.api_locks is not None else "inferred"), read_at=snap.now.strftime("%I:%M %p").lstrip("0"),
                n_sims=cfg["sims"]["n_week"])


# ---------------------------------------------------------------------------------------- auto mode
def open_calls(snap, cfg):
    """[(key, next_tip)] for my open lock/ride decisions (after reported/Sleeper locks are applied)."""
    from optimize.lock import infer_slots
    rid = cfg["roster_id"]
    out = []
    for s in infer_slots(snap, rid, reported=(snap.reported_locks or {}).get(rid)):
        if s.open_decision and s.next_game is not None:
            out.append((f"{s.pid}:{s.next_game.game_id}", s.next_game.tip))
    return out


def tonight_recs(snap, tl, book=None, rid=None):
    """What a later run must re-check: everyone in tonight's lineup whose game hasn't started (moved in OR kept
    in), and active players left out tonight only because a source listed them Out (cleared later = start him)."""
    date = tl["lineup_date"]
    rid = rid if rid is not None else snap.my_rid
    r = snap.roster(rid)
    items = getattr(book, "news_items", None) or {}
    sat = [p for p in map(str, r["players"]) if p not in set(tl.get("tonight") or []) and p not in (r.get("reserve") or [])
           and any(g.date == date and not g.started for g in snap.week_games(snap.players.get(p, {}).get("team")))
           and ((snap.players.get(p, {}).get("injury_status") or "").lower() == "out" or espn_out_now(items.get(p)))]
    pids = list(dict.fromkeys(list(tl.get("moved_in") or []) + sorted(tl.get("tonight") or [])))
    return dict(date=date, pids=pids, conflicts=list(tl.get("conflicts") or []), sat_out=sat)


def cleared_recs(snap, cfg, state, items=None):
    """Keys 'pid:date:up' of players the last email sat because they were listed Out who are no longer Out on
    Sleeper or ESPN before their game starts (not yet alerted)."""
    recs = state.get("tonight_recs") or {}
    date, pids = recs.get("date"), recs.get("sat_out") or []
    if not pids or date != snap.now.date().isoformat():
        return []
    if items is None:
        items = _espn_items(snap, cfg)
    out = []
    for pid in pids:
        g = next((g for g in snap.week_games(snap.players.get(pid, {}).get("team")) if g.date == date), None)
        sl = (snap.players.get(pid, {}).get("injury_status") or "").lower()
        key = f"{pid}:{date}:up"
        if g is not None and not g.started and sl not in ("out", "sus", "ir", "na") and not espn_out_now(items.get(pid)) \
                and key not in state.get("status_alerts", []):
            out.append(key)
    return out


def _espn_items(snap, cfg):
    try:
        from data import news as nw
        from data.sleeper import SleeperClient
        cl = SleeperClient(cfg["cache_dir"], cfg["http"]["timeout_s"], cfg["http"]["retries"], offline=getattr(snap, "offline", False))
        feed = cl.get(nw.URL, "espn/injuries.json", max_age_h=0.25)
        return nw.match(nw.parse(feed), snap.players) if feed else {}
    except Exception:
        return {}


def status_age_note(snap, warn_h=1.0):
    """Sleeper injury tags are only as fresh as the players file: say so when it is old enough to matter."""
    age = getattr(snap, "players_age_h", None)
    if age is None or age <= warn_h:
        return None
    return (f"Sleeper injury tags (Out/GTD/...) were read {age:.1f} h ago" + (" (offline run)" if getattr(snap, "offline", False) else "")
            + ": a status change since then is NOT in this email. Check every tagged player before tip.")


def espn_out_now(item) -> bool:
    return item is not None and (getattr(item, "status", "") or "").lower() == "out"


def ruled_out_recs(snap, cfg, state, items=None):
    """Keys 'pid:date' of players the last sent email moved into tonight's lineup who are now ruled out
    (Sleeper status Out, or a fresh ESPN 'Out') before their game starts, not yet alerted."""
    recs = state.get("tonight_recs") or {}
    date, pids = recs.get("date"), recs.get("pids") or []
    if not pids or date != snap.now.date().isoformat():
        return []
    if items is None:
        try:
            from data import news as nw
            from data.sleeper import SleeperClient
            cl = SleeperClient(cfg["cache_dir"], cfg["http"]["timeout_s"], cfg["http"]["retries"], offline=getattr(snap, "offline", False))
            feed = cl.get(nw.URL, "espn/injuries.json", max_age_h=0.25)
            items = nw.match(nw.parse(feed), snap.players) if feed else {}
        except Exception:
            items = {}
    out = []
    try:        # the same keyword rules the lineup uses: "Day-To-Day ... ruled out for tonight" is a rule-out too
        from data import news as nw
        adjs = nw.build(snap, cfg, {p: items[p] for p in pids if p in items and hasattr(items[p], "short")}) if cfg.get("news") else {}
    except Exception:
        adjs = {}
    for pid in pids:
        g = next((g for g in snap.week_games(snap.players.get(pid, {}).get("team")) if g.date == date), None)
        if g is None or g.started:
            continue
        sl = (snap.players.get(pid, {}).get("injury_status") or "").lower()
        it = items.get(pid)
        espn_out = it is not None and (it.status or "").lower() == "out"
        espn_out = espn_out or (pid in adjs and adjs[pid].params(date, 1.0)[0] <= RULED_OUT_P)
        key = f"{pid}:{date}"
        if pid in (recs.get("conflicts") or []) and not espn_out_now(items.get(pid)):
            pj = ((getattr(snap, "proj", None) or {}).get(pid) or {}).get(date)
            if pj is not None and pj >= (cfg.get("model") or {}).get("out_but_projected_min_pts", 5.0):
                continue      # started knowingly as "listed Out but still projected" with a check-before-tip line
        if (sl == "out" or espn_out) and key not in state.get("status_alerts", []):
            out.append(key)
    return out


def status_change_lines(snap, keys) -> list[str]:
    """One line per player whose status change triggered this email ('pid:date' = ruled out, 'pid:date:up' = cleared)."""
    out = []
    for k in keys or []:
        parts = str(k).split(":")
        if len(parts) < 2:
            continue
        name = snap.pname(parts[0])
        if len(parts) > 2 and parts[2] == "up":
            out.append(f"STATUS CHANGE: {name} is no longer listed Out for {parts[1]}; the lineup below reconsiders him.")
        else:
            out.append(f"STATUS CHANGE: {name} has been ruled out for {parts[1]} since the last email; the lineup below replaces him.")
    return out


def decide_auto(snap, cfg, state):
    """-> (mode, finals_to_mark, label). See optimize/schedule.py for the rules."""
    from optimize import schedule as sch
    sc = cfg["schedule"]
    today = snap.now.date().isoformat()
    games_today = [g for gs in snap.team_games.values() for g in gs if g.date == today]
    tips = [g.tip for g in games_today]
    rid = cfg["roster_id"]
    opp = snap.opponent_rid(rid)
    mine_opp_teams = {snap.players.get(str(p), {}).get("team") for r in (rid, opp) if r for p in snap.roster(r)["players"]} - {None}
    my_tips = [g.tip for g in games_today if g.team in mine_opp_teams and not g.started]
    send, label, _ = sch.pregame_decision(snap.now, tips, my_tips, today in state.get("pregame_sent", []),
                                          sc["pregame_lead_min"], sc["cron_interval_min"], sc["fallback_first_tip"],
                                          have_games=bool(games_today), send_time=sc.get("pregame_send_time"))
    if send:
        return "pregame", [], label
    # a player the last email told you to start tonight has since been ruled out: send a corrected lineup
    hit = ruled_out_recs(snap, cfg, state) + cleared_recs(snap, cfg, state)
    if hit:
        state.setdefault("status_alerts", []).extend(hit)
        state["status_change_now"] = list(hit)
        return "pregame", [], "status-change"
    # pickup / claim deadlines from the last analysed run: alert >= 45 min before, once each
    for d in state.get("deadlines", []) or []:
        at = datetime.fromisoformat(d["at"])
        key = f"{d['kind']}:{d['at']}"
        mins = (at - snap.now).total_seconds() / 60
        if 0 < mins <= sc.get("deadline_alert_min", 60) and key not in state.get("deadline_alerts", []):
            state.setdefault("deadline_alerts", []).append(key)
            return "pregame", [], f"{d['kind']}-deadline"
    # lock window: an open call whose next game tips soon and hasn't been flagged yet
    calls = open_calls(snap, cfg)
    if sch.lock_window_due(snap.now, calls, set(state.get("lock_alerts", [])), sc["lock_window_min"]):
        return "postgame", [], "lock-window"
    r = snap.roster(rid)
    active = [p for p in r["players"] if p not in (r.get("reserve") or [])]
    teams = {snap.players.get(p, {}).get("team") for p in active} - {None}
    yday = (snap.now.date() - timedelta(days=1)).isoformat()
    new_finals, running = [], []
    for t in teams:
        for g in snap.week_games(t):
            if g.date in (today, yday) and g.final and g.game_id not in state.get("finals_alerted", []):
                if (t, g.date) in snap.stat_dates:     # wait until Sleeper has posted the stat lines
                    new_finals.append(g.game_id)
            elif g.started and not g.final and g.tip:
                running.append(g)
    if new_finals:
        # batch: if another of my games should finish within ~25 min, wait for it
        soon = [g for g in running if 0 < (g.tip + timedelta(minutes=150) - snap.now).total_seconds() / 60 < 25]
        if soon:
            return None, [], None
        return "postgame", sorted(set(new_finals)), None
    return None, [], None


def ingest_locks(snap, cfg, a, persist=True):
    """Read lock reports (Gmail replies + --locked) into state/locks.json and onto the snapshot."""
    import os
    path = ROOT / cfg.get("locks", {}).get("file", "state/locks.json")
    store = lk.load_locks(path)
    inbox = None
    user, pwd = os.environ.get(cfg["email"]["user_env"]), os.environ.get(cfg["email"]["password_env"])
    notes = []
    if a.no_imap:
        pass
    elif user and pwd:
        inbox = lk.GmailInbox(user, pwd, cfg.get("locks", {}).get("imap_host", "imap.gmail.com"))
    else:
        notes.append("Lock replies not checked (GMAIL_USER / GMAIL_APP_PASSWORD not set); using stored + inferred locks.")
    notes += lk.ingest(snap, cfg, store, inbox=inbox, manual=a.locked or os.environ.get("LOCKED_INPUT"))
    if persist:
        lk.save_locks(path, store)
    snap.reported_locks = {cfg["roster_id"]: store["weeks"].get(str(snap.week), {})}
    snap.lock_store = store
    snap.lock_notes = notes
    return notes


def lock_debug(snap, cfg):
    """ENCRYPTED review only (never logs): what Sleeper reports for each of our slots next to what the engine reads,
    so a disagreement (Dec 19-20: Sleeper live total 114.5 below the engine's banked locks) can be traced."""
    from optimize.lock import infer_slots
    rid, W = cfg["roster_id"], snap.week
    m = snap.matchup(rid, W) or {}
    api = ((getattr(snap, "api_locks", None) or {}).get(rid)) if getattr(snap, "api_locks", None) is not None else None
    copies = []
    for i in range(8):
        f = Path(cfg["cache_dir"]) / f"matchups/week_{W}_try{i}.json"
        if f.exists():
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
                e = next((x for x in d if x.get("roster_id") == rid), {})
                copies.append(dict(points=e.get("points"), starters=e.get("starters"), starters_points=e.get("starters_points")))
            except Exception:
                pass
    slots = []
    for st in infer_slots(snap, rid):
        team = snap.players.get(st.pid, {}).get("team") if st.pid else None
        gid = (api or {}).get(st.pid) if st.pid else None
        g = next((x for x in snap.week_games(team, W) if str(x.game_id) == str(gid)), None) if gid and team else None
        slots.append(dict(index=st.index, slot=st.slot, pid=st.pid, name=snap.pname(st.pid) if st.pid else None,
                          engine_x=st.x, locked=st.locked, lock_source=st.lock_source, note=st.note,
                          api_game_id=gid, api_game_date=g.date if g else None,
                          logs=[(x.date, x.fp) for x in snap.logs.get(st.pid, []) if x.week == W] if st.pid else [],
                          team_games=[(x.date, str(x.game_id), x.final) for x in snap.week_games(team, W)] if team else []))
    return dict(week=W, served=dict(points=m.get("points"), starters=m.get("starters"), starters_points=m.get("starters_points"),
                                    players_points={k: v for k, v in (m.get("players_points") or {}).items()
                                                    if k in set(map(str, m.get("starters") or []))}),
                meta=(getattr(snap, "matchup_meta", None) or {}).get(int(W)), api_locks_available=api is not None,
                live_copies=copies, slots=slots)


def run_review(cfg, state, now, a, t0):
    """Grade the journal against final results; write the report ENCRYPTED to review_out/ (league data never
    goes to logs or git in the clear). Once a day, after rc.after_hour CT, unless --force."""
    from optimize import journal as jr
    rc = cfg.get("review", {})
    today = now.date().isoformat()
    if not a.force and (state.get("reviewed") == today or now.hour < rc.get("after_hour", 6)):
        print("[review] not due")
        return 0
    if not state.get("journal"):
        print("[review] no journal yet")
        return 0
    snap = load(cfg, now=now, offline=a.offline)
    snap.my_rid = cfg["roster_id"]
    rep = jr.review(snap, cfg, state, today)
    from optimize import ir as irw
    try:
        rep["ir"] = irw.ir_status(snap, cfg["roster_id"])
        rep["ir_actions"] = irw.ir_actions(snap, cfg["roster_id"])
        rep["roster"] = [dict(pid=str(p), name=snap.pname(str(p)), status=snap.players.get(str(p), {}).get("injury_status"))
                         for p in snap.roster(cfg["roster_id"])["players"]]
    except Exception as e:
        rep["ir_error"] = type(e).__name__
    try:
        rep["lock_debug"] = lock_debug(snap, cfg)
    except Exception as e:
        rep["lock_debug_error"] = type(e).__name__
    pub = ROOT / rc.get("pubkey", "review_pubkey.pem")
    out = ROOT / rc.get("out_dir", "review_out")
    out.mkdir(exist_ok=True)
    (out / f"{today}.json.enc").write_bytes(jr.encrypt_report(rep, pub.read_bytes()))
    if not QUIET and a.dry_run:
        print(json.dumps(rep["summary"], indent=1))
    if not a.dry_run:
        state["reviewed"] = today
        save_state(cfg, state)
    kinds = {}
    for it in rep["issues"]:
        kinds[it["kind"]] = kinds.get(it["kind"], 0) + 1
    print(f"[review] {rep['summary'].get('n_forecasts', 0)} forecasts graded; issues {kinds}; {time.time() - t0:.1f}s")
    return 0


# ---------------------------------------------------------------------------------------- main
def main(argv=None):
    global QUIET
    QUIET = "--quiet" in (argv if argv is not None else sys.argv[1:]) or os.environ.get("CI") == "true"
    try:
        return _main(argv)
    except SystemExit:
        raise
    except Exception as e:                     # never dump data into public logs
        if not QUIET:
            raise
        tb = traceback.extract_tb(e.__traceback__)
        where = f"{Path(tb[-1].filename).stem}.{tb[-1].name}" if tb else "?"
        print(f"failed: {type(e).__name__} in {where}: {scrub(e)}")
        return 1


def _main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pregame", "postgame", "auto", "review"], default="auto")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--weeks", default="1-5")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--offline", action="store_true", help="use cached API data only")
    ap.add_argument("--now", help="override current time (ISO, Central) for testing")
    ap.add_argument("--locked", default="", help="comma-separated names you have locked (same as an email reply)")
    ap.add_argument("--no-imap", action="store_true", help="skip reading lock replies from Gmail")
    ap.add_argument("--quiet", action="store_true", help="CI mode: log only mode/result/timings, never league data")
    ap.add_argument("--test", action="store_true", help="test send: subject prefixed [TEST], nothing recorded in state")
    ap.add_argument("--force", action="store_true", help="review: run even if today's review is done")
    a = ap.parse_args(argv)
    cfg = load_cfg(a.config)
    import os
    os.chdir(ROOT)
    tz = ZoneInfo(cfg["timezone"])
    now = datetime.fromisoformat(a.now).replace(tzinfo=tz) if a.now else datetime.now(tz)
    t0 = time.time()
    timings = {}

    if a.backtest:
        lo, hi = (int(x) for x in a.weeks.split("-"))
        snap = load(cfg, now=now, offline=a.offline, extra_proj_weeks=range(lo, hi + 1))
        rows = bt.run(snap, cfg, range(lo, hi + 1), cfg["roster_id"])
        summ = bt.summarize(rows)
        print("week | model | actual | best-possible | starters compared | excluded (0 pts, not in slot)")
        for s in summ:
            print(f"{s['week']:>4} | {s['model']:6.1f} | {s['actual']:6.1f} | {s['oracle']:6.1f} | {s['n']} | {', '.join(s['excluded']) or '-'}")
        tm = sum(s["model"] for s in summ)
        ta = sum(s["actual"] for s in summ)
        print(f"TOTAL | {tm:6.1f} | {ta:6.1f} | {sum(s['oracle'] for s in summ):6.1f} | model - actual = {tm - ta:+.1f}")
        print("\nDecisions that differed (games in order; model pick vs your pick):")
        for s in summ:
            for r in s["diffs"]:
                print(f"  wk{r['week']} {r['name']:<24} games {r['games']} thresholds {r['thresholds']} -> "
                      f"model g{r['model_pick'] + 1}={r['model_pts']:.1f}, you {'g' + str(r['actual_pick'] + 1) if r['actual_pick'] is not None else 'final(DNP)'}={r['actual_pts']:.1f} "
                      f"({r['model_pts'] - r['actual_pts']:+.1f})")
        Path(cfg["cache_dir"], "backtest.json").write_text(json.dumps(rows, indent=1, default=str), encoding="utf-8")
        print(f"\nruntime {time.time() - t0:.1f}s")
        return 0

    state = load_state(cfg)
    if a.mode == "review":
        return run_review(cfg, state, now, a, t0)
    snap = load(cfg, now=now, offline=a.offline)
    timings["load_s"] = round(time.time() - t0, 1)
    ingest_locks(snap, cfg, a, persist=not a.dry_run)
    from data import eligibility as elig
    elig.observe(snap, cfg, state)
    snap.lock_notes = list(getattr(snap, "lock_notes", [])) + elig.apply(snap, cfg, state, snap.lock_store)
    mode, finals, label = a.mode, [], None
    if mode == "auto":
        mode, finals, label = decide_auto(snap, cfg, state)
        if not mode:
            print(f"[auto] nothing to send ({time.time() - t0:.1f}s)" if QUIET else f"[{now:%Y-%m-%d %H:%M} CT] auto: nothing to send")
            if not a.dry_run:
                save_state(cfg, state)    # keeps lineup observations (lock eligibility); cached, not committed
            return 0
    ctx, me = analyse(snap, cfg, mode, timings, state)
    if label == "status-change":
        ctx["status_change"] = status_change_lines(snap, state.pop("status_change_now", []))
    if mode == "postgame" and label != "lock-window" and not ctx["locks"] and not ctx["moves"]:
        print("[postgame] nothing to send (no open calls)")
        state.setdefault("finals_alerted", []).extend(finals)
        if not a.dry_run:
            save_state(cfg, state)
        return 0
    timings["total_s"] = round(time.time() - t0, 1)
    if QUIET and snap.failures:
        timings["source_issues"] = len(snap.failures)
    ctx["assumptions"].append("Runtime: " + ", ".join(f"{k} {v}" for k, v in timings.items()))
    subj, txt, html = em.subject(ctx), em.text(ctx), em.html(ctx)
    if label in ("late", "catch-up", "lock-window", "pickup-deadline", "claim-deadline", "status-change"):
        subj = subj.replace("Sleeper |", f"Sleeper ({label}) |", 1)
    if a.test:
        subj = "[TEST] " + subj
    Path(cfg["cache_dir"], "last_email.html").write_text(html, encoding="utf-8")
    Path(cfg["cache_dir"], "last_email.txt").write_text(subj + "\n\n" + txt, encoding="utf-8")
    if a.dry_run and QUIET:
        print(f"[{mode}] dry run: output suppressed in CI")
        return 0
    if a.dry_run:
        print("Subject:", subj)
        print()
        print(txt)
        return 0
    import os
    if not (os.environ.get(cfg["email"]["user_env"]) and os.environ.get(cfg["email"]["password_env"])):
        print(f"[{mode}] not sent: email secrets not set" if QUIET else f"would send: {subj} (not sent: {cfg['email']['user_env']} / {cfg['email']['password_env']} not set)")
        return 0          # quiet no-op until the secrets exist; nothing marked as sent
    from report.smtp import send
    send(cfg, subj, txt, html)
    if a.test:                      # a test send must not use up today's pregame slot or mark finals
        print(f"[{mode}] test email sent; " + ", ".join(f"{k} {v}" for k, v in timings.items()) if QUIET else f"test sent: {subj}")
        return 0
    if mode == "pregame":
        state.setdefault("pregame_sent", []).append(now.date().isoformat())
    if ctx.get("tonight_recs"):
        state["tonight_recs"] = ctx["tonight_recs"]     # lets a later run catch a late scratch and correct it
    state.setdefault("finals_alerted", []).extend(finals)
    from optimize import schedule as sch   # one reminder per tip cluster: mark calls this email covered
    horizon = cfg["schedule"]["lock_batch_min"] + (cfg["schedule"]["pregame_lead_min"] if mode == "pregame" else 0)
    state.setdefault("lock_alerts", []).extend(k for k in sch.keys_to_mark(now, open_calls(snap, cfg), horizon)
                                               if k not in state["lock_alerts"])
    if ctx.get("_journal"):
        from optimize import journal as jr
        jr.record(state, dict(ctx["_journal"], label=label))
    state["last_run"] = now.isoformat()
    state["last_sent"] = {"at": now.isoformat(), "mode": mode, "subject": subj}
    save_state(cfg, state)
    print(f"[{mode}] sent; " + ", ".join(f"{k} {v}" for k, v in timings.items()) if QUIET else f"sent: {subj}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
