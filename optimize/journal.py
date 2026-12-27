"""Recommendation journal + post-game review: grade what each sent email predicted/recommended against what
actually happened, so engine mistakes can be found, reproduced in a test and fixed.

Journal entries live in state["journal"] (Actions cache, never git). The review report contains league data,
so it is only ever written encrypted (see encrypt_report); CI logs get counts only.
"""
from __future__ import annotations

import base64
import json
import math
import os
from datetime import datetime, timedelta

KEEP_DAYS = 21


# ---------------------------------------------------------------------------------------------- journal
def build_entry(snap, cfg, book, me, ctx, mode, label=None):
    """Compact record of one email: per-game forecasts for both rosters, tonight's lineup, lock calls, moves."""
    from data.news import game_model
    rid = cfg["roster_id"]
    opp = snap.opponent_rid(rid)
    preds = {}
    for r in (rid, opp):
        if not r:
            continue
        for pid in map(str, snap.roster(r)["players"]):
            team = snap.players.get(pid, {}).get("team")
            for g in (snap.week_games(team) if team else []):
                if g.started:
                    continue
                try:
                    m, fac = game_model(book, pid, g)
                    scale = float(m.mu) * float(fac)
                    preds[f"{pid}|{g.date}"] = dict(p=round(float(m.p_play), 3), mu=round(scale * float(m.R.mean()), 2),
                                                    sd=round(scale * float(m.R.std()), 2),
                                                    status=snap.players.get(pid, {}).get("injury_status"),
                                                    proj=((getattr(book, "proj", {}) or {}).get(pid) or {}).get(g.date),
                                                    mine=r == rid, tip=g.tip.isoformat() if g.tip else None)
                except Exception:
                    continue
    name_to_pid = {snap.pname(p): str(p) for p in snap.roster(rid)["players"]}
    lineup = [dict(slot=row.get("slot"), pid=name_to_pid.get(row.get("player")), player=row.get("player"),
                   note=row.get("note", "")) for row in ctx.get("lineup") or []]
    locks = [dict(pid=str(d.pid), x=d.x, choice=d.choice, lockable=d.lockable,
                  threshold=(None if d.threshold is None or (isinstance(d.threshold, float) and math.isnan(d.threshold)) else round(d.threshold, 2)),
                  pw_lock=d.pwin_lock, pw_hold=d.pwin_hold, pw_bench=d.pwin_bench,
                  next_date=getattr(d.next_game, "date", None)) for d in me.decisions]
    return dict(at=snap.now.isoformat(), mode=mode, label=label, week=snap.week,
                lineup_date=ctx.get("lineup_date"), pwin=ctx.get("pwin"),
                my_ev=(ctx.get("snapshot") or {}).get("my_ev"), opp_ev=(ctx.get("snapshot") or {}).get("opp_ev"),
                lineup=lineup, moves=list(ctx.get("moves") or []), locks=locks,
                waivers=[dict(add=w.get("add"), drop=w.get("drop"), dpwin=w.get("dpwin"))
                         for w in (ctx.get("waivers") or []) if w.get("recommend")],
                failures=list(getattr(snap, "failures", []) or []), preds=preds,
                contradictions=list(ctx.get("contradictions") or []), reconciled=list(ctx.get("reconciled") or []),
                score_mismatches=[dict(pid=str(m["pid"]), slot=m.get("slot"), engine=m.get("engine"), sleeper=m.get("sleeper"),
                                       reason=m.get("reason")) for m in ctx.get("score_mismatches") or []])


def record(state, entry):
    j = state.setdefault("journal", [])
    j.append(entry)
    cutoff = (datetime.fromisoformat(entry["at"]) - timedelta(days=KEEP_DAYS)).isoformat()
    state["journal"] = [e for e in j if e["at"] >= cutoff]


# ---------------------------------------------------------------------------------------------- review
def _actual(snap, pid, date):
    """(fp, played) for a final game, or None when the game isn't final / stats not posted."""
    team = snap.players.get(pid, {}).get("team")
    log = next((lg for lg in snap.logs.get(pid, []) if lg.date == date), None)
    if log is not None:
        return float(log.fp), True
    games = [g for g in (snap.week_games(team) if team else []) if g.date == date]
    if games and games[0].final and (team, date) in getattr(snap, "stat_dates", set()):
        return 0.0, False                 # final and posted, no line: DNP
    # older weeks: team_games may not cover it; if the player has logs on later dates, treat as DNP
    if any(lg.date > date for lg in snap.logs.get(pid, [])):
        return 0.0, False
    return None


def review(snap, cfg, state, today=None):
    """Grade every journaled forecast/recommendation whose game is now final. Returns the report dict."""
    today = today or snap.now.date().isoformat()
    j = state.get("journal") or []
    # use the LAST forecast made before each game's tip (what the final email for that game said)
    last = {}
    for e in j:
        for k, p in (e.get("preds") or {}).items():
            pid, date = k.split("|")
            if date >= today:
                continue
            if p.get("tip") and e["at"] > p["tip"]:
                continue
            if k not in last or e["at"] > last[k][0]:
                last[k] = (e["at"], p)
    rows = []
    for k, (at, p) in last.items():
        pid, date = k.split("|")
        a = _actual(snap, pid, date)
        if a is None:
            continue
        fp, played = a
        exp = p["p"] * p["mu"]
        rows.append(dict(pid=pid, name=snap.pname(pid), date=date, mine=p.get("mine"), status=p.get("status"),
                         p_play=p["p"], mu_if_play=p["mu"], sd=p.get("sd"), expected=round(exp, 2),
                         actual=fp, played=played, err=round(fp - exp, 2),
                         z=(round((fp - p["mu"]) / p["sd"], 2) if played and p.get("sd") else None), forecast_at=at,
                         tip=p.get("tip"), proj=p.get("proj")))
    played = [r for r in rows if r["played"]]
    n = len(rows)
    summary = dict(n_forecasts=n, n_played=len(played))
    if n:
        summary["brier_p_play"] = round(sum((r["p_play"] - (1.0 if r["played"] else 0.0)) ** 2 for r in rows) / n, 4)
        summary["dnp_rate_actual"] = round(1 - len(played) / n, 3)
        summary["dnp_rate_pred"] = round(sum(1 - r["p_play"] for r in rows) / n, 3)
    if played:
        summary["bias_if_play"] = round(sum(r["actual"] - r["mu_if_play"] for r in played) / len(played), 2)
        summary["mae_if_play"] = round(sum(abs(r["actual"] - r["mu_if_play"]) for r in played) / len(played), 2)
        zs = [r["z"] for r in played if r["z"] is not None]
        if zs:
            summary["z_mean"] = round(sum(zs) / len(zs), 3)
            summary["z_sd"] = round((sum((z - sum(zs) / len(zs)) ** 2 for z in zs) / max(1, len(zs) - 1)) ** 0.5, 3)
            summary["share_abs_z_gt2"] = round(sum(abs(z) > 2 for z in zs) / len(zs), 3)
    # by status bucket (healthy vs tagged): p_play calibration is where lineup mistakes come from
    buckets = {}
    for r in rows:
        b = (r["status"] or "healthy").lower()
        x = buckets.setdefault(b, dict(n=0, played=0, p_sum=0.0))
        x["n"] += 1
        x["played"] += r["played"]
        x["p_sum"] += r["p_play"]
    summary["by_status"] = {b: dict(n=x["n"], played_rate=round(x["played"] / x["n"], 3), pred_rate=round(x["p_sum"] / x["n"], 3))
                            for b, x in buckets.items()}

    issues = []
    # 0) P(play) calibration drift per injury tag: only once a bucket has enough games to tell from noise
    for b, x in summary["by_status"].items():
        n, pr, ar = x["n"], x["pred_rate"], x["played_rate"]
        se = max(1e-9, (pr * (1 - pr) / n) ** 0.5)
        if n >= 20 and abs(ar - pr) > 0.10 and abs(ar - pr) / se > 2.5:
            issues.append(dict(kind="calibration_drift", status=b, n=n, pred_rate=pr, played_rate=ar,
                               z=round((ar - pr) / se, 2)))
    # 0b) any sent email that contradicted itself (should be zero: the send-time check runs on every email)
    for e in j:
        for c in e.get("contradictions") or []:
            issues.append(dict(kind="contradiction", email_at=e["at"], email_mode=e["mode"], detail=c))
    # 0c) engine's counting score disagreed with Sleeper's credited score (should be zero; Dec 19 2026: None vs 35)
    for e in j:
        for mm in e.get("score_mismatches") or []:
            issues.append(dict(kind="score_mismatch", email_at=e["at"], email_mode=e["mode"], pid=mm.get("pid"),
                               name=snap.pname(mm.get("pid")), slot=mm.get("slot"), engine=mm.get("engine"),
                               sleeper=mm.get("sleeper"), reason=mm.get("reason")))
    # 1) recommended starters (tonight's lineup) who didn't play. Only the LAST email for a lineup date counts:
    # an early-morning email that a later status-change email corrected before tip is not a miss (Dec 17 review).
    last_for_date = {}
    for e in j:
        d = e.get("lineup_date")
        if d and (d not in last_for_date or (e.get("at") or "") >= (last_for_date[d].get("at") or "")):
            last_for_date[d] = e
    for e in j:
        d = e.get("lineup_date")
        if not d or d >= today or last_for_date.get(d) is not e:
            continue
        for row in e.get("lineup") or []:
            pid = row.get("pid")
            if not pid or "LOCK" in (row.get("note") or "") or "keep" in (row.get("note") or ""):
                continue
            a = _actual(snap, pid, d)
            p = (e.get("preds") or {}).get(f"{pid}|{d}")
            if a and not a[1] and p and p["p"] >= 0.5:      # p~0 = engine knew; he was only a placeholder
                issues.append(dict(kind="started_dnp", date=d, pid=pid, name=snap.pname(pid), slot=row.get("slot"),
                                   p_play=p["p"], status=p.get("status"), email_at=e["at"], email_mode=e["mode"]))
    # 2) high-confidence DNPs / misses (any rostered player of mine)
    for r in rows:
        if r["mine"] and not r["played"] and r["p_play"] >= 0.85:
            issues.append(dict(kind="confident_dnp", **{k: r[k] for k in ("date", "pid", "name", "p_play", "status")}))
        if r["mine"] and r["played"] and r["z"] is not None and abs(r["z"]) > 2.5:
            issues.append(dict(kind="big_miss", **{k: r[k] for k in ("date", "pid", "name", "mu_if_play", "actual", "z")}))
    # 2b) forecasts that may have seen the game: same-day forecast with no known tip (can't prove it was pre-tip).
    # (A near-exact-hit rule was tried Dec 10 and dropped: 4/33 hits within 3% on Dec 10 is what chance gives.)
    for r in rows:
        if r["forecast_at"][:10] == r["date"] and r["tip"] is None:
            issues.append(dict(kind="possible_leak", **{k: r[k] for k in ("date", "pid", "name", "mu_if_play", "actual", "tip", "proj", "forecast_at")}))
    # 3) lock calls graded in hindsight (info; decision quality needs the ex-ante sims)
    for e in j:
        for lk in e.get("locks") or []:
            pid, x = lk["pid"], lk.get("x")
            if x is None:
                continue
            team = snap.players.get(pid, {}).get("team")
            later = [g for g in (snap.week_games(team, e["week"]) if team else []) if g.date >= (lk.get("next_date") or "9999")]
            outs = [_actual(snap, pid, g.date) for g in later]
            if not later or any(o is None for o in outs):
                continue
            last_fp = outs[-1][0]
            issues.append(dict(kind="lock_call", date=e["at"][:10], pid=pid, name=snap.pname(pid), choice=lk["choice"],
                               x=x, threshold=lk.get("threshold"), later=[o[0] for o in outs],
                               hindsight_best="lock" if x >= max(o[0] for o in outs) else "ride",
                               # "hold" (keep riding into his next game) is a ride for grading: only lock vs not-lock
                               matched=(lk["choice"] == "lock") == (x >= max(o[0] for o in outs)),
                               pw_lock=lk.get("pw_lock"), pw_hold=lk.get("pw_hold")))
    # dedupe lock calls: keep the last call per (pid, date)
    seen, ded = {}, []
    for it in issues:
        if it["kind"] == "lock_call":
            seen[(it["pid"], it["date"])] = it
        else:
            ded.append(it)
    issues = ded + list(seen.values())
    # 4) delivery: game days in the last 7 with no pregame email
    sent = set(state.get("pregame_sent") or [])
    game_days = sorted({g.date for gs in snap.team_games.values() for g in gs if g.date < today})[-7:]
    missed = [d for d in game_days if d not in sent]
    sends = [dict(at=e["at"], mode=e["mode"], label=e.get("label")) for e in j if e["at"][:10] >= (game_days[0] if game_days else today)]
    win_odds = grade_win_odds(state)
    issues += win_odds.pop("issues")
    return dict(generated=snap.now.isoformat(), week=snap.week, summary=summary, issues=issues, win_odds=win_odds,
                delivery=dict(game_days=game_days, pregame_missed=missed, sends=sends),
                failures=sorted({f for e in j for f in (e.get("failures") or [])}), forecasts=rows)


def grade_win_odds(state, confident=0.8):
    """Grade the weekly P(win) checkpoints (state["calib"], see optimize/calibration.py) against each settled
    matchup: Brier per week and overall, ours vs Sleeper-style, plus a `confident_wrong_week` issue when the
    last checkpoint of the week was >= `confident` on the side that lost. One matchup is one data point: the
    per-week rows show whether a high overall Brier is one bad week or a pattern."""
    from optimize.calibration import scores
    weeks, issues = [], []
    for w, wk in sorted(((state.get("calib") or {}).get("weeks") or {}).items(), key=lambda kv: int(kv[0])):
        y, pts = wk.get("outcome"), wk.get("points") or []
        if y is None or not pts:
            continue
        b = {k: sum((p[k] - y) ** 2 for p in pts) / len(pts) for k in ("ours", "sleeper") if all(k in p for p in pts)}
        last = pts[-1]["ours"]
        weeks.append(dict(week=int(w), outcome=y, n=len(pts), brier_ours=round(b.get("ours", float("nan")), 4),
                          brier_sleeper=round(b["sleeper"], 4) if "sleeper" in b else None,
                          first=pts[0]["ours"], last=last, sum_sq_ours=round(sum((p["ours"] - y) ** 2 for p in pts), 3)))
        if y in (0.0, 1.0) and abs(last - y) >= confident:
            issues.append(dict(kind="confident_wrong_week", week=int(w), last_pwin=last, outcome=y, n=len(pts)))
    overall = scores(state)
    return dict(overall=overall, weeks=weeks, issues=issues)


# ---------------------------------------------------------------------------------------------- crypto
def encrypt_report(report: dict, pubkey_pem: bytes) -> bytes:
    """Hybrid encryption: AES-256-GCM for the data, RSA-OAEP(SHA-256) for the key. Output is JSON bytes."""
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    pub = serialization.load_pem_public_key(pubkey_pem)
    key, nonce = AESGCM.generate_key(256), os.urandom(12)
    ct = AESGCM(key).encrypt(nonce, json.dumps(report, default=str).encode(), None)
    ek = pub.encrypt(key, padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None))
    b = lambda x: base64.b64encode(x).decode()
    return json.dumps(dict(v=1, ek=b(ek), nonce=b(nonce), ct=b(ct))).encode()


def decrypt_report(blob: bytes, privkey_pem: bytes) -> dict:
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    d = json.loads(blob)
    priv = serialization.load_pem_private_key(privkey_pem, password=None)
    key = priv.decrypt(base64.b64decode(d["ek"]), padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None))
    return json.loads(AESGCM(key).decrypt(base64.b64decode(d["nonce"]), base64.b64decode(d["ct"]), None))
