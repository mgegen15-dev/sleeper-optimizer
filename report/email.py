"""Alert email: email-safe HTML (tables + inline CSS, 560px, dark-mode block) and a plain-text mirror.
Data-driven: every section is skipped when it has nothing to show."""
from __future__ import annotations

from html import escape

FOOTER = "Reply 'locked name, name' to record locks."

PILL = {  # tag -> (background, text colour, label prefix)
    "LOCKED": ("#dcfce7", "#166534", "\U0001F512 "),
    "LOCK NOW": ("#16a34a", "#ffffff", ""),
    "RIDE": ("#f59e0b", "#ffffff", ""),
    "CAN'T LOCK": ("#e5e7eb", "#374151", ""),
    "BENCH": ("#f3f4f6", "#4b5563", ""),
    "HELD": ("#dc2626", "#ffffff", ""),
}
GROUPS = [("LOCKED", "Locked"), ("OPEN", "Still open"), ("BENCH", "Bench"), ("IR", "IR")]


def _pp(x):
    return "—" if x is None else f"{x * 100:+.1f}pp"


def _pts(x):
    return "—" if x is None else f"{x:.1f}"


def split_waivers(ws):
    """Only moves that clear the configured thresholds are actions; at most 2 others as a watchlist."""
    ws = ws or []
    rec = [w for w in ws if w["recommend"]]
    score = lambda w: w["dplayoff"] * 100 + 0.5 * w["dpwin"] * 100      # playoff pp + half a this-week pp
    watch, seen = [], set()
    for w in sorted((w for w in ws if not w["recommend"] and not w.get("combo") and score(w) > 0), key=lambda w: -score(w)):
        if w["add"] in seen:                 # same player with another drop: one Watch line per player
            continue
        seen.add(w["add"])
        watch.append(w)
    return rec, watch[:2]


def combos(ws, recommended):
    """Combo lines to print: recommended ones as moves, the rest only as a watch item when they are worth anything.
    (Dec 16: an unrecommended Combo line printed above 'No moves' read like an instruction.)"""
    score = lambda w: w["dplayoff"] * 100 + 0.5 * w["dpwin"] * 100
    return [w for w in (ws or []) if w.get("combo") and bool(w.get("recommend")) == recommended
            and (recommended or score(w) > 0)]


def watch_line(w):
    if w.get("spots_full"):
        n = w["spots_full"]
        return (f"{w['add']} ({w['dpwin'] * 100:+.1f}pp win, {w['dplayoff'] * 100:+.1f}pp playoffs on his own; your "
                f"{'only open spot goes' if n == 1 else f'{n} open spots go'} to the pick above, so he'd need a drop)")
    top = (" on top of " + " + ".join(w["on_top_of"])) if w.get("on_top_of") else ""
    return (f"{w['add']} ({w['dpwin'] * 100:+.1f}pp win, {w['dplayoff'] * 100:+.1f}pp playoffs{top}; "
            f"not worth {'a roster spot' if w.get('drop') or w.get('ir_stash_name') else 'it'} yet)")


def waiver_avail(w):
    """How/when the add can be made - identical in plain text and HTML."""
    if w.get("waivers") and w.get("claim_deadline"):
        return f" (waiver claim: submit by {w['claim_deadline']}, ~{w.get('p_claim', 1) * 100:.0f}% to win it at this bid)"
    if w["waivers"]:
        return " (waivers)"
    return f" (instant FA until his {w['until']} tip)" if w.get("until") else " (instant FA)"


def waiver_risk(w):
    return (f"  -> expected after claim risk {_pp(w['exp_dplayoff'])}, FAAB left ${w['budget_left']}"
            if w.get("waivers") and "exp_dplayoff" in w else "")


def _drop(name):
    return f"drop {name}" if name else "no drop, open roster spot"


def combo_line(w):
    return (f"Combo: claim {w['claim']} ({_drop(w['drop'])}, bid ${w['bid']}, ~{w['p_claim'] * 100:.0f}% to win it) + add {w['instant']} now ({_drop(w['drop2'])}): "
            f"expected P(win) {_pp(w['exp_dpwin'])}, playoffs {_pp(w['exp_dplayoff'])}")


def no_waiver_line(ctx):
    if any(m.get("pickup") for m in ctx.get("move_cards") or []):
        return "No waiver claims. The free-agent pickup under LINEUP MOVES is the only add (priced on this week's P(win))."
    return "No moves. Best available adds are below the bar."


def pill_tag(row):
    """Plain-text tag for a player row."""
    if row["pill"] == "LOCKED":
        return f"[LOCKED {_pts(row['pts'])}]"
    return f"[{row['pill']}]"


def top_action(ctx):
    for d in ctx.get("do_now") or []:
        last = d["player"].split()[-1]
        return f"Lock {last} by {d['before'].replace(' PM', '').replace(' AM', '')}"
    for m in ctx.get("move_cards") or []:
        return m["text"].split(":")[0].split(" (")[0].split(";")[0][:40]
    rec, _ = split_waivers(ctx.get("waivers"))
    if rec:
        return f"Add {rec[0]['add']}"
    return "no action"


def subject(ctx) -> str:
    return f"Sleeper | {ctx['date']} | {ctx['pwin'] * 100:.0f}% to win | {top_action(ctx)}"


def lineup_rows(ctx):
    """Tonight's lineup top-down, with the recommended changes already applied."""
    out = []
    for r in ctx.get("lineup") or []:
        if r.get("note", "").startswith("LOCKED"):
            status = r["note"].split(" (")[0].replace("LOCKED", "locked")
        elif r.get("game"):
            status = f"{r['tip'].split()[-1] if r.get('tip') else ''} {r['game']}".strip() + (f" · lock if >= {r['lock']}" if r.get("lock") not in ("", "—", None) else "")
        else:
            status = r.get("note") or ""
        if r.get("then"):
            status += f" · then {r['then']}"
        if r.get("held"):
            status += f" · {r['held']}"
        out.append(dict(slot=r["slot"], name=r["player"], status=status, was=r.get("was") or ""))
    return out


def _mode_label(ctx):
    return {"pregame": "Pregame", "postgame": "Post-game"}.get(ctx.get("mode"), "Update")


def lineup_title_note(ctx) -> str:
    """'changes applied' only when there are changes; otherwise say the lineup stays as it is."""
    return "changes applied" if any(r["was"] for r in lineup_rows(ctx)) else "no changes, leave it as is"


# ------------------------------------------------------------------------------------------- text
def text(ctx) -> str:
    s = ctx["snapshot"]
    L = [w for w in ctx.get("score_check") or []]      # engine vs Sleeper score disagreement: always first
    L += [w for w in ctx.get("status_change") or []]   # who changed, on a status-change email
    if L:
        L.append("")
    L += [f"WEEK {s['week']} · {ctx['date']} · {_mode_label(ctx).upper()}   vs {s['opp']}",
         f"{ctx['pwin'] * 100:.0f}% chance you win this week",
         f"Live {s['my_score']:.1f} - {s['opp_score']:.1f}   Projected final {s['my_ev']:.1f} – {s['opp_ev']:.1f} ({s['margin']:+.1f})", ""]
    if ctx.get("lineup"):
        L += [f"TONIGHT'S LINEUP ({lineup_title_note(ctx)})"]
        for r in lineup_rows(ctx):
            mark = "NEW " if r["was"] else "    "
            L.append(f"  {mark}{r['slot']:<5} {r['name']:<24} {r['status']}" + (f"  (replaces {r['was']})" if r["was"] else ""))
        if ctx.get("bench_tonight"):
            L.append(f"       Bench: {', '.join(ctx['bench_tonight'])}")
        L.append("")
    L += ["DO THIS NOW"]
    if ctx.get("do_now"):
        for d in ctx["do_now"]:
            L.append(f"  [LOCK NOW] {d['player']} at {d['x']:.1f}  before {d['before']} tip  (riding {d.get('ride_games', 'his remaining games')} is worth ~{d['next_value']:.1f}, {_pp(d['dpwin'])})")
            if d.get("proof"):
                L.append(f"        {d['proof']}")
    else:
        L.append("  Nothing to tap right now.")
    L += ["", "LINEUP MOVES"]
    if ctx.get("move_cards"):
        for m in ctx["move_cards"]:
            L.append(f"  MOVE: {m['text']}" + (f"  ({_pp(m['dpwin'])})" if m.get("dpwin") is not None else ""))
            if m.get("proof"):
                L.append(f"        {m['proof']}")
            if m.get("also_text"):
                L.append(f"        {m['also_text']}")
    else:
        L.append("  KEEP: No swaps today. Leave the lineup as it is.")
        if ctx.get("best_alternative"):
            L.append(f"        {ctx['best_alternative']['text']}")
    for d in ctx.get("dont") or []:
        L.append(f"  DON'T: {d}")
    for c in ctx.get("conditional") or []:
        L.append(f"  IF: {c['player']} is confirmed active before {c['before'] or 'tip'}, swap him in for {c['replaces']} ({c['slot']}) "
                 f"({c['gain'] * 100:+.1f} ± {c['se'] * 100:.1f}pp)")
    for c in ctx.get("streams") or []:
        if not c["applied"]:
            L.append(f"  {c['text']}")
    rows = ctx.get("players") or []
    if rows:
        L += ["", "WHERE EVERY PLAYER STANDS"]
        for g, title in GROUPS:
            grp = [r for r in rows if r["group"] == g]
            if not grp:
                continue
            head = title.upper()
            if g == "LOCKED":
                head += f" ({len(grp)} players · {sum(r['pts'] or 0 for r in grp):.1f} banked)"
            L.append(f"  {head}")
            for r in grp:
                L.append(f"    {r['slot']:<5} {r['name']:<24} {pill_tag(r):<14} {r['reason']}")
                if r.get("proof"):
                    L.append(f"          {r['proof']}")
                if r.get("why_not_pull"):
                    L.append(f"          {r['why_not_pull']}")
    if ctx.get("news"):
        L += ["", "NEWS THAT MOVED THE ODDS"] + [f"  - {n}" for n in ctx["news"]]
    if ctx.get("waivers") is not None or ctx.get("trades") is not None or ctx.get("playoff") is not None:
        L += ["", "WAIVERS & TRADES"]
        rec, watch = split_waivers(ctx.get("waivers"))
        for w in combos(ctx.get("waivers"), True):
            L.append(f"  {combo_line(w)}")
        for w in rec:
            if w.get("combo"):
                continue
            avail = waiver_avail(w)
            who = f"move {w['ir_stash_name']} to IR" if w.get("ir_stash_name") else (f"-{w['drop']}" if w["drop"] else "no drop (open roster spot)")
            L.append(f"  +{w['add']} / {who}  bid ${w['bid']}{avail}  "
                     f"P(win) {_pp(w['dpwin'])}  playoffs {_pp(w['dplayoff'])}"
                     + waiver_risk(w))
            if w.get("plan"):
                L.append(f"        then start him: {w['plan']}")
        if ctx.get("waivers") is not None and not rec:
            L.append(f"  {no_waiver_line(ctx)}")
        for w in watch:
            L.append(f"  Watch: {watch_line(w)}")
        for w in combos(ctx.get("waivers"), False):
            L.append(f"  Watch: {combo_line(w)}; not worth it yet")
        for t in ctx.get("trades") or []:
            L.append(f"  Trade{' *' if t['flag'] else ''} with {t['team']}: give {t['give']} | get {t['get']}  "
                     f"my playoffs {_pp(t['dme'])}, theirs {_pp(t['dthem'])}")
        if ctx.get("playoff") is not None:
            L.append(f"  Playoff odds: {ctx['playoff'] * 100:.1f}%")
    if ctx.get("assumptions"):
        L += ["", "ASSUMPTIONS & DATA"] + [f"  - {a}" for a in ctx["assumptions"]]
    if ctx.get("calibration"):
        L += ["", ctx["calibration"]]
    L += ["", f"{FOOTER}  Locks read from {ctx.get('lock_source', 'inferred')} at {ctx.get('read_at', '?')} · {ctx.get('n_sims', 0):,} sims."]
    return "\n".join(L)


# ------------------------------------------------------------------------------------------- html
CARD = 'style="background:#ffffff;border:1px solid #e3e6ec;border-radius:12px;padding:14px 16px"'
H2 = 'style="font-size:13px;letter-spacing:.06em;text-transform:uppercase;color:#6b7280;margin:0 0 8px;font-weight:700"'


def _pill_html(row):
    bg, fg, pre = PILL.get(row["pill"], PILL["BENCH"])
    label = f"{pre}{_pts(row['pts'])}" if row["pill"] == "LOCKED" else (
        f"{row['pill']} {_pts(row['pts'])}" if row["pts"] is not None else row["pill"])
    return (f'<span style="display:inline-block;background:{bg};color:{fg};border-radius:999px;padding:3px 9px;'
            f'font-size:12px;font-weight:700;white-space:nowrap">{escape(label)}</span>')


def _action_card(kind, title, sub, pp=None):
    colours = {"LOCK": ("#f0fdf4", "#16a34a"), "MOVE": ("#eff6ff", "#2563eb"), "KEEP": ("#f9fafb", "#6b7280"),
               "DON'T": ("#fef2f2", "#dc2626")}
    bg, bd = colours[kind]
    right = f'<td align="right" style="font-weight:700;color:{bd};font-size:14px;white-space:nowrap;padding-right:12px">{escape(_pp(pp))}</td>' if pp is not None else ""
    return (f'<table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="background:{bg};border-left:4px solid {bd};'
            f'border-radius:8px;margin:0 0 8px"><tr><td style="padding:10px 12px">'
            f'<div style="font-size:11px;font-weight:800;color:{bd};letter-spacing:.06em">{escape(kind)}</div>'
            f'<div style="font-size:15px;font-weight:600;color:#111827;margin-top:2px">{escape(title)}</div>'
            + (f'<div style="font-size:13px;color:#4b5563;margin-top:2px">{escape(sub)}</div>' if sub else "") +
            f'</td>{right}</tr></table>')


def html(ctx) -> str:
    s = ctx["snapshot"]
    pw = max(0.0, min(1.0, ctx["pwin"]))
    out = ['<!doctype html><html><head><meta name="viewport" content="width=device-width,initial-scale=1">'
           '<meta name="color-scheme" content="light dark"><style>'
           '@media (max-width:480px){.wrap{padding:8px!important}.card{padding:12px!important}.big{font-size:40px!important}}'
           '@media (prefers-color-scheme:dark){body,.bg{background:#0f1115!important}.card{background:#171a21!important;border-color:#2a2f3a!important}'
           '.t{color:#e5e7eb!important}.m{color:#9ca3af!important}}'
           '</style></head><body style="margin:0;background:#f2f3f6" class="bg">'
           '<table role="presentation" width="100%" cellspacing="0" cellpadding="0" class="bg" style="background:#f2f3f6"><tr><td align="center" class="wrap" style="padding:16px">'
           '<table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="max-width:560px;font-family:-apple-system,Segoe UI,Roboto,Arial,sans-serif">']
    # 0) engine vs Sleeper score disagreement: always first, above everything else
    if ctx.get("score_check"):
        out.append('<tr><td style="background:#dc2626;border-radius:12px;padding:12px 16px;color:#ffffff;font-size:14px;font-weight:700">'
                   + "".join(f'<div style="margin:2px 0">{escape(w)}</div>' for w in ctx["score_check"])
                   + '</td></tr><tr><td style="height:12px"></td></tr>')
    if ctx.get("status_change"):
        out.append('<tr><td style="background:#b45309;border-radius:12px;padding:12px 16px;color:#ffffff;font-size:14px;font-weight:700">'
                   + "".join(f'<div style="margin:2px 0">{escape(w)}</div>' for w in ctx["status_change"])
                   + '</td></tr><tr><td style="height:12px"></td></tr>')
    # 1) header
    out.append(
        '<tr><td style="background:#166534;background-image:linear-gradient(135deg,#166534,#0f3d24);border-radius:14px;padding:18px 18px 16px;color:#ffffff">'
        '<table role="presentation" width="100%"><tr>'
        f'<td style="font-size:12px;opacity:.85;color:#ffffff">Week {s["week"]} · {escape(ctx["date"])} · {_mode_label(ctx)}</td>'
        f'<td align="right" style="font-size:12px;opacity:.85;color:#ffffff">vs {escape(s["opp"])}</td></tr></table>'
        f'<div class="big" style="font-size:48px;font-weight:800;line-height:1.05;margin-top:8px">{pw * 100:.0f}%</div>'
        '<div style="font-size:13px;opacity:.9">chance you win this week</div>'
        f'<div style="font-size:14px;margin-top:10px">Live {s["my_score"]:.1f} – {s["opp_score"]:.1f} · Projected final {s["my_ev"]:.1f} – {s["opp_ev"]:.1f} ({s["margin"]:+.1f})</div>'
        '<table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="margin-top:10px;border-radius:6px;overflow:hidden"><tr>'
        f'<td width="{max(1, round(pw * 100))}%" style="background:#4ade80;height:8px;font-size:0;line-height:0">&nbsp;</td>'
        f'<td style="background:#14532d;height:8px;font-size:0;line-height:0">&nbsp;</td></tr></table>'
        '</td></tr>')

    def card(title, inner):
        out.append(f'<tr><td style="height:12px"></td></tr><tr><td class="card" {CARD}><div {H2} class="m">{escape(title)}</div>{inner}</td></tr>')

    # 1b) tonight's lineup, top-down, changes applied
    if ctx.get("lineup"):
        inner = '<table role="presentation" width="100%" cellspacing="0" cellpadding="0">'
        for r in lineup_rows(ctx):
            bg = "background:#eff6ff;" if r["was"] else ""
            inner += (f'<tr style="{bg}"><td class="m" style="width:44px;font-size:12px;color:#6b7280;padding:6px 4px;border-top:1px solid #eef0f3">{escape(r["slot"])}</td>'
                      f'<td style="padding:6px 4px;border-top:1px solid #eef0f3"><div class="t" style="font-size:14px;font-weight:600;color:#111827">'
                      + ('<span style="color:#2563eb;font-size:11px;font-weight:800">NEW </span>' if r["was"] else "")
                      + f'{escape(r["name"])}</div><div class="m" style="font-size:12px;color:#6b7280">{escape(r["status"])}'
                      + (f' · replaces {escape(r["was"])}' if r["was"] else "") + '</div></td></tr>')
        inner += "</table>"
        if ctx.get("bench_tonight"):
            inner += f'<div class="m" style="font-size:12px;color:#6b7280;margin-top:8px">Bench: {escape(", ".join(ctx["bench_tonight"]))}</div>'
        card(f"Tonight's lineup ({lineup_title_note(ctx)})", inner)
    # 2) do this now
    if ctx.get("do_now"):
        inner = "".join(_action_card("LOCK", f"{d['player']} at {d['x']:.1f}",
                                     f"Before {d['before']} tip · riding {d.get('ride_games', 'his remaining games')} is worth ~{d['next_value']:.1f}"
                                     + (f" — {d['proof']}" if d.get("proof") else ""), d["dpwin"])
                        for d in ctx["do_now"])
    else:
        inner = '<div class="t" style="font-size:14px;color:#374151">Nothing to tap right now.</div>'
    card("Do this now", inner)
    # 3) lineup moves
    if ctx.get("move_cards"):
        inner = "".join(_action_card("MOVE", m["text"], " — ".join(x for x in (m.get("proof"), m.get("also_text")) if x), m.get("dpwin"))
                        for m in ctx["move_cards"])
    else:
        inner = _action_card("KEEP", "No swaps today. Leave the lineup as it is.",
                             (ctx.get("best_alternative") or {}).get("text", ""))
    inner += "".join(_action_card("DON'T", d, "") for d in ctx.get("dont") or [])
    inner += "".join(_action_card("MOVE", f"IF {c['player']} is confirmed active before {c['before'] or 'tip'}: swap him in for {c['replaces']} ({c['slot']})",
                                  f"Only once his status is announced ({c['gain'] * 100:+.1f} ± {c['se'] * 100:.1f}pp)", c["gain"]) for c in ctx.get("conditional") or [])
    inner += "".join(_action_card("KEEP", c["text"], "Same-night stream, priced on the same paths", None)
                     for c in ctx.get("streams") or [] if not c["applied"])
    card("Lineup moves", inner)
    # 4) where every player stands
    rows = ctx.get("players") or []
    if rows:
        legend = " ".join(_pill_html(dict(pill=k, pts=(43.0 if k == "LOCKED" else None))) for k in PILL
                          if k != "HELD" or any(r["pill"] == "HELD" for r in rows))
        inner = f'<div style="margin:0 0 10px;line-height:2">{legend}</div>'
        for g, title in GROUPS:
            grp = [r for r in rows if r["group"] == g]
            if not grp:
                continue
            head = escape(title)
            if g == "LOCKED":
                head += f' <span style="font-weight:400;color:#6b7280">({len(grp)} players · {sum(r["pts"] or 0 for r in grp):.1f} banked)</span>'
            inner += f'<div class="t" style="font-size:13px;font-weight:700;color:#111827;margin:10px 0 4px">{head}</div>'
            inner += '<table role="presentation" width="100%" cellspacing="0" cellpadding="0">'
            for r in grp:
                inner += ('<tr>'
                          f'<td class="m" style="width:44px;font-size:12px;color:#6b7280;padding:7px 0;border-top:1px solid #eef0f3;vertical-align:top">{escape(r["slot"])}</td>'
                          f'<td style="padding:7px 6px;border-top:1px solid #eef0f3"><div class="t" style="font-size:14px;font-weight:600;color:#111827">{escape(r["name"])}</div>'
                          f'<div class="m" style="font-size:12px;color:#6b7280">{escape(r["reason"])}</div>'
                          + (f'<div class="m" style="font-size:11px;color:#9ca3af">{escape(r["proof"])}</div>' if r.get("proof") else "")
                          + (f'<div class="m" style="font-size:11px;color:#9ca3af">{escape(r["why_not_pull"])}</div>' if r.get("why_not_pull") else "") + '</td>'
                          f'<td align="right" style="padding:7px 0;border-top:1px solid #eef0f3;vertical-align:top">{_pill_html(r)}</td></tr>')
            inner += "</table>"
        card("Where every player stands", inner)
    # 5) news, waivers & trades
    if ctx.get("news"):
        card("News that moved the odds", "".join(f'<div class="t" style="font-size:13px;color:#374151;margin:0 0 6px">{escape(n)}</div>' for n in ctx["news"]))
    if ctx.get("waivers") is not None or ctx.get("trades") is not None or ctx.get("playoff") is not None:
        rec, watch = split_waivers(ctx.get("waivers"))
        inner = "".join(_action_card("MOVE", f"Add {w['add']}, " + (f"move {w['ir_stash_name']} to IR" if w.get("ir_stash_name") else _drop(w["drop"])),
                                     f"Bid ${w['bid']}{waiver_avail(w)} · playoffs {_pp(w['dplayoff'])}{waiver_risk(w)}"
                                     + (f" · then start him: {w['plan']}" if w.get("plan") else ""), w["dpwin"])
                        for w in rec if not w.get("combo"))
        inner = "".join(f'<div class="t" style="font-size:13px;color:#374151;margin:0 0 6px">{escape(combo_line(w))}</div>'
                        for w in combos(ctx.get("waivers"), True)) + inner
        if ctx.get("waivers") is not None and not rec:
            inner += f'<div class="t" style="font-size:14px;color:#374151">{escape(no_waiver_line(ctx))}</div>'
        inner += "".join(f'<div class="m" style="font-size:12px;color:#9ca3af;margin-top:4px">Watch: {escape(watch_line(w))}</div>' for w in watch)
        inner += "".join(f'<div class="m" style="font-size:12px;color:#9ca3af;margin-top:4px">Watch: {escape(combo_line(w))}; not worth it yet</div>'
                         for w in combos(ctx.get("waivers"), False))
        for t in ctx.get("trades") or []:
            inner += (f'<div class="t" style="font-size:13px;color:#374151;margin-top:8px">{"★ " if t["flag"] else ""}Trade with {escape(t["team"])}: '
                      f'give {escape(t["give"])}, get {escape(t["get"])} · mine {_pp(t["dme"])}, theirs {_pp(t["dthem"])}</div>')
        if ctx.get("playoff") is not None:
            inner += f'<div class="m" style="font-size:12px;color:#6b7280;margin-top:8px">Playoff odds: {ctx["playoff"] * 100:.1f}%</div>'
        card("Waivers & trades", inner)
    if ctx.get("assumptions"):
        card("Assumptions & data", '<ul style="margin:0;padding-left:18px">' + "".join(
            f'<li class="m" style="font-size:11px;color:#6b7280;margin:0 0 3px">{escape(a)}</li>' for a in ctx["assumptions"]) + "</ul>")
    # 6) footer
    out.append(f'<tr><td class="m" style="font-size:12px;color:#6b7280;text-align:center;padding:14px 8px 18px">{escape(FOOTER)}<br>'
               f'Locks read from {escape(ctx.get("lock_source", "inferred"))} at {escape(ctx.get("read_at", "?"))} · {ctx.get("n_sims", 0):,} sims'
               + (f'<br>{escape(ctx["calibration"])}' if ctx.get("calibration") else "") + '</td></tr>')
    out.append("</table></td></tr></table></body></html>")
    return "".join(out)
