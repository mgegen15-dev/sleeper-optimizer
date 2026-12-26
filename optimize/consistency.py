"""One email, one plan. Tonight's lineup (changes applied) is the single source of truth; every other section
(move cards, player status rows, pull cards) is reconciled to it, then checked for contradictions.

Dec 12 2026: one email moved Pritchard out of PG tonight (lineup) while his status row said RIDE and "keeping
him beats Murray by +4.5pp"; the move cards paired "Move Murray into PG" with "Walter to bench"; and two
"pull X for the same free agent" cards were shown next to a lineup that kept X. Root causes:
  - move cards paired start/bench messages by list order, not by slot;
  - status rows came from the slot states (current Sleeper lineup), not from tonight's lineup;
  - free-agent pull cards were appended independently of the lineup and of each other;
  - why_not_pull compared 'keep' (the plan, which already sat him tonight) with 'pull him for the whole week',
    so it priced his Sunday game, not 'him vs Murray' (fixed in optimize/alternatives.py).
Reviewed by a Fable consult on Dec 12; its findings shaped this version (no lineup edits, one bar, one card).
"""
from __future__ import annotations

import re


def _last(name):
    return (name or "").split()[-1]


def reconcile(ctx, bar_pp=3.0):
    """Mutates ctx so every section agrees with tonight's lineup, which is never edited here (it is the plan the
    sims priced). Returns notes on what changed."""
    notes = []
    lineup = ctx.get("lineup") or []
    in_lineup = {r["player"] for r in lineup}
    displaced = {r["was"]: r for r in lineup if r.get("was") and r["was"] not in in_lineup}

    # 1) pull cards: they were priced against the plan one at a time, with a pickup folded in, so they are not
    #    safe to apply to the lineup. Keep at most ONE, only if it clears the same +bar_pp used for every other
    #    roster move, and present it as an optional alternative to the lineup, never as an order.
    pulls = [c for c in ctx.get("move_cards") or [] if c.get("kind") in ("pull_fa", "pull_bench")]
    rest = [c for c in ctx.get("move_cards") or [] if c.get("kind") not in ("pull_fa", "pull_bench")]
    best = None
    for c in sorted(pulls, key=lambda c: c.get("dpwin") or 0.0, reverse=True):
        if c["out"] in displaced:
            notes.append(f"dropped pull card for {c['out']}: tonight's lineup already replaces him")
        elif c["out"] not in in_lineup:
            notes.append(f"dropped pull card for {c['out']}: not in tonight's lineup")
        elif c["in"] in in_lineup:
            notes.append(f"dropped pull card for {c['out']}: {c['in']} already starts tonight")
        elif (c.get("dpwin") or 0.0) * 100 < bar_pp:
            notes.append(f"dropped pull card for {c['out']}: {(c.get('dpwin') or 0) * 100:+.1f}pp is under the +{bar_pp:.1f}pp bar")
        elif best is None:
            best = c
        else:
            notes.append(f"dropped pull card for {c['out']}: only the best alternative is shown")
    if best:
        slot = next(r["slot"] for r in lineup if r["player"] == best["out"])
        how = (f"pick up {best['in']} ({'drop ' + best['drop'] if best.get('drop') else 'no drop needed'})"
               if best.get("kind") == "pull_fa" else f"use {best['in']} from your bench")
        best = dict(best, kind="optional",
                    text=f"Optional, instead of the lineup above: {how} and start him at {slot} over {best['out']} "
                         f"before his {best.get('tip', '')} tip")
    ctx["move_cards"] = rest + ([best] if best else [])
    optional_out = {best["out"]} if best else set()

    for row in ctx.get("players") or []:
        if row.get("group") != "OPEN":
            continue
        name = row["name"]
        # 2) anyone the lineup takes out tonight says so; no RIDE / "keep him" text for him
        if name in displaced and name not in in_lineup:
            lr = displaced[name]
            pts = row.get("pts")
            # pts is not None, never truthiness: 0.0 is a score Sleeper shows, None is no score at all
            if row.get("live"):
                row["pill"] = "BENCH"
                row["reason"] = (f"Out of {lr['slot']} tonight for {lr['player']}. His game is in progress: benching him "
                                 f"now forfeits it" + (f" ({pts:.1f} so far)." if pts is not None else "."))
            elif pts is not None:
                row["pill"] = "BENCH"
                row["reason"] = f"Out of {lr['slot']} tonight for {lr['player']}. Forfeits his {pts:.1f}."
            else:
                row["pill"] = "SIT TONIGHT"
                as_of = f" as of {ctx['read_at']}" if ctx.get("read_at") else ""
                row["reason"] = (f"Out of {lr['slot']} tonight for {lr['player']}; Sleeper shows no score for him in this "
                                 f"slot{as_of}."
                                 + (f" Back in at {row['back_in']}." if row.get("back_in") else ""))
            row.pop("why_not_pull", None)
            if row.get("proof"):
                row["proof"] = row["proof"].split(" · ")[0]
            continue
        # 3) BENCH call but the lineup keeps him tonight (nobody else can use the slot): say exactly that
        if row.get("pill") == "BENCH" and name in in_lineup:
            row["pill"] = "RIDE"
            lr = next((r for r in lineup if r["player"] == name), {})
            pts = f"his {row['pts']:.1f}" if row.get("pts") else "his current score"
            if lr.get("game"):       # only what the lineup row proves: he plays here tonight, which replaces his score
                row["reason"] = (f"Stays in {lr.get('slot', row.get('slot', ''))} tonight and plays {lr['game']}: that game "
                                 f"replaces {pts}, which isn't worth locking (options priced below).")
            else:
                row["reason"] = (f"Stays in {row.get('slot', '')} tonight as a placeholder (no game tonight); the plan gives "
                                 f"up {pts} later this week (options priced below).")
            notes.append(f"{name}: BENCH call kept as placeholder tonight")
            # "pulling him throws away his X" would contradict "the plan gives up X": the options line covers it
            row.pop("why_not_pull", None)
        # 4) "an alternative is better" text with no card to act on contradicts staying in
        w = row.get("why_not_pull") or ""
        if "is better by" in w and name not in optional_out:
            row["why_not_pull"] = w.rstrip(".") + f", but that's under the +{bar_pp:.1f}pp bar for a roster move, so he stays."
    return notes


def directives(ctx):
    """{player: set of directives} from every section of the email."""
    d = {}
    add = lambda name, what: d.setdefault(name, set()).add(what)
    lineup = ctx.get("lineup") or []
    in_lineup = {r["player"] for r in lineup}
    for r in lineup:
        add(r["player"], "in")
        if r.get("was") and r["was"] not in in_lineup:
            add(r["was"], "out")
    for row in ctx.get("players") or []:
        pill = row.get("pill")
        if pill in ("RIDE", "LOCK NOW", "LOCKED"):
            add(row["name"], "in")
        elif pill in ("BENCH", "SIT TONIGHT") and row.get("group") == "OPEN":
            add(row["name"], "out")
        w = row.get("why_not_pull") or ""
        if "keeping him beats" in w or "so he stays" in w:
            add(row["name"], "in")
        elif "is better by" in w:
            add(row["name"], "out")
    for c in ctx.get("move_cards") or []:
        if c.get("kind") == "optional":
            continue                       # an explicit alternative, not an instruction
        t = c.get("text", "")
        m = re.match(r"Move (.+?) into (\w+), (.+?) to bench", t)
        if m:
            add(m.group(1), "in")
            add(m.group(3), "out")
            continue
        m = re.match(r"Pull (.+?) now", t)
        if m:
            add(m.group(1), "out")
        m = re.match(r"Move (.+?) into (\w+)", t)
        if m:
            add(m.group(1), "in")
    for x in ctx.get("do_now") or []:
        add(x["player"], "in")
    for t in ctx.get("dont") or []:                    # "Swap X in for Y (SLOT): benching Y throws away ..."
        m = re.match(r"Swap (.+?) in for (.+?) \(", t)
        if m:
            add(m.group(2), "in")
    for w in ctx.get("waivers") or []:
        if w.get("recommend") and w.get("drop"):
            add(w["drop"], "drop")
    return d


def contradictions(ctx):
    """Players told both to be in tonight's lineup / ridden and to be benched / pulled. Also move cards whose
    'X to bench' names a player who isn't the one the lineup displaces from that slot."""
    ds_ = directives(ctx)
    out = [f"{p}: told both to stay in and to come out" for p, ds in ds_.items() if {"in", "out"} <= ds]
    out += [f"{p}: starts tonight but a recommended pickup drops him" for p, ds in ds_.items() if {"in", "drop"} <= ds]
    starting = {r["player"] for r in ctx.get("lineup") or []}
    for c in ctx.get("move_cards") or []:     # a card must never order a start the lineup doesn't make
        for m in re.finditer(r"start (.+?) instead", " ".join(str(c.get(k) or "") for k in ("text", "proof", "also_text"))):
            if m.group(1) not in starting:
                out.append(f"a move card says to start {m.group(1)} instead, but tonight's lineup doesn't start him")
    rows = {(r["slot"], r["player"]): r for r in ctx.get("lineup") or []}
    for c in ctx.get("move_cards") or []:
        m = re.match(r"Move (.+?) into (\w+), (.+?) to bench", c.get("text", ""))
        r = rows.get((m.group(2), m.group(1))) if m else None
        if r is not None and r.get("was") not in (None, "", m.group(3)):
            out.append(f"move card pairs {m.group(1)} at {m.group(2)} with {m.group(3)}, but the lineup displaces "
                       f"{r['was']} there")
    return out
