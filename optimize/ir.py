"""IR watch: who is on my IR, whether each is still IR-eligible under the league's reserve_allow_* settings,
and what to do about it. Sleeper blocks adds/drops while an IR player is no longer IR-eligible, and a player
who has returned scores nothing sitting on IR, so both get an action card in every email."""
from __future__ import annotations


UNKNOWN = "unknown"     # Sleeper may or may not let this tag sit on IR


def allowed_statuses(league_settings: dict) -> dict:
    """Which injury tags may sit on IR. Sleeper's help page lists the basketball tags GTD, Day-to-Day, Out and IR,
    and says commissioners can allow Day-to-Day and Out on IR. GTD (and the football tag Questionable) has no
    setting of its own, so even where Day-to-Day is allowed its eligibility is UNKNOWN: never recommend moving
    such a player to IR, and tell Michael to check Sleeper if one is already there."""
    st = league_settings or {}
    dtd = st.get("reserve_allow_dtd")
    return {"Out": st.get("reserve_allow_out"), "Sus": st.get("reserve_allow_sus"), "DTD": dtd,
            "GTD": UNKNOWN if dtd else 0, "Questionable": UNKNOWN if dtd else 0,
            "Doubtful": st.get("reserve_allow_doubtful"), "COV": st.get("reserve_allow_cov"),
            "DNR": st.get("reserve_allow_dnr"), "NA": st.get("reserve_allow_na"), "IR": 1}


def can_move_to_ir(league_settings: dict, status) -> bool:
    """True only when Sleeper's settings clearly allow this tag on IR."""
    a = allowed_statuses(league_settings).get(status or "", 0)
    return bool(a) and a != UNKNOWN


def ir_status(snap, rid) -> list[dict]:
    r = snap.roster(rid)
    allowed = allowed_statuses(snap.league.get("settings", {}) if isinstance(getattr(snap, "league", None), dict) else {})
    out = []
    for pid in map(str, r.get("reserve") or []):
        p = snap.players.get(pid, {})
        status = p.get("injury_status")
        team = p.get("team")
        games = [g for g in (snap.week_games(team) if team else []) if not g.started]
        out.append(dict(pid=pid, name=snap.pname(pid), team=team, status=status or "healthy",
                        eligible=(None if status and allowed.get(status) == UNKNOWN else bool(status and allowed.get(status))), games_left=len(games),
                        next_game=(games[0].date if games else None),
                        body_part=p.get("injury_body_part"), notes=p.get("injury_notes"),
                        injury_start=p.get("injury_start_date"), news_updated=p.get("news_updated")))
    return out


def ir_actions(snap, rid) -> list[dict]:
    """Move cards for the email: activate a returned/ineligible IR player; flag one close to returning."""
    cards = []
    open_slots = int((getattr(snap, "league", {}) or {}).get("settings", {}).get("reserve_slots", 0) or 0) - len(snap.roster(rid).get("reserve") or [])
    for s in ir_status(snap, rid):
        if s["eligible"] is None:
            cards.append(dict(kind="check", text=f"Check {s['name']} (IR) in Sleeper: he's tagged {s['status']}",
                              dpwin=None, also_text="Sleeper's IR settings cover Day-to-Day and Out, not GTD, so he may no "
                              "longer be IR-eligible. If Sleeper blocks your adds or drops, activate him."))
        elif not s["eligible"]:
            when = f" (next game {s['next_game'][5:]})" if s["next_game"] else ""
            cards.append(dict(kind="activate", text=f"Activate {s['name']} from IR: he's {s['status']}, no longer IR-eligible{when}",
                              dpwin=None, also_text="Sleeper blocks adds/drops until he's off IR, and he scores nothing there. "
                              "Activating needs an open bench spot: drop or IR your lowest-value player (see add/drop ideas)."))
        elif s["status"] in ("GTD", "DTD", "Questionable", "Doubtful"):
            cards.append(dict(kind="watch", text=f"{s['name']} (IR) is {s['status']}: close to returning",
                              dpwin=None, also_text="Leave him on IR while it's allowed; activate as soon as he's cleared to play."))
    if open_slots > 0:
        cards.append(dict(kind="open_slot", text=f"{open_slots} IR slot{'s' if open_slots > 1 else ''} open",
                          dpwin=None, also_text="Any Out/IR-eligible player on your active roster can go there to free a roster spot."))
    return cards
