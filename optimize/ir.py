"""IR watch: who is on my IR, whether each is still IR-eligible under the league's reserve_allow_* settings,
and what to do about it. Sleeper blocks adds/drops while an IR player is no longer IR-eligible, and a player
who has returned scores nothing sitting on IR, so both get an action card in every email."""
from __future__ import annotations


def allowed_statuses(league_settings: dict) -> dict:
    st = league_settings or {}
    return {"Out": st.get("reserve_allow_out"), "Sus": st.get("reserve_allow_sus"), "DTD": st.get("reserve_allow_dtd"),
            "GTD": st.get("reserve_allow_dtd"), "Questionable": st.get("reserve_allow_dtd"),
            "Doubtful": st.get("reserve_allow_doubtful"), "COV": st.get("reserve_allow_cov"),
            "DNR": st.get("reserve_allow_dnr"), "NA": st.get("reserve_allow_na"), "IR": 1}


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
                        eligible=bool(status and allowed.get(status)), games_left=len(games),
                        next_game=(games[0].date if games else None),
                        body_part=p.get("injury_body_part"), notes=p.get("injury_notes"),
                        injury_start=p.get("injury_start_date"), news_updated=p.get("news_updated")))
    return out


def ir_actions(snap, rid) -> list[dict]:
    """Move cards for the email: activate a returned/ineligible IR player; flag one close to returning."""
    cards = []
    open_slots = int((getattr(snap, "league", {}) or {}).get("settings", {}).get("reserve_slots", 0) or 0) - len(snap.roster(rid).get("reserve") or [])
    for s in ir_status(snap, rid):
        if not s["eligible"]:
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
