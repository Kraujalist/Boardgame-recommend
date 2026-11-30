#!/usr/bin/env python3
"""
Board game recommender, based on your own BGG ratings.

How it works (plain statistics, no machine-learning model is trained):
  1. Read your rated games from BGG. The ones you rated 8+ are your favourites.
  2. Find BGG users who also rated your favourites 8+ ("people with your taste").
  3. Read their rated collections and measure how closely their ratings match yours
     on the games you both rated.
  4. For every game you haven't got (owned, rated, wishlist, swiped, ...), predict your rating
     from how much the most similar users liked it compared with their own average.
     Your Table or Throw swipes count as extra ratings when matching users, and a second
     signal ("fans of your favourites also loved X") nudges the ranking.
  5. Add game details (weight, playtime, BGG rank, mechanics) and a reason
     ("fans of Inis and Kemet loved this").

Writes recommendations.md/.csv (top 40) and pool.json (top 250 with box art) for the
smash-or-pass page.

Environment variables:
    BGG_USERNAME, BGG_TOKEN   required
    FORCE=1                   run even if the last run was less than RUN_EVERY_DAYS ago
    DRY_RUN=1                 don't save state
"""

from __future__ import annotations

import base64
import html
import csv
import json
import re
import math
import os
import sys
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import date
from pathlib import Path

import unicodedata

import requests

USER_AGENT = "boardgame-recommend/1.0 (personal use; github.com/Kraujalist/Boardgame-recommend)"


def normalize(text: str) -> str:
    text = re.sub(r"['\u2019`]", "", text)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9 ]+", " ", text.lower()).strip()

HERE = Path(__file__).parent
STATE_FILE = HERE / "recommend_state.json"
CSV_FILE = HERE / "recommendations.csv"
MD_FILE = HERE / "recommendations.md"
POOL_FILE = HERE / "pool.json"
SWIPES_FILE = HERE / "swipes.json"  # Table or Throw choices, synced from the page
MY_GAMES_FILE = HERE / "my_games.json"  # your rated games, for "plays most like ..." on the page
API = "https://boardgamegeek.com/xmlapi2"

# ------------------------------------------------------------------ settings
RUN_EVERY_DAYS = 30        # skip if refreshed less than this many days ago (unless FORCE=1)
LIKED_MIN = 8.0            # your ratings at or above this are "favourites"
MAX_SEEDS = 15             # favourites used to find similar users
COMMENT_PAGES = 3          # pages of 100 ratings read per favourite
MAX_NEIGHBOURS = 250       # users whose collections are read
MIN_COMMON = 4             # games a user must have rated in common with you
MIN_FANS = 8               # similar users who must have rated a game for it to count
SHRINK = 5                 # pulls predictions with few ratings towards your average
TOP_N = 40                 # games written to the output files
POOL_N = 250               # games exported (with box art) for the smash-or-pass page
REQUEST_GAP = 5.0          # seconds between BGG requests (BGG's guidance)
TABLE_RATING = 8.5         # a "Table it" swipe counts as this rating when matching users
THROW_RATING = 4.5         # a "Throw it" swipe counts as this
ITEM_WEIGHT = 0.4          # how much the game-to-game signal moves the ranking


# ------------------------------------------------------------------ BGG access

_session = requests.Session()
_last_request = [0.0]


def bgg_get(path: str, params: dict) -> ET.Element:
    """GET an XML API2 endpoint with polite spacing, retrying 202 (queued) and rate limits."""
    token = os.environ["BGG_TOKEN"]
    headers = {"Authorization": f"Bearer {token}", "User-Agent": USER_AGENT}
    for attempt in range(10):
        wait = REQUEST_GAP - (time.time() - _last_request[0])
        if wait > 0:
            time.sleep(wait)
        _last_request[0] = time.time()
        try:
            r = _session.get(f"{API}/{path}", params=params, headers=headers, timeout=60)
        except requests.RequestException:
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code == 200:
            root = ET.fromstring(r.content)
            if root.tag == "errors" or root.find("error") is not None:
                msg = root.findtext(".//message") or "unknown error"
                raise RuntimeError(f"BGG error for {path} {params}: {msg}")
            return root
        if r.status_code in (202, 429, 500, 502, 503, 504):
            time.sleep(min(60, 4 * (attempt + 1)))
            continue
        r.raise_for_status()
    raise RuntimeError(f"BGG kept refusing {path} {params}")


def bgg_try(path: str, params: dict) -> ET.Element | None:
    """One polite request: the XML if ready, None if BGG answers 'queued' (202) or is busy."""
    token = os.environ["BGG_TOKEN"]
    headers = {"Authorization": f"Bearer {token}", "User-Agent": USER_AGENT}
    wait = REQUEST_GAP - (time.time() - _last_request[0])
    if wait > 0:
        time.sleep(wait)
    _last_request[0] = time.time()
    try:
        r = _session.get(f"{API}/{path}", params=params, headers=headers, timeout=60)
    except requests.RequestException:
        return None
    if r.status_code != 200:
        if r.status_code == 429:
            time.sleep(15)
        return None
    try:
        root = ET.fromstring(r.content)
    except ET.ParseError:
        return None
    if root.tag == "errors" or root.find("error") is not None:
        raise RuntimeError(root.findtext(".//message") or "BGG error")
    return root


def parse_collection(root: ET.Element) -> dict[str, dict]:
    games = {}
    for item in root.findall("item"):
        rating_el = item.find("stats/rating")
        raw = rating_el.get("value") if rating_el is not None else "N/A"
        try:
            rating = float(raw)
        except (TypeError, ValueError):
            rating = None
        status = item.find("status")
        games[item.get("objectid")] = {
            "name": item.findtext("name") or "",
            "rating": rating,
            "status": dict(status.attrib) if status is not None else {},
        }
    return games


def fetch_collections_bulk(usernames: list[str], max_rounds: int = 6) -> dict[str, dict]:
    """Ask for every collection first (BGG queues them all at once), then collect the answers.
    Much faster than waiting for each queued collection one by one."""
    params = lambda u: {"username": u, "stats": 1, "rated": 1, "excludesubtype": "boardgameexpansion"}
    done, pending = {}, list(usernames)
    for rnd in range(1, max_rounds + 1):
        still = []
        for u in pending:
            try:
                root = bgg_try("collection", params(u))
            except RuntimeError as e:  # e.g. user no longer exists
                print(f"  ! {u}: {e}")
                continue
            if root is None:
                still.append(u)
            else:
                done[u] = parse_collection(root)
        print(f"  round {rnd}: {len(done)} collections ready, {len(still)} still queued at BGG")
        pending = still
        if not pending:
            break
        time.sleep(20)  # give BGG time to prepare the queued ones
    return done


def fetch_collection(username: str, rated_only: bool) -> dict[str, dict]:
    """objectid -> {name, rating, status flags} (board games only, no expansions)."""
    params = {"username": username, "stats": 1, "excludesubtype": "boardgameexpansion"}
    if rated_only:
        params["rated"] = 1
    return parse_collection(bgg_get("collection", params))


def fetch_fans(game_id: str, pages: int) -> dict[str, float]:
    """username -> rating for the highest ratings of a game.
    BGG lists ratings lowest first, so read the last `pages` pages."""
    def read(page):
        root = bgg_get("thing", {"id": game_id, "ratingcomments": 1, "page": page, "pagesize": 100})
        box = root.find(".//comments")
        total = int(box.get("totalitems", 0)) if box is not None else 0
        out = {}
        for c in root.findall(".//comments/comment"):
            try:
                out[c.get("username")] = float(c.get("rating"))
            except (TypeError, ValueError):
                pass
        return out, total

    first, total = read(1)
    last = max(1, math.ceil(total / 100))
    fans = dict(first) if last <= pages else {}
    for page in range(last, max(1, last - pages + 1) - 1, -1):
        if page == 1:
            fans.update(first)
            continue
        got, _ = read(page)
        fans.update(got)
    return fans


def short_description(raw: str, limit: int = 1000) -> str:
    """BGG descriptions come HTML-escaped with &#10; line breaks; keep about the first 1000
    characters, cutting a long paragraph at a sentence end."""
    text = html.unescape(html.unescape(raw)).replace("\r", "")
    text = re.sub(r"<[^>]+>", "", text)
    out = ""
    for para in (p.strip() for p in text.split("\n") if p.strip()):
        room = limit - len(out)
        if len(para) <= room:
            out = f"{out}\n\n{para}" if out else para
            continue
        if room > 150:  # enough room for part of this paragraph
            cut = para[:room]
            cut = cut[: cut.rfind(". ") + 1] if ". " in cut else cut.rsplit(" ", 1)[0]
            out = f"{out}\n\n{cut} …" if out else f"{cut} …"
        else:
            out += " …"
        break
    return out


def poll_winner(item: ET.Element, name: str) -> str:
    """The answer with the most votes in one of BGG's community polls."""
    poll = next((p for p in item.findall("poll") if p.get("name") == name), None)
    if poll is None:
        return ""
    best, votes = "", 0
    for r in poll.findall("results/result"):
        v = int(r.get("numvotes") or 0)
        if v > votes:
            best, votes = r.get("value") or "", v
    return best


def best_players(item: ET.Element) -> str:
    """Player counts the community votes 'Best' at (e.g. '3' or '3-4')."""
    poll = next((p for p in item.findall("poll") if p.get("name") == "suggested_numplayers"), None)
    if poll is None:
        return ""
    best = []
    for res in poll.findall("results"):
        counts = {r.get("value"): int(r.get("numvotes") or 0) for r in res.findall("result")}
        total = sum(counts.values())
        if total >= 5 and counts.get("Best", 0) == max(counts.values()) and counts.get("Best", 0) > 0:
            best.append(res.get("numplayers"))
    nums = [int(b) for b in best if b and b.isdigit()]
    if not nums:
        return ", ".join(best)
    return str(nums[0]) if len(nums) == 1 else f"{min(nums)}-{max(nums)}" if max(nums) - min(nums) + 1 == len(nums) else ", ".join(map(str, nums))


def fetch_details(ids: list[str]) -> dict[str, dict]:
    details = {}
    for i in range(0, len(ids), 20):
        root = bgg_get("thing", {"id": ",".join(ids[i : i + 20]), "stats": 1})
        for item in root.findall("item"):
            def val(tag):
                el = item.find(tag)
                return el.get("value") if el is not None else None
            name = next((n.get("value") for n in item.findall("name") if n.get("type") == "primary"), "")
            rank = next(
                (r.get("value") for r in item.findall("statistics/ratings/ranks/rank") if r.get("name") == "boardgame"),
                None,
            )
            details[item.get("id")] = {
                "name": name,
                "year": val("yearpublished") or "",
                "minplayers": val("minplayers") or "",
                "maxplayers": val("maxplayers") or "",
                "playtime": val("playingtime") or "",
                "weight": float(val("statistics/ratings/averageweight") or 0),
                "average": float(val("statistics/ratings/average") or 0),
                "bgg_rank": rank if rank and rank.isdigit() else "",
                "image": (item.findtext("thumbnail") or "").strip(),
                "description": short_description(item.findtext("description") or ""),
                "usersrated": int(float(val("statistics/ratings/usersrated") or 0)),
                "minage": val("minage") or "",
                "best_players": best_players(item),
                "community_age": poll_winner(item, "suggested_playerage"),
                "language": poll_winner(item, "language_dependence"),
                "designers": [l.get("value") for l in item.findall("link") if l.get("type") == "boardgamedesigner"],
                "mechanics": [l.get("value") for l in item.findall("link") if l.get("type") == "boardgamemechanic"],
                "categories": [l.get("value") for l in item.findall("link") if l.get("type") == "boardgamecategory"],
            }
    return details


# ------------------------------------------------------------------ scoring (plain statistics)

def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def similarity(mine: dict[str, float], theirs: dict[str, float]) -> tuple[float, int]:
    """Cosine similarity of mean-centred ratings on games both rated, damped when overlap is small."""
    common = [g for g in mine if g in theirs]
    if len(common) < MIN_COMMON:
        return 0.0, len(common)
    mu_a, mu_b = mean(mine.values()), mean(theirs.values())
    a = [mine[g] - mu_a for g in common]
    b = [theirs[g] - mu_b for g in common]
    num = sum(x * y for x, y in zip(a, b))
    den = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    if den == 0:
        return 0.0, len(common)
    return (num / den) * min(len(common), 10) / 10, len(common)


def base_name(name: str) -> str:
    """'Summoner Wars: Master Set' -> 'summoner wars'; 'Inis (2016)' -> 'inis'."""
    n = re.sub(r"\s*\([^)]*\)", "", name)
    n = re.split(r":| – | - ", n, maxsplit=1)[0]
    return normalize(n)


def predict(mine: dict[str, float], neighbours: dict[str, dict], exclude: set[str]) -> list[dict]:
    """Predicted rating for every game the neighbours rated that you don't have."""
    my_mean = mean(mine.values())
    num, den, fans = defaultdict(float), defaultdict(float), defaultdict(list)
    for user, nb in neighbours.items():
        sim, ratings, mu = nb["sim"], nb["ratings"], nb["mean"]
        for g, r in ratings.items():
            if g in exclude:
                continue
            num[g] += sim * (r - mu)
            den[g] += sim
            fans[g].append(user)
    out = []
    for g in num:
        n = len(fans[g])
        if n < MIN_FANS or den[g] <= 0:
            continue
        deviation = num[g] / den[g]
        score = my_mean + deviation * n / (n + SHRINK)
        if score > my_mean:  # only games you'd probably like more than your average game
            out.append({"id": g, "score": score, "n": n, "fans": fans[g]})
    out.sort(key=lambda x: -x["score"])
    return out


def item_signal(candidates: list[str], users: dict[str, dict], favourites: dict[str, str],
                mine: dict[str, float]) -> dict[str, float]:
    """Game-to-game: how much more often fans of your favourites love a game than chance would
    give (a binomial z-score per favourite, weighted by how much you love it). Games loved by
    fewer than 10 users get no signal, so a couple of lucky overlaps can't push a niche game up."""
    loved = {u: {g for g, r in rs.items() if r >= LIKED_MIN} for u, rs in users.items()}
    n_users = len(loved) or 1
    fan_sets = {fav: [s for s in loved.values() if fav in s] for fav in favourites}
    out = {}
    for g in candidates:
        lovers = sum(1 for s in loved.values() if g in s)
        if lovers < 10:
            continue
        p = lovers / n_users
        if p >= 1:
            continue
        num = den = 0.0
        for fav, fans in fan_sets.items():
            n = len(fans)
            if n < 10:
                continue
            k = sum(1 for s in fans if g in s)
            z = (k - n * p) / math.sqrt(n * p * (1 - p))
            w = mine.get(fav, LIKED_MIN) - LIKED_MIN + 1
            num += w * z
            den += w
        if den:
            out[g] = num / den
    return out


def reasons(game_id: str, fans: list[str], neighbours: dict, favourites: dict[str, str],
            uses: dict[str, int] | None = None) -> list[str]:
    """Your favourites that are surprisingly common among the users who loved this game.
    Scored by how far the count is above what chance would give (a binomial z-score), so a
    favourite needs real evidence, not two lucky overlaps. `uses` spreads reasons over the deck."""
    lovers = [u for u in fans if neighbours[u]["ratings"].get(game_id, 0) >= LIKED_MIN]
    n = len(lovers)
    if n < 3:
        return []
    total = len(neighbours)
    score = {}
    for fav in favourites:
        k = sum(1 for u in lovers if neighbours[u]["ratings"].get(fav, 0) >= LIKED_MIN)
        p = sum(1 for nb in neighbours.values() if nb["ratings"].get(fav, 0) >= LIKED_MIN) / total
        if k < 3 or p <= 0 or p >= 1:
            continue
        z = (k - n * p) / math.sqrt(n * p * (1 - p))
        if z > 1:  # clearly more than chance
            score[fav] = z / (1 + (uses or {}).get(fav, 0) / 25)
    best = sorted(score, key=lambda f: -score[f])[:2]
    if uses is not None:
        for f in best:
            uses[f] = uses.get(f, 0) + 1
    return [favourites[f] for f in best]


# ------------------------------------------------------------------ output

def write_outputs(rows: list[dict]) -> None:
    fields = ["rank", "name", "year", "predicted", "fans", "bgg_rank", "weight", "playtime",
              "players", "because_you_liked", "mechanics", "bgg_url"]
    with CSV_FILE.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fields})
    lines = [
        f"# Board game recommendations for you ({date.today().isoformat()})",
        "",
        "Predicted rating = what you'd probably rate it, from users whose ratings match yours.",
        "",
        "| # | Game | Predicted | BGG # | Weight | Time | Players | Because you liked |",
        "|---|------|-----------|-------|--------|------|---------|-------------------|",
    ]
    for r in rows:
        lines.append(
            f"| {r['rank']} | [{r['name']}]({r['bgg_url']}) ({r['year']}) | {r['predicted']} | "
            f"{r['bgg_rank'] or '-'} | {r['weight']} | {r['playtime']} min | {r['players']} | "
            f"{r['because_you_liked']} |"
        )
    MD_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_pool(rows: list[dict], details: dict[str, dict]) -> None:
    """Candidates for the smash-or-pass page, box art embedded so the page needs no outside images."""
    pool = []
    for r in rows:
        d = details[r["id"]]
        img = ""
        if d.get("image", "").startswith("https://"):
            try:
                resp = requests.get(d["image"], timeout=30)
                if resp.ok and len(resp.content) < 200_000:
                    kind = resp.headers.get("content-type", "image/jpeg").split(";")[0]
                    img = f"data:{kind};base64," + base64.b64encode(resp.content).decode()
            except requests.RequestException:
                pass
            time.sleep(0.2)
        pool.append({
            "id": r["id"], "name": d["name"], "year": d["year"], "predicted": float(r["predicted"]),
            "fans": r["fans"], "bgg_rank": d["bgg_rank"], "weight": round(d["weight"], 2),
            "playtime": d["playtime"], "minplayers": d["minplayers"], "maxplayers": d["maxplayers"],
            "average": round(d["average"], 2), "because": r["because_you_liked"],
            "mechanics": d["mechanics"], "categories": d["categories"], "designers": d["designers"],
            "description": d["description"], "usersrated": d["usersrated"], "minage": d["minage"],
            "best_players": d["best_players"], "community_age": d["community_age"], "language": d["language"],
            "image": img,
        })
    POOL_FILE.write_text(json.dumps(pool, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(pool)} games to {POOL_FILE.name} ({POOL_FILE.stat().st_size // 1024} KB).")


# ------------------------------------------------------------------ main

def write_my_games(collection: dict[str, dict], details: dict[str, dict]) -> None:
    mine = []
    for g, v in collection.items():
        d = details.get(g)
        if v["rating"] is None or not d:
            continue
        mine.append({"id": g, "name": d["name"], "rating": v["rating"], "weight": round(d["weight"], 2),
                     "mechanics": d["mechanics"], "categories": d["categories"]})
    mine.sort(key=lambda x: -x["rating"])
    MY_GAMES_FILE.write_text(json.dumps(mine, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(mine)} of your rated games to {MY_GAMES_FILE.name}.")


def enrich_pool() -> int:
    """Refresh the details of the games already in pool.json (quick; keeps scores and box art)."""
    pool = json.loads(POOL_FILE.read_text(encoding="utf-8"))
    details = fetch_details([g["id"] for g in pool])
    for g in pool:
        d = details.get(g["id"])
        if not d:
            continue
        for k in ("name", "year", "minplayers", "maxplayers", "playtime", "bgg_rank", "mechanics", "categories",
                  "designers", "description", "usersrated", "minage", "best_players", "community_age", "language"):
            g[k] = d[k]
        g["weight"], g["average"] = round(d["weight"], 2), round(d["average"], 2)
    POOL_FILE.write_text(json.dumps(pool, ensure_ascii=False), encoding="utf-8")
    print(f"Updated details for {sum(1 for g in pool if g['id'] in details)}/{len(pool)} games.")
    username = os.environ.get("BGG_USERNAME")
    if username:
        collection = fetch_collection(username, rated_only=False)
        write_my_games(collection, fetch_details(list(collection)))
    return 0


def main() -> int:
    if os.environ.get("ENRICH_ONLY") == "1":
        return enrich_pool()
    username = os.environ.get("BGG_USERNAME")
    if not username or not os.environ.get("BGG_TOKEN"):
        print("Set BGG_USERNAME and BGG_TOKEN.", file=sys.stderr)
        return 2
    dry_run = os.environ.get("DRY_RUN") == "1"
    state = json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}
    if os.environ.get("FORCE") != "1" and state.get("last_run"):
        days = (date.today() - date.fromisoformat(state["last_run"])).days
        if days < RUN_EVERY_DAYS:
            print(f"Last run {days} days ago; next refresh in {RUN_EVERY_DAYS - days} days.")
            return 0

    # 1. Your ratings and everything you already have.
    collection = fetch_collection(username, rated_only=False)
    # Use BGG's primary (English) names; collection names follow the user's language setting.
    my_details = fetch_details(list(collection))
    for g, d in my_details.items():
        collection[g]["name"] = d["name"] or collection[g]["name"]
    write_my_games(collection, my_details)
    mine = {g: v["rating"] for g, v in collection.items() if v["rating"] is not None}
    exclude = set(collection)
    swipes = json.loads(SWIPES_FILE.read_text()) if SWIPES_FILE.exists() else {}
    matching = dict(mine)  # your ratings plus swipes, used to find people with your taste
    for g, s in swipes.items():
        exclude.add(g)
        if g not in mine and s.get("choice") in ("table", "throw"):
            matching[g] = TABLE_RATING if s["choice"] == "table" else THROW_RATING
    if swipes:
        n_t = sum(1 for s in swipes.values() if s.get("choice") == "table")
        n_x = sum(1 for s in swipes.values() if s.get("choice") == "throw")
        print(f"Using {n_t} tabled and {n_x} thrown games from Table or Throw.")
    favourites = dict(
        sorted(
            ((g, collection[g]["name"]) for g, r in mine.items() if r >= LIKED_MIN),
            key=lambda x: -mine[x[0]],
        )[:MAX_SEEDS]
    )
    print(f"You rated {len(mine)} games (average {mean(mine.values()):.1f}); "
          f"{len(favourites)} favourites: {', '.join(favourites.values())}")
    if len(mine) < MIN_COMMON + 1 or not favourites:
        print("Not enough rated games to work with.", file=sys.stderr)
        return 1

    # 2. Users who also loved your favourites.
    votes = defaultdict(float)
    for g, name in favourites.items():
        fans = fetch_fans(g, COMMENT_PAGES)
        loved = [u for u, r in fans.items() if r >= LIKED_MIN and u.lower() != username.lower()]
        for u in loved:
            votes[u] += 1
        print(f"  {name}: {len(fans)} ratings read, {len(loved)} users rated it {LIKED_MIN:.0f}+")
    candidates = sorted(votes, key=lambda u: -votes[u])[:MAX_NEIGHBOURS]
    print(f"{len(votes)} users share at least one favourite; reading the top {len(candidates)} collections.")

    # 3. Their collections and how well their taste matches yours.
    neighbours, users = {}, {}
    for u, coll in fetch_collections_bulk(candidates).items():
        ratings = {g: v["rating"] for g, v in coll.items() if v["rating"] is not None}
        users[u] = ratings
        sim, common = similarity(matching, ratings)
        if sim > 0:
            neighbours[u] = {"sim": sim, "ratings": ratings, "mean": mean(ratings.values()), "common": common}
    print(f"{len(neighbours)} users with similar taste.")
    if not neighbours:
        print("No similar users found.", file=sys.stderr)
        return 1

    # 4. Predict, then 5. add details and reasons.
    have_bases = {base_name(v["name"]) for v in collection.values()}
    preds = predict(mine, neighbours, exclude)
    # Blend in the game-to-game signal for the ranking (the shown prediction stays as is).
    lift = item_signal([p["id"] for p in preds], users, favourites, mine)
    if lift:
        vals = list(lift.values())
        mu_l = mean(vals)
        sd_l = math.sqrt(mean((v - mu_l) ** 2 for v in vals)) or 1
        for p in preds:
            p["rank_score"] = p["score"] + ITEM_WEIGHT * (lift.get(p["id"], mu_l) - mu_l) / sd_l
        preds.sort(key=lambda p: -p["rank_score"])
    details = fetch_details([p["id"] for p in preds[: POOL_N + 60]])
    preds = [
        p for p in preds
        if p["id"] in details and base_name(details[p["id"]]["name"]) not in have_bases
    ]
    rows, uses = [], {}
    for p in preds:
        d = details.get(p["id"])
        if not d:
            continue
        rows.append({
            "rank": len(rows) + 1,
            "name": d["name"],
            "year": d["year"],
            "predicted": f"{p['score']:.1f}",
            "fans": p["n"],
            "bgg_rank": d["bgg_rank"],
            "weight": f"{d['weight']:.1f}",
            "playtime": d["playtime"],
            "players": f"{d['minplayers']}-{d['maxplayers']}",
            "because_you_liked": " & ".join(reasons(p["id"], p["fans"], neighbours, favourites, uses)),
            "mechanics": ", ".join(d["mechanics"][:4]),
            "bgg_url": f"https://boardgamegeek.com/boardgame/{p['id']}",
            "id": p["id"],
        })
        if len(rows) == POOL_N:
            break

    for r in rows[:15]:
        print(f"  {r['rank']:>2}. {r['name']} ({r['year']}) predicted {r['predicted']} "
              f"[{r['fans']} fans, weight {r['weight']}] because: {r['because_you_liked']}")
    write_outputs(rows[:TOP_N])
    write_pool(rows, details)

    if not dry_run:
        STATE_FILE.write_text(json.dumps({"last_run": date.today().isoformat()}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
