#!/usr/bin/env python3
"""
Step 1: turn a downloaded ratings dataset into the engine's training file, with your own
ratings added.

    python prepare.py --ratings data/ratings.csv --collection data/collection.csv

--ratings     any CSV or JSON-lines file with one row per (user, game, rating).
              Column names are detected automatically (user / username / bgg_user_name,
              ID / game_id / bgg_id, rating / bgg_user_rating); override with
              --user-col / --game-col / --rating-col.
--collection  your own collection export from BGG (Collection page -> Export -> CSV).
--swipes      optional: swipes.json from the Table or Throw page (default: ../swipes.json if it
              exists). "Table it" counts as a rating of 8.5 and "Throw it" as 4.5, for games you
              haven't rated yourself.

Writes data/ratings.jl (for training) and data/games.csv (id -> name, if the dataset has
names). Everything stays in data/, which git ignores.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import polars as pl

HERE = Path(__file__).parent
USER_CANDIDATES = ["bgg_user_name", "user", "username", "user_name", "userid"]
GAME_CANDIDATES = ["bgg_id", "id", "game_id", "gameid", "objectid"]
RATING_CANDIDATES = ["bgg_user_rating", "rating", "user_rating", "userrating"]
NAME_CANDIDATES = ["name", "game_name", "objectname", "title"]


def scan(path: Path) -> pl.LazyFrame:
    if path.suffix.lower() in {".jl", ".jsonl", ".ndjson", ".json"}:
        return pl.scan_ndjson(path, infer_schema_length=10_000)
    return pl.scan_csv(path, infer_schema_length=10_000, ignore_errors=True)


def pick(columns: list[str], wanted: str | None, candidates: list[str], what: str) -> str | None:
    if wanted:
        if wanted not in columns:
            sys.exit(f"Column '{wanted}' not found. Columns are: {columns}")
        return wanted
    lower = {c.lower(): c for c in columns}
    for c in candidates:
        if c in lower:
            return lower[c]
    if what == "name":
        return None
    sys.exit(f"Couldn't find the {what} column. Columns are: {columns}. Use --{what}-col.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ratings", required=True, type=Path)
    ap.add_argument("--collection", required=True, type=Path)
    ap.add_argument("--swipes", type=Path, default=HERE.parent / "swipes.json",
                    help="Table or Throw swipes (default: ../swipes.json, skipped if missing)")
    ap.add_argument("--table-rating", type=float, default=8.5)
    ap.add_argument("--throw-rating", type=float, default=4.5)
    ap.add_argument("--username", default="snorby", help="your BGG username (default: snorby)")
    ap.add_argument("--user-col")
    ap.add_argument("--game-col")
    ap.add_argument("--rating-col")
    ap.add_argument("--min-user-ratings", type=int, default=10, help="drop users with fewer ratings")
    ap.add_argument("--min-game-ratings", type=int, default=30, help="drop games with fewer ratings")
    ap.add_argument("--out-dir", type=Path, default=HERE / "data")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    me = args.username.lower()

    lf = scan(args.ratings)
    cols = lf.collect_schema().names()
    ucol = pick(cols, args.user_col, USER_CANDIDATES, "user")
    gcol = pick(cols, args.game_col, GAME_CANDIDATES, "game")
    rcol = pick(cols, args.rating_col, RATING_CANDIDATES, "rating")
    ncol = pick(cols, None, NAME_CANDIDATES, "name")
    print(f"Using columns: user={ucol}, game={gcol}, rating={rcol}" + (f", name={ncol}" if ncol else ""))

    ratings = (
        lf.select(
            pl.col(ucol).cast(pl.Utf8).str.to_lowercase().alias("bgg_user_name"),
            pl.col(gcol).cast(pl.Int64, strict=False).alias("bgg_id"),
            pl.col(rcol).cast(pl.Float64, strict=False).alias("bgg_user_rating"),
        )
        .drop_nulls()
        .filter(pl.col("bgg_user_rating").is_between(1, 10))
        .filter(pl.col("bgg_user_name") != me)  # your current ratings come from your export below
    )

    # Your own ratings from the BGG collection export.
    mine = (
        pl.read_csv(args.collection, infer_schema_length=0)
        .select(
            pl.lit(me).alias("bgg_user_name"),
            pl.col("objectid").cast(pl.Int64, strict=False).alias("bgg_id"),
            pl.col("rating").cast(pl.Float64, strict=False).alias("bgg_user_rating"),
        )
        .drop_nulls()
        .filter(pl.col("bgg_user_rating") > 0)
    )
    print(f"Your ratings from the export: {mine.height}")

    # Table or Throw swipes as extra ratings, for games you haven't rated yourself.
    if args.swipes and args.swipes.exists():
        swipes = json.loads(args.swipes.read_text())
        rated = set(mine["bgg_id"].to_list())
        extra = [
            {"bgg_user_name": me, "bgg_id": int(g),
             "bgg_user_rating": args.table_rating if s.get("choice") == "table" else args.throw_rating}
            for g, s in swipes.items()
            if s.get("choice") in ("table", "throw") and g.isdigit() and int(g) not in rated
        ]
        if extra:
            mine = pl.concat([mine, pl.DataFrame(extra, schema=mine.schema)])
        n_t = sum(1 for e in extra if e["bgg_user_rating"] == args.table_rating)
        print(f"Added {len(extra)} swipes as ratings ({n_t} tabled, {len(extra) - n_t} thrown).")

    # Keep users and games with enough ratings (smaller and better), but always keep you.
    game_counts = ratings.group_by("bgg_id").len().filter(pl.col("len") >= args.min_game_ratings)
    ratings = ratings.join(game_counts.select("bgg_id"), on="bgg_id", how="semi")
    user_counts = ratings.group_by("bgg_user_name").len().filter(pl.col("len") >= args.min_user_ratings)
    ratings = ratings.join(user_counts.select("bgg_user_name"), on="bgg_user_name", how="semi")

    full = pl.concat([ratings.collect(), mine]).unique(subset=["bgg_user_name", "bgg_id"], keep="last")
    out = args.out_dir / "ratings.jl"
    full.write_ndjson(out)
    print(f"Wrote {full.height:,} ratings from {full['bgg_user_name'].n_unique():,} users "
          f"on {full['bgg_id'].n_unique():,} games to {out}")

    if ncol:
        names = (
            lf.select(pl.col(gcol).cast(pl.Int64, strict=False).alias("bgg_id"), pl.col(ncol).alias("name"))
            .drop_nulls()
            .unique(subset="bgg_id")
            .collect()
        )
        names.write_csv(args.out_dir / "games.csv")
        print(f"Wrote {names.height:,} game names to {args.out_dir / 'games.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
