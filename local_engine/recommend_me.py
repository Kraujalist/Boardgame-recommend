#!/usr/bin/env python3
"""
Step 3: your recommendations from the trained model.

    python recommend_me.py --collection data/collection.csv

Leaves out everything in your BGG collection (owned, rated, wishlist, ...) and every game you
swiped on the Table or Throw page, and writes
data/my_recommendations.csv. With --like you get games similar to ones you name instead:

    python recommend_me.py --collection data/collection.csv --like 155821 39463
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import polars as pl
from board_game_recommender.light import LightGamesRecommender

HERE = Path(__file__).parent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=HERE / "data" / "model.npz")
    ap.add_argument("--collection", type=Path, required=True, help="your BGG collection export (CSV)")
    ap.add_argument("--username", default="snorby")
    ap.add_argument("--games", type=Path, default=HERE / "data" / "games.csv", help="id -> name (from prepare.py)")
    ap.add_argument("--like", type=int, nargs="*", help="BGG ids: show games similar to these instead")
    ap.add_argument("--swipes", type=Path, default=HERE.parent / "swipes.json",
                    help="leave out games you already swiped (default: ../swipes.json if it exists)")
    ap.add_argument("--top", type=int, default=100)
    ap.add_argument("--out", type=Path, default=HERE / "data" / "my_recommendations.csv")
    args = ap.parse_args()
    me = args.username.lower()

    model = LightGamesRecommender.from_npz(args.model)
    if not args.like and me not in model.known_users:
        sys.exit(f"'{me}' isn't in the trained model. Did prepare.py add your collection export?")

    collection = pl.read_csv(args.collection, infer_schema_length=0)
    have = set(collection["objectid"].cast(pl.Int64, strict=False).drop_nulls().to_list())
    if args.swipes and args.swipes.exists():
        have |= {int(g) for g in json.loads(args.swipes.read_text()) if g.isdigit()}

    if args.like:
        recs = model.recommend_similar(args.like)
        score_col, rank_col = "_all_score", "_all_rank"
        have |= set(args.like)
    else:
        recs = model.recommend([me])
        score_col, rank_col = f"{me}_score", f"{me}_rank"

    recs = (
        recs.rename({"index": "bgg_id", score_col: "score"})
        .drop(rank_col)
        .filter(~pl.col("bgg_id").is_in(list(have)))
        .sort("score", descending=True)
        .head(args.top)
        .with_row_index("rank", offset=1)
    )
    if args.games.exists():
        names = pl.read_csv(args.games).with_columns(pl.col("bgg_id").cast(pl.Int64))
        recs = recs.join(names, on="bgg_id", how="left").select("rank", "bgg_id", "name", "score")
    recs = recs.with_columns(
        pl.format("https://boardgamegeek.com/boardgame/{}", pl.col("bgg_id")).alias("bgg_url")
    )
    recs.write_csv(args.out)

    with pl.Config(tbl_rows=25, tbl_width_chars=120, fmt_str_lengths=50):
        print(recs.head(25))
    print(f"\nFull list ({recs.height} games): {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
