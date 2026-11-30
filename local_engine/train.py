#!/usr/bin/env python3
"""
Step 2: train the Recommend.Games engine on data/ratings.jl (from prepare.py).

    python train.py

Takes roughly 5-20 minutes on a laptop for ~20 million ratings (CPU is fine; a GPU is used
automatically by PyTorch if available). Saves data/model.npz, which stays on your computer.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import warnings
from pathlib import Path

import polars as pl
from board_game_recommender import dnn

HERE = Path(__file__).parent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ratings", type=Path, default=HERE / "data" / "ratings.jl")
    ap.add_argument("--model", type=Path, default=HERE / "data" / "model.npz")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--factors", type=int, default=32, help="size of the taste vectors")
    ap.add_argument("--batch-size", type=int, default=1 << 16, help="rows per training step (engine default)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)  # the progress lines below are enough
    warnings.filterwarnings("ignore", category=UserWarning, module="board_game_recommender")

    ratings = pl.read_ndjson(args.ratings)
    print(f"Training on {ratings.height:,} ratings, {args.epochs} epochs…")
    start = time.time()

    def progress(epoch: int, _result) -> None:
        elapsed = time.time() - start
        print(f"  epoch {epoch}/{args.epochs}  ({elapsed / 60:.1f} min, "
              f"~{elapsed / epoch * (args.epochs - epoch) / 60:.1f} min left)", flush=True)

    result = dnn.train(ratings, num_epochs=args.epochs, num_factors=args.factors, seed=args.seed,
                       batch_size=args.batch_size, on_epoch_end=progress)
    result.to_collaborative_filtering_data().to_npz(args.model)
    print(f"Saved {args.model} after {(time.time() - start) / 60:.1f} min.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
