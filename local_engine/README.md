# Local engine (Recommend.Games, on your own computer)

Runs the open-source [Recommend.Games](https://gitlab.com/recommend.games/board-game-recommender)
engine (MIT licence) locally, for personal recommendations only. **Everything here runs on your
computer**: the dataset and the trained model live in `local_engine/data/`, which git ignores.
Never commit them, publish them, or use them for anything public.

## What you need

- Python 3.12 or newer, ~8 GB RAM, ~6 GB free disk.
- The ratings dataset: Kaggle, **"BoardGameGeek Reviews"** by jvanelteren, **version 4** (2025),
  file `bgg-26m-reviews.csv` (~26 million ratings). Free Kaggle account needed.
- Your BGG collection export: on BGG, go to your Collection, then Export, and download the CSV.

## Easiest: the notebook

Open `recommender.ipynb` (in VS Code, or with `pip install notebook` then `jupyter notebook`) and run
the cells top to bottom. It installs the packages, prepares the data, trains, and shows your top
picks with BGG links, filters (weight, playtime, players) and "similar to games I love".

## Or step by step in a terminal (first time: 30-60 minutes, mostly downloads)

```bash
cd local_engine
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install "board-game-recommender[torch]" polars

mkdir -p data
# put bgg-26m-reviews.csv and your collection export (as collection.csv) in data/

python prepare.py --ratings data/bgg-26m-reviews.csv --collection data/collection.csv
python train.py                                        # ~5-20 minutes
python recommend_me.py --collection data/collection.csv
```

The last step prints your top 25 and writes the top 100 to `data/my_recommendations.csv`.
It leaves out everything in your collection (owned, rated, wishlist, ...).

**Games similar to ones you name** (BGG ids from the game's URL):

```bash
python recommend_me.py --collection data/collection.csv --like 155821 39463   # Inis, Cosmic Encounter
```

## After rating more games on BGG

Export your collection again, then rerun `prepare.py`, `train.py` and `recommend_me.py`
(about 15 minutes).

## Notes

- The dataset is a 2025 snapshot: games released after it aren't known to the model. The other
  recommender in this repo (`recommend.py`) uses live BGG data, so it does know new releases.
- Defaults are the engine's own (32-number taste vectors, 20 epochs). `python train.py --help`
  shows the options.
- `prepare.py` drops users with fewer than 10 ratings and games with fewer than 30, which makes
  training faster without hurting the results much. Your own ratings are always kept.
