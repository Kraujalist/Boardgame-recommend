# Board game recommender

Recommends board games from your own BoardGameGeek ratings, and feeds a smash-or-pass page.

**How it works** (plain statistics, no AI or machine-learning model is trained on BGG data):

1. Reads your rated games from BGG. Games rated 8+ are your favourites.
2. Finds BGG users who also rated your favourites 8+.
3. Measures how closely each of those users' ratings match yours on games you both rated.
4. Predicts your rating for games you don't have yet from how much the closest-matching users
   liked them, compared with their own average.
5. Leaves out games you already have (owned, rated, wishlist) and other versions of them.

**Output**

- `recommendations.md` / `.csv`: top 40, with predicted rating, weight, playtime and
  "because you liked ...".
- `pool.json`: top 250 with box art, the deck for the smash-or-pass page.

**Table or Throw page** (`page/index.html`, published as a Claude artifact with `pool.json`):
swipe games to "Table it" or "Throw it". The deck re-ranks as you swipe by counting which
mechanics, themes, designers, weights and lengths you table or throw, on top of the predicted
rating. 15% of cards are wildcards from further down the list. Swipes are saved to your account.

**Refreshing** (ask Claude): copy the swipes from the page into `swipes.json`, run the workflow,
and republish the page with the new `pool.json`. Tabled games count as an 8.5 rating and thrown
games as 4.5 when matching you with other users, and swiped games leave the deck.

**Setup**: add repository secrets `BGG_USERNAME` and `BGG_TOKEN`, then run
Actions → Recommendations → Run workflow.

Settings are at the top of `recommend.py`.
