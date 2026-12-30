"""Build everything the app shows: from the songs file to a saved model.

Run from the repo root:  python build_model.py   (about 15 seconds)

It writes two files, and app.py only reads them:
  models/hit_model.joblib   the chosen model, preparation included
  models/results.json       every number and small table on the screen
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Another version trains a different forest, and the comparison picks another model.
# So stop here if the venv is not active (see README.md).
assert sklearn.__version__ == "1.9.1", f"activate the venv first: scikit-learn is {sklearn.__version__}, not 1.9.1"

HIT = 70         # a song with popularity 70 or more is a hit
SEED = 42        # the split and the models
SAMPLE_SEED = 7  # the thirty test songs shown on the screen

# Stage 5: rules the TEAM wrote, not the model. Round numbers, fixed before
# the test set was scored, and never tuned on it. A score is 0 to 100.
TEAM_RULES = [
    {
        "user": "חברת תקליטים שמפחדת לפספס את הלהיט הבא",
        "cutoff": 40,
    },
    {
        "user": "חברה שמשלמת על קידום של כל שיר שסומן",
        "cutoff": 70,
    },
]

results = {"hit_popularity": HIT, "model_cutoff": 50}


# ---------------------------------------------------------------- stage 1
print("\n=== 1. Load and clean ===")

songs = pd.read_csv("data/spotify_tracks.csv", index_col=0)
print("rows in the file:", len(songs))

no_empty = songs.dropna(subset=["artists"])                  # the one empty row
one_row = no_empty.drop_duplicates(subset="track_id")        # one row per song id
clean = one_row[one_row["popularity"] > 0].copy()            # 0 means "not measured"
print("after dropping the empty row:", len(no_empty))
print("after one row per track_id:", len(one_row))
print("after dropping popularity 0:", len(clean))

# The answer column. Popularity builds it, so popularity is never an input.
clean["hit"] = clean["popularity"] >= HIT
print("hits:", clean["hit"].sum(), "=", round(clean["hit"].mean() * 100, 1), "%")

assert len(clean) == 80293
assert clean["hit"].sum() == 3126

# 0 in these two columns is a missing value dressed as a number. Keep the row.
clean["tempo"] = clean["tempo"].replace(0, np.nan)
clean["time_signature"] = clean["time_signature"].replace(0, np.nan)

first = clean.iloc[0]
results["cleaning"] = {
    "steps": [
        {"step": "הקובץ המקורי", "removed": 0, "left": len(songs)},
        {"step": "מורידים שורה ריקה", "removed": len(songs) - len(no_empty), "left": len(no_empty)},
        {"step": "מורידים כפילויות: שורה אחת לכל מזהה שיר", "removed": len(no_empty) - len(one_row), "left": len(one_row)},
        {"step": "מורידים פופולריות 0: לא נמדדה", "removed": len(one_row) - len(clean), "left": len(clean)},
    ],
    "songs": len(clean),
    "hits": int(clean["hit"].sum()),
    "hit_percent": round(clean["hit"].mean() * 100, 1),
    "example_row": {
        "track_name": first["track_name"],
        "artists": first["artists"],
        "track_genre": first["track_genre"],
        "popularity": int(first["popularity"]),
        "hit": bool(first["hit"]),
    },
}


# ------------------------------------------------------------------ split
print("\n=== 2. Split by song ===")

# The same song can appear under several track ids (single, album, compilation).
# So a "song" is the artist together with the name, and it goes to one side only.
clean["song"] = clean["artists"] + " | " + clean["track_name"]
splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
train_rows, test_rows = next(splitter.split(clean, groups=clean["song"]))
train = clean.iloc[train_rows].copy()
test = clean.iloc[test_rows].copy()
print("train:", len(train), "rows,", train["hit"].sum(), "hits")
print("test:", len(test), "rows,", test["hit"].sum(), "hits")
print("songs on both sides:", len(set(train["song"]) & set(test["song"])))

assert len(train) == 64238
assert len(test) == 16055
assert test["hit"].sum() == 620
assert not set(train["song"]) & set(test["song"])

results["split"] = {
    "train": len(train),
    "test": len(test),
    "test_hits": int(test["hit"].sum()),
}


# ------------------------------------------------------------ artist sign
print("\n=== 3. The artist sign: did one of the song's artists already have a hit? ===")

# For every artist: which songs of theirs are hits, in the TRAINING data only.
hit_songs_of = {}
for names, song in zip(train.loc[train["hit"], "artists"], train.loc[train["hit"], "song"]):
    for name in names.split(";"):
        hit_songs_of.setdefault(name.strip(), set()).add(song)
print("artists with a hit in the training data:", len(hit_songs_of))


def artist_had_hit(names, song):
    """1 if one of the artists has a hit in the training data that is ANOTHER song.

    Leaving the song itself out matters for training rows: otherwise every hit
    would get 1 because of itself, and the row would tell the model its answer.
    A test song is never in the training data, so for it nothing is left out.
    """
    for name in names.split(";"):
        other_hits = hit_songs_of.get(name.strip(), set()) - {song}
        if other_hits:
            return 1
    return 0


for rows in (train, test):
    rows["artist_had_hit"] = [
        artist_had_hit(names, song) for names, song in zip(rows["artists"], rows["song"])
    ]
print("training songs with the sign:", train["artist_had_hit"].sum())


# ---------------------------------------------------------------- stage 2
print("\n=== 4. Look for signal (training data only) ===")

train_percent = train["hit"].mean() * 100
print("hits in every 100 training songs:", round(train_percent, 1))

by_genre = train.groupby("track_genre")["hit"].agg(songs="size", hits="sum")
by_genre["percent"] = (by_genre["hits"] / by_genre["songs"] * 100).round(2)
by_genre = by_genre.sort_values(["percent", "songs"], ascending=False)
print(by_genre.head(6))
print(by_genre.tail(6))
print("genres with no hit at all:", (by_genre["hits"] == 0).sum(), "of", len(by_genre))

# One sound column, the one eda_plan.md names: danceability, how easy it is to dance to.
# Five equal groups, from the hardest to dance to, to the easiest.
group = pd.qcut(train["danceability"], 5, labels=["hardest", "hard", "middle", "easy", "easiest"])
by_dance = (train.groupby(group, observed=True)["hit"].mean() * 100).round(1)
print(by_dance)

by_artist = train.groupby("artist_had_hit")["hit"].agg(songs="size", hits="sum")
by_artist["percent"] = (by_artist["hits"] / by_artist["songs"] * 100).round(2)
print(by_artist)

results["signal"] = {
    "train_percent": round(train_percent, 1),
    "genres": {
        genre: {"songs": int(row["songs"]), "hits": int(row["hits"]), "percent": float(row["percent"])}
        for genre, row in by_genre.iterrows()
    },
    "danceability": {str(name): float(value) for name, value in by_dance.items()},
    "artist": {
        "yes": float(by_artist.loc[1, "percent"]),
        "no": float(by_artist.loc[0, "percent"]),
    },
}


# ---------------------------------------------------------------- stage 3
def score_on_test(name, said_hit):
    """Count the two errors and the right answers on the test set."""
    was_hit = test["hit"].to_numpy()
    said_hit = np.asarray(said_hit, dtype=bool)
    row = {
        "name": name,
        "caught": int((was_hit & said_hit).sum()),
        "misses": int((was_hit & ~said_hit).sum()),
        "false_alarms": int((~was_hit & said_hit).sum()),
        "right": int((was_hit == said_hit).sum()),
    }
    print(row)
    return row


print("\n=== 5. Two rows without a model: the baseline and the simple rule ===")

baseline = score_on_test("תמיד «לא להיט» (baseline)", np.zeros(len(test), dtype=bool))
assert baseline["right"] == 15435 and baseline["caught"] == 0

rule = score_on_test("כלל פשוט: לאמן כבר היה להיט", test["artist_had_hit"] == 1)
assert rule["right"] == 13802
assert (rule["caught"], rule["misses"], rule["false_alarms"]) == (465, 155, 2098)


print("\n=== 6. What goes into the model ===")

# Only columns that are known before the song comes out.
numbers = ["danceability", "energy", "loudness", "speechiness", "acousticness",
           "instrumentalness", "liveness", "valence", "tempo", "duration_ms"]
categories = ["track_genre", "key", "time_signature", "mode"]  # the last three only look like numbers
yes_no = ["explicit", "artist_had_hit"]
inputs = numbers + categories + yes_no
print("inputs:", inputs)
print("left out: popularity (it is the answer), names and ids")


def prepare():
    """Turn the columns into numbers. Missing: the middle value, or the most common category."""
    return ColumnTransformer([
        ("numbers", Pipeline([("fill", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), numbers),
        ("categories", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                                 ("columns", OneHotEncoder(handle_unknown="ignore"))]), categories),
        ("yes_no", "passthrough", yes_no),
    ])


print("\n=== 7. Train three models, and count their errors on the test set ===")

# Only 4 songs in 100 are hits, so a model can say "not a hit" almost always and
# be right. class_weight="balanced" makes a mistake on a hit cost more in training.
# The two size settings (max_depth, min_samples_leaf) were picked with
# cross-validation inside the training data; the test set was not used for that.
models = {
    "logistic regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "עץ החלטה": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                            class_weight="balanced", random_state=SEED, n_jobs=-1),
}
fitted = {}
model_rows = []
for name, model in models.items():
    fitted[name] = Pipeline([("prepare", prepare()), ("model", model)])
    fitted[name].fit(train[inputs], train["hit"])
    model_rows.append(score_on_test(name, fitted[name].predict(test[inputs])))

print("the same forest without class_weight, to see why we need it:")
plain = Pipeline([("prepare", prepare()),
                  ("model", RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                                   random_state=SEED, n_jobs=-1))])
plain.fit(train[inputs], train["hit"])
score_on_test("Random Forest, without class_weight", plain.predict(test[inputs]))  # printed only, not on the screen


print("\n=== 8. Choose by the costly error ===")

# Our decision, not a fact about songs: for a record company that fears missing the
# next hit, the costly error is a miss. Stage 5 has a company that fears the other error.
# So: the fewest misses, among models with no more false alarms than the simple rule.
allowed = [row for row in model_rows if row["false_alarms"] <= rule["false_alarms"]]
better = [row for row in allowed if row["misses"] < rule["misses"]]
if not better:
    # The course rule: the simple rule won? Submit the rule, and explain why.
    # Then stages 4 and 5 must run on the rule, and the app has to be rewritten to say so.
    raise SystemExit("No model beats the simple rule. The rule is the answer; do not ship a model.")

chosen = min(better, key=lambda row: row["misses"])
too_many = [row for row in model_rows
            if row["misses"] < chosen["misses"] and row["false_alarms"] > rule["false_alarms"]]
print("chosen:", chosen["name"])
print("fewer misses, but more false alarms than the rule:", [row["name"] for row in too_many])

reason = [
    f"החלטנו: לחברה שמפחדת לפספס, הטעות היקרה היא פספוס. "
    f"הגבול: לא יותר התראות שווא מהכלל הפשוט ({rule['false_alarms']:,})."
]
reason += [
    f"המודל {row['name']} פספס פחות, רק {row['misses']:,}, "
    f"אבל עבר את הגבול: {row['false_alarms']:,} התראות שווא."
    for row in too_many
]
reason.append(f"מבין המודלים שבתוך הגבול, {chosen['name']} פספס הכי מעט: {chosen['misses']:,}.")
print("\n".join(reason))

results["comparison"] = {
    "rows": [baseline, rule] + model_rows,
    "chosen": chosen["name"],
    "reason": reason,
}
best = fitted[chosen["name"]]


print("\n=== 9. Thirty test songs for the screen: 15 hits and 15 that are not ===")

# Hits are rare, so 30 random songs would hold about one. Decided in advance: 15 and 15.
test["score"] = best.predict_proba(test[inputs])[:, 1] * 100
sample = pd.concat([
    test[test["hit"]].sample(15, random_state=SAMPLE_SEED),
    test[~test["hit"]].sample(15, random_state=SAMPLE_SEED),
])
results["sample"] = [
    {"track_name": row["track_name"], "artists": row["artists"], "genre": row["track_genre"],
     "was_hit": bool(row["hit"]), "said_hit": bool(row["score"] >= 50),
     "artist_had_hit": bool(row["artist_had_hit"])}
    for _, row in sample.iterrows()
]
print("right on", sum(r["was_hit"] == r["said_hit"] for r in results["sample"]), "of 30")


print("\n=== 9b. Where is the chosen model wrong? The two signs of stage 2, in each group ===")

# Not a new model and not a new split: the same test songs, in four groups by
# what happened and what the model said. For each group, the two signs of stage 2:
# did the artist already have a hit, and how many hits the song's genre has in every 100
# (counted in the training data only).
test["said_hit"] = test["score"] >= 50
genre_percent = train.groupby("track_genre")["hit"].mean() * 100
test["genre_percent"] = test["track_genre"].map(genre_percent)

groups = {
    "caught": test["hit"] & test["said_hit"],
    "missed": test["hit"] & ~test["said_hit"],
    "false_alarms": ~test["hit"] & test["said_hit"],
    "right_no": ~test["hit"] & ~test["said_hit"],
}
errors = {}
for name, rows in groups.items():
    group = test[rows]
    errors[name] = {
        "songs": len(group),
        "artist_had_hit": int(group["artist_had_hit"].sum()),
        "artist_percent": round(group["artist_had_hit"].mean() * 100),
        "genre_percent": float(round(group["genre_percent"].median(), 1)),  # printed only, not on the screen
    }
    print(name, errors[name])

assert errors["missed"]["songs"] == chosen["misses"]
assert errors["false_alarms"]["songs"] == chosen["false_alarms"]
# The sentence under this table in the app says: the missed hits look like the songs that
# were not hits, and the false alarms look like the hits. If this fails, rewrite that sentence.
assert errors["missed"]["artist_percent"] < 50 < errors["caught"]["artist_percent"]
assert errors["right_no"]["artist_percent"] < 50 < errors["false_alarms"]["artist_percent"]

# A false alarm that was close: popularity 60 to 69, when a hit starts at 70.
close = test[groups["false_alarms"]]["popularity"] >= HIT - 10
errors["false_alarms"]["almost_hits"] = int(close.sum())
print("false alarms with popularity", HIT - 10, "to", HIT - 1, ":", int(close.sum()))
other = test[groups["right_no"]]["popularity"] >= HIT - 10
print("the same among the songs the model was right to pass on:", int(other.sum()), "of", int(groups["right_no"].sum()))
results["errors"] = errors


# ---------------------------------------------------------------- stage 5
print("\n=== 10. What each team rule would have cost on the test set ===")

for team_rule in TEAM_RULES:
    promoted = test["score"] >= team_rule["cutoff"]
    team_rule["promoted"] = int(promoted.sum())
    team_rule["missed"] = int((test["hit"] & ~promoted).sum())
    team_rule["for_nothing"] = int((~test["hit"] & promoted).sum())
    print(team_rule)
results["team_rules"] = TEAM_RULES


# ---------------------------------------------------------------- stage 4
print("\n=== 11. Typical values for the inputs the app does not ask about ===")

typical = {column: float(train[column].median())
           for column in ["loudness", "speechiness", "instrumentalness", "liveness", "valence", "tempo"]}
typical.update({column: int(train[column].mode()[0]) for column in ["key", "time_signature", "mode"]})
typical["explicit"] = bool(train["explicit"].mode()[0])
print(typical)

# The help line under the length slider: how many songs are between 2 and 5 minutes.
minutes = clean["duration_ms"] / 60000
results["percent_2_to_5_minutes"] = round(minutes.between(2, 5).mean() * 100)
print("songs of 2 to 5 minutes:", results["percent_2_to_5_minutes"], "in every 100")
results["inputs"] = inputs
results["typical"] = typical


print("\n=== 12. Save ===")
Path("models").mkdir(exist_ok=True)
if hasattr(best["model"], "n_jobs"):
    best["model"].n_jobs = 1  # one song at a time in the app: one core is faster
joblib.dump(best, "models/hit_model.joblib", compress=3)
Path("models/results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
for path in ("models/hit_model.joblib", "models/results.json"):
    print(path, round(Path(path).stat().st_size / 1e6, 1), "MB")
