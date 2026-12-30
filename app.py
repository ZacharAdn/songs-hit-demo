"""From data to product, in five stages: one tab per stage, on the songs data.

Run from the repo root:  streamlit run app.py
The app only reads models/hit_model.joblib and models/results.json. It never trains:
to change the model or a number, change build_model.py and run it again.
"""

import json
from html import escape

import altair as alt
import joblib
import pandas as pd
import streamlit as st

BLUE = "#257de0"  # hits

# number, tab name, level, question, example. Same words as on the class slide.
STAGES = [
    ("1", "מכירים את הנתונים", "לתאר", "מה קרה?",
     "בקובץ יש שירים מהעבר. כמה מהם היו להיטים?"),
    ("2", "מחפשים סיגנל: סימן לתשובה", "לתאר", "מה קרה?",
     "באילו ז'אנרים יש הרבה להיטים, ובאילו כמעט אין?"),
    ("3", "בוחרים מודל, ובודקים אותו", "לחזות", "מה יקרה?",
     "שירים מהעבר ששמנו בצד. המודל לא למד מהם, ואנחנו יודעים מי היה להיט: "
     "כמה להיטים כל מודל פספס, וכמה התראות שווא נתן?"),
    ("4", "מכניסים קלט חדש, והמודל עונה", "לחזות", "מה יקרה?",
     "שיר חדש, עם הז'אנר והצליל שלו: האם הוא יהיה להיט?"),
    ("5", "מחליטים מה המשתמש עושה עם התשובה", "להמליץ", "מה לעשות?",
     "המודל ענה: להיט. חברת תקליטים: לקדם את השיר, או לא?"),
]

# The inputs of stage 4: how the screen opens, and the ready example.
# Stage 5 always uses EXAMPLE, whatever was typed in stage 4: the model says hit (50 or more),
# and the two team rules (40 and 70) disagree. After a rebuild, check that this still holds.
START = {"genre": "acoustic", "artist": "לא",
         "minutes": 3.5, "dance": 50, "energy": 50, "acoustic": 50}
EXAMPLE = {"genre": "k-pop", "artist": "לא",
           "minutes": 3.5, "dance": 65, "energy": 75, "acoustic": 20}

STYLE = """
<style>
.stApp { direction: rtl; text-align: right; }
.stApp [data-testid="stHeader"] { display: none; }
.stApp .block-container { padding: 0.5rem 2rem 1.5rem; max-width: 1500px; }
[data-testid="stVegaLiteChart"], [data-testid="stSlider"] [data-baseweb="slider"] { direction: ltr; }
[data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"] { text-align: right; }
[data-testid="stCaptionContainer"] { margin-top: -0.9rem; }
.stTabs [data-testid="stTab"] p { font-size: clamp(.75rem, 1.17vw, 1.1rem); font-weight: 600; }
[data-testid="stWidgetLabel"] p, [data-testid="stCaptionContainer"] p { font-size: 1rem; }
[data-testid="stRadio"] [role="radiogroup"] p { font-size: 1.15rem; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: #444; opacity: 1; }
.ends { display: flex; justify-content: space-between; }
.level { display: inline-block; background: #191919; color: white; border-radius: 6px;
         padding: 2px 14px; font-size: 1.2rem; font-weight: 700; margin-left: 10px; }
.question { font-size: 1.2rem; color: #444; }
.example { font-size: 1.6rem; font-weight: 700; line-height: 1.3; margin: 4px 0 8px; }
.huge { font-size: 2.9rem; font-weight: 800; line-height: 1.1; }
.big { font-size: 1.2rem; line-height: 1.45; }
.note { font-size: 1rem; color: #555; line-height: 1.5; }
table.t { border-collapse: collapse; width: 100%; font-size: 1.1rem; }
table.t th, table.t td { text-align: right; padding: 7px 10px; border-bottom: 1px solid #ddd; }
table.t th { color: #555; font-weight: 600; }
table.t tr.chosen td { background: #e3effc; font-weight: 700; }
table.t.small { font-size: .85rem; }
table.t.small td, table.t.small th { padding: 3px 8px; }
table.t.small td:nth-last-child(-n+2), table.t.small th { white-space: nowrap; }
.card { border: 2px solid #ddd; border-radius: 12px; padding: 12px 18px; margin-bottom: 8px; }
.card.yes { border-color: #257de0; background: #f1f7fe; }
.hundred { display: grid; grid-template-columns: repeat(10, 1fr); gap: 5px; width: 330px; }
.hundred div { aspect-ratio: 1; border-radius: 4px; background: #d5d8dc; }
.hundred div.hit { background: #257de0; }
</style>
"""


@st.cache_resource
def load_model():
    return joblib.load("models/hit_model.joblib")


@st.cache_data
def load_results():
    with open("models/results.json", encoding="utf-8") as file:
        return json.load(file)


def html(text):
    st.markdown(text, unsafe_allow_html=True)


def table(header, rows, chosen=None, small=False):
    """An HTML table, because the built-in one does not read right to left."""
    head = "".join(f"<th>{escape(str(cell))}</th>" for cell in header)
    body = ""
    for number, row in enumerate(rows):
        mark = ' class="chosen"' if number == chosen else ""
        cells = "".join(f"<td><bdi>{escape(str(cell))}</bdi></td>" for cell in row)
        body += f"<tr{mark}>{cells}</tr>"
    size = " small" if small else ""
    html(f'<table class="t{size}"><tr>{head}</tr>{body}</table>')


def stage_header(stage):
    _, _, level, question, example = stage
    html(f'<span class="level">{level}</span><span class="question">{question}</span>'
         f'<div class="example">{example}</div>')


def bars(data, height, number_format=".0f"):
    """Horizontal bars: hits in every 100 songs. Same scale in all charts of the tab."""
    base = alt.Chart(data).encode(
        y=alt.Y("name:N", sort=None, title=None, scale=alt.Scale(paddingInner=0.2, paddingOuter=0.5),
                axis=alt.Axis(labelFontSize=15, labelLimit=220, labelOverlap=False, ticks=False, domain=False)),
        x=alt.X("percent:Q", title="Hits per 100 songs", scale=alt.Scale(domain=[0, 55]),
                axis=alt.Axis(labelFontSize=14, titleFontSize=15, grid=False, tickCount=5)),
        tooltip=[alt.Tooltip("name:N", title="Group"),
                 alt.Tooltip("percent:Q", title="Hits per 100", format=".1f")],
    )
    shapes = base.mark_bar(color=BLUE, cornerRadiusEnd=4, size=min(24, height / len(data) * 0.55))
    labels = base.mark_text(align="left", dx=5, fontSize=17, color="#191919").encode(
        text=alt.Text("percent:Q", format=number_format))
    st.altair_chart((shapes + labels).properties(height=height), width="stretch")


def verdict(high, low):
    """The words under a picture come from the numbers: how far apart are the groups?"""
    if low == 0 or high / low >= 5:
        return "יש כאן סיגנל חזק."
    if high / low >= 1.5:
        return "יש כאן סיגנל, אבל חלש."
    return "כמעט אין כאן סיגנל."


def slider_ends(high, low):
    """The help line under a slider. 100 is at the right end and 0 at the left, so the words are too."""
    st.caption(f'<span class="ends"><span>100: {high}</span><span>0: {low}</span></span>', unsafe_allow_html=True)


def score_song(song):
    """The song as one row: what the user chose, and a typical value for the rest."""
    row = dict(results["typical"])
    row["track_genre"] = song["genre"]
    row["artist_had_hit"] = 1 if song["artist"] == "כן" else 0
    row["duration_ms"] = song["minutes"] * 60 * 1000
    row["danceability"] = song["dance"] / 100
    row["energy"] = song["energy"] / 100
    row["acousticness"] = song["acoustic"] / 100
    exact = model.predict_proba(pd.DataFrame([row])[results["inputs"]])[0, 1] * 100
    return int(exact)  # round down, so the number on the screen always fits the answer


def answer_words(score):
    return "להיט" if score >= results["model_cutoff"] else "לא להיט"


def artist_words(song):
    return "לאמן כבר היה להיט" if song["artist"] == "כן" else "לאמן עוד לא היה להיט"


def sign_words(percent, average):
    """Does this sign speak for a hit or against it, next to all the songs together?"""
    if round(percent) == round(average):
        return "כמו הממוצע"
    return "סימן בעד" if percent > average else "סימן נגד"


def count_hits(percent):
    return "להיט אחד" if round(percent) == 1 else f"{percent:.0f} להיטים"


def fill_example():
    for key, value in EXAMPLE.items():
        st.session_state[key] = value


# ------------------------------------------------------------------- page
st.set_page_config(page_title="מנתונים למוצר: האם השיר יהיה להיט?", layout="wide")
html(STYLE)
results = load_results()
model = load_model()
for key, value in START.items():
    st.session_state.setdefault(key, value)

tabs = st.tabs([f"{number}. {name}" for number, name, *_ in STAGES])


# ---------------------------------------------------------------- stage 1
with tabs[0]:
    stage_header(STAGES[0])
    cleaning = results["cleaning"]
    picture, numbers = st.columns([2, 3], gap="large")

    with picture:
        hits_in_100 = round(cleaning["hit_percent"])
        squares = "".join(f'<div class="{"hit" if i < hits_in_100 else ""}"></div>' for i in range(100))
        html(f'<div class="huge">{cleaning["hits"]:,} להיטים</div>'
             f'<div class="big">מתוך {cleaning["songs"]:,} שירים. בערך {hits_in_100} מכל 100:</div>'
             f'<div class="hundred" style="margin-top:12px">{squares}</div>')

    with numbers:
        first_row = cleaning["example_row"]
        html(f'<div class="big"><b>אחרי הניקוי, כל שורה היא שיר, לפי המזהה שלו (track_id).</b> להיט: פופולריות '
             f'{results["hit_popularity"]} ומעלה, מתוך 100.</div>')
        table(["שיר", "אמן", "ז'אנר", "פופולריות", "להיט?"],
              [[first_row["track_name"], first_row["artists"], first_row["track_genre"], first_row["popularity"],
                "כן" if first_row["hit"] else "לא"]])
        html('<div class="big" style="margin-top:22px"><b>ניקינו את הקובץ:</b></div>')
        table(["מה עשינו", "ירדו", "נשארו"],
              [[s["step"], f'{s["removed"]:,}' if s["removed"] else "", f'{s["left"]:,}']
               for s in cleaning["steps"]],
              chosen=len(cleaning["steps"]) - 1)


# ---------------------------------------------------------------- stage 2
with tabs[1]:
    stage_header(STAGES[1])
    signal = results["signal"]
    genre_column, artist_column, sound_column = st.columns(3, gap="large")

    with genre_column:
        genres = [{"name": name, "percent": g["percent"]} for name, g in signal["genres"].items()]
        no_hits = sum(g["hits"] == 0 for g in signal["genres"].values())
        html('<div class="big"><b>הז\'אנר</b>: 6 הגבוהים, ו-6 בלי אף להיט</div>')
        bars(pd.DataFrame(genres[:6] + genres[-6:]), height=290)
        html(f'<div class="big"><b>מה רואים כאן:</b> בז\'אנר {genres[0]["name"]} יש '
             f'{genres[0]["percent"]:.0f} להיטים בכל 100 שירים. ב-{no_hits} ז\'אנרים אין אף להיט. '
             f'<b>{verdict(genres[0]["percent"], genres[-1]["percent"])}</b></div>')

    with artist_column:
        html('<div class="big"><b>האמן</b>: כבר היה לו להיט אחר?</div>')
        yes, no = signal["artist"]["yes"], signal["artist"]["no"]
        bars(pd.DataFrame([{"name": "had a hit", "percent": yes},
                           {"name": "no hit yet", "percent": no}]), height=290)
        html(f'<div class="big"><b>מה רואים כאן:</b> אם לאמן כבר היה להיט, '
             f'{yes:.0f} מכל 100 שירים הם להיטים. אם לא היה: {no:.0f} מכל 100. '
             f'<b>{verdict(yes, no)}</b></div>')

    with sound_column:
        html('<div class="big"><b>הצליל</b>: כמה קל לרקוד לשיר?</div>')
        dance = signal["danceability"]
        bars(pd.DataFrame([{"name": name, "percent": value} for name, value in dance.items()]),
             height=290, number_format=".1f")
        html(f'<div class="big"><b>מה רואים כאן:</b> בשירים שהכי קשה לרקוד להם יש {dance["hardest"]:.0f} להיטים '
             f'בכל 100 שירים. באלה שהכי קל לרקוד להם: {dance["easiest"]:.0f} מכל 100. '
             f'<b>{verdict(max(dance.values()), min(dance.values()))}</b></div>')

    html(f'<div class="note" style="margin-top:14px">כל המספרים כאן הם מנתוני האימון (train) בלבד. '
         f'בכולם יחד: {signal["train_percent"]} להיטים בכל 100 שירים.</div>')


# ---------------------------------------------------------------- stage 3
with tabs[2]:
    stage_header(STAGES[2])
    comparison, split = results["comparison"], results["split"]
    names = [row["name"] for row in comparison["rows"]]
    chosen = names.index(comparison["chosen"])
    table([f"נתוני הבדיקה (test): {split['test']:,} שירים", f"פספוסים, מתוך {split['test_hits']:,} להיטים",
           "התראות שווא", f"צדק, מתוך {split['test']:,}"],
          [[("✔ בחרנו: " if number == chosen else "") + row["name"],
            f'{row["misses"]:,}', f'{row["false_alarms"]:,}', f'{row["right"]:,}']
           for number, row in enumerate(comparison["rows"])],
          chosen=chosen)
    why = "<br>".join(comparison["reason"])
    html(f'<div class="big" style="margin-top:14px"><b>למה?</b> {why}</div>')
    best = comparison["rows"][chosen]
    said_hit = best["caught"] + best["false_alarms"]
    html(f'<div class="big" style="margin:10px 0 14px"><b>שימו לב:</b> המודל שבחרנו אמר «להיט» על {said_hit:,} שירים, '
         f'וצדק ב-{best["caught"]:,} מהם: בערך 1 מכל {round(said_hit / best["caught"])}.</div>')

    # Closed, so the comparison stays the one thing on the screen.
    with st.expander("30 שירים מהבדיקה, אחד אחד"):
        sample_false_alarms = sum(s["said_hit"] and not s["was_hit"] for s in results["sample"])
        html(f'<div class="big">החלטנו מראש: 15 להיטים ו-15 שלא, כי להיטים הם נדירים. הקוד בחר אותם בהגרלה.<br>'
             f'זו רק הצצה. התראות שווא כאן: {sample_false_alarms}. בכל הבדיקה: {best["false_alarms"]:,}. '
             f'לכן את המספרים לוקחים מהטבלה למעלה.<br><br></div>')
        for column, was_hit, title in zip(st.columns(2, gap="large"), (True, False), ("היו להיטים", "לא היו להיטים")):
            with column:
                songs = [s for s in results["sample"] if s["was_hit"] == was_hit]
                right = sum(s["said_hit"] == s["was_hit"] for s in songs)
                wrong_word = "✘ פספוס" if was_hit else "✘ התראת שווא"
                html(f'<div class="big"><b>{title}</b>: המודל צדק ב-{right} מתוך {len(songs)}</div>')
                table(["שיר", "אמן", "לאמן כבר היה להיט?", "המודל אמר", "צדק?"],
                      [[s["track_name"], s["artists"].replace(";", ", "),
                        "כן" if s["artist_had_hit"] else "לא",
                        "להיט" if s["said_hit"] else "לא להיט",
                        "✔ צדק" if s["said_hit"] == s["was_hit"] else wrong_word] for s in songs],
                      small=True)

        # Where is the model wrong? The artist sign of stage 2, in the four groups of the whole test.
        errors = results["errors"]
        missed_here = [s for s in results["sample"] if s["was_hit"] and not s["said_hit"]]
        no_hit_here = sum(not s["artist_had_hit"] for s in missed_here)
        here = (f' בטבלה למעלה יש {len(missed_here)} פספוסים. ב-{no_hit_here} מהם, לאמן עוד לא היה להיט אחר.'
                if missed_here else "")
        html(f'<div class="big" style="margin-top:22px"><b>במה שונים השירים שהמודל טעה בהם?</b>{here} '
             f'וכך זה בכל הבדיקה:</div>')
        table(["מה קרה, ומה המודל אמר", "שירים", "לאמן כבר היה להיט אחר"],
              [[name, f'{errors[key]["songs"]:,}', f'{errors[key]["artist_percent"]} מכל 100']
               for key, name in (("caught", "להיט, והמודל אמר «להיט»"),
                                 ("missed", "להיט, והמודל אמר «לא להיט»: פספוס"),
                                 ("false_alarms", "לא להיט, והמודל אמר «להיט»: התראת שווא"),
                                 ("right_no", "לא להיט, והמודל אמר «לא להיט»"))])
        alarms = errors["false_alarms"]
        hit_from = results["hit_popularity"]
        html(f'<div class="big" style="margin-top:14px"><b>מה רואים כאן:</b> הלהיטים שהמודל פספס דומים לשירים '
             f'שלא היו להיטים: אמן שעוד לא היה לו להיט. התראות השווא דומות ללהיטים: אמן שכבר היה לו להיט, '
             f'ושיר שלא הצליח הפעם.<br>'
             f'{alarms["almost_hits"]:,} מתוך {alarms["songs"]:,} התראות השווא היו קרובות: פופולריות '
             f'{hit_from - 10} עד {hit_from - 1}, ולהיט מתחיל ב-{hit_from}.</div>')


# ---------------------------------------------------------------- stage 4
with tabs[3]:
    stage_header(STAGES[3])
    headline, example_button = st.columns([4, 1])
    with headline:
        html('<div class="big"><b>בודק הלהיטים.</b> לחברת תקליטים שקיבלה שיר חדש, ורוצה לדעת אם הוא יהיה להיט.</div>')
    with example_button:
        st.button("מלאו שיר לדוגמה", on_click=fill_example, key="example_4", type="primary")
    first, second, answer_column = st.columns([3, 3, 4], gap="large")

    with first:
        st.selectbox("ז'אנר", sorted(results["signal"]["genres"]), key="genre")
        st.caption("סוג המוזיקה. אפשר להקליד כדי לחפש.")
        st.radio("לאמן כבר היה להיט?", ["כן", "לא"], key="artist", horizontal=True)
        st.caption("אם יש כמה אמנים בשיר: מספיק אחד מהם.")
        st.slider("אורך השיר, בדקות", 1.0, 10.0, step=0.5, format="%.1f", key="minutes")
        st.caption(f'{results["percent_2_to_5_minutes"]} מכל 100 שירים: בין 2 ל-5 דקות.')
    with second:
        st.slider("כמה קל לרקוד לשיר?", 0, 100, key="dance")
        slider_ends("קל מאוד", "קשה לרקוד")
        st.slider("כמה אנרגיה יש בשיר?", 0, 100, key="energy")
        slider_ends("חזק ומהיר", "שקט ורגוע")
        st.slider("כמה השיר אקוסטי?", 0, 100, key="acoustic")
        slider_ends("גיטרה או פסנתר", "כלים חשמליים")

    song = {key: st.session_state[key] for key in START}
    score = score_song(song)
    is_hit = score >= results["model_cutoff"]

    with answer_column:
        average = results["signal"]["train_percent"]
        genre_percent = results["signal"]["genres"][song["genre"]]["percent"]
        artist_percent = results["signal"]["artist"]["yes" if song["artist"] == "כן" else "no"]
        html(f'<div class="card{" yes" if is_hit else ""}"><div class="big">המודל עונה:</div>'
             f'<div class="huge">{answer_words(score)}</div>'
             f'<div class="big">ציון {score} מתוך 100. מ-{results["model_cutoff"]} ומעלה: להיט.</div></div>')
        html(f'<div class="big"><b>למה?</b> בז\'אנר <bdi>{escape(song["genre"])}</bdi> יש {count_hits(genre_percent)} '
             f'בכל 100 שירים, מול {average:.0f} בממוצע: <b>{sign_words(genre_percent, average)}</b>.<br>'
             f'{artist_words(song)}: <b>{sign_words(artist_percent, average)}</b>.<br>'
             f'המודל שוקל את שניהם, יחד עם הצליל.</div>')
        html(f'<div class="note" style="margin-top:12px">ציון {score} הוא לא {score}% סיכוי. '
             'את מה שלא שאלנו, השלמנו לפי שיר רגיל.</div>')


# ---------------------------------------------------------------- stage 5
with tabs[4]:
    stage_header(STAGES[4])
    # Always the ready example, so the headline is true and the two users get different actions.
    example_score = score_song(EXAMPLE)
    rules = {team_rule["user"]: team_rule for team_rule in results["team_rules"]}
    song_column, user_column, action_column = st.columns([3, 3, 4], gap="large")

    with song_column:
        html(f'<div class="big"><b>השיר:</b> <bdi>{escape(EXAMPLE["genre"])}</bdi>, {artist_words(EXAMPLE)}.</div>')
        html(f'<div class="card yes" style="margin-top:10px"><div class="big">המודל עונה:</div>'
             f'<div class="huge">{answer_words(example_score)}</div>'
             f'<div class="big">ציון {example_score} מתוך 100</div></div>')

    with user_column:
        user = st.radio("מי משתמש באפליקציה?", list(rules), key="user")
        team_rule = rules[user]
        html(f'<div class="big" style="margin-top:10px"><b>הכלל שלה:</b> '
             f'מקדמים שיר מציון {team_rule["cutoff"]} ומעלה.</div>')

    with action_column:
        promote = example_score >= team_rule["cutoff"]
        action = "לקדם את השיר" if promote else "לא לקדם"
        fits = "עובר את" if promote else "לא מגיע ל-"
        space = " " if promote else ""
        html(f'<div class="card{" yes" if promote else ""}"><div class="big">ההמלצה למשתמש:</div>'
             f'<div class="huge">{action}</div>'
             f'<div class="big">ציון {example_score} {fits}{space}{team_rule["cutoff"]}.</div></div>')
        html(f'<div class="note" style="margin-top:12px">לפי הכלל הזה, על שירי הבדיקה: '
             f'<b>{team_rule["missed"]:,}</b> להיטים לא היו מקודמים, '
             f'ו-<b>{team_rule["for_nothing"]:,}</b> שירים היו מקודמים לשווא.</div>')
