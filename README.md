# מנתונים למוצר, בחמישה שלבים: האם השיר יהיה להיט?

אפליקציה לדוגמה מקורס ההעשרה באריאל, מפגש 11 (30.12.2026). היא עוברת את כל הדרך על קובץ שירים מספוטיפיי, מהנתונים ועד המלצה למשתמש.

האפליקציה באוויר: https://songs-hit-demo.streamlit.app

זו דוגמה ללמד את השלבים, לא פרויקט לקורס.

## חמשת הטאבים

1. מכירים את הנתונים: כמה שירים יש, כמה מהם להיטים, ומה ניקינו.
2. מחפשים סיגנל: הז'אנר, האמן והצליל, מול אחוז הלהיטים.
3. בוחרים מודל, ובודקים אותו: רף, כלל פשוט ושלושה מודלים על שירים ששמנו בצד. בסוף: במה שונים השירים שהמודל טעה בהם.
4. מכניסים קלט חדש, והמודל עונה.
5. מחליטים מה המשתמש עושה עם התשובה: אותה תשובה של המודל, והמלצה אחרת לכל משתמש.

## מה יש כאן

- האפליקציה: [app.py](app.py). היא לא מאמנת מודל. היא רק קוראת שני קבצים מוכנים מהתיקייה `models`: המודל השמור, וכל המספרים שעל המסך.
- הקוד שיוצר את שני הקבצים, צעד אחרי צעד: [build_model.py](build_model.py).
- הנתונים: הקובץ `data/spotify_tracks.csv`, ‏114,000 שורות מ-114 ז'אנרים.

## איך מפעילים

```bash
# Setup (one time)
python3 -m venv venv_songs-hit-demo
source venv_songs-hit-demo/bin/activate
pip install -r requirements.txt

# Run the app
source venv_songs-hit-demo/bin/activate
streamlit run app.py

# Rebuild the saved model and every number on the screen (about 15 seconds)
python build_model.py
```

הגרסאות בקובץ `requirements.txt` מדויקות, על פייתון 3.14. המודל השמור נטען רק עם אותה גרסה של scikit-learn.

## מקור הנתונים

המאגר Spotify Tracks Dataset מאתר Hugging Face, ברישיון BSD. הקישור: https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset
