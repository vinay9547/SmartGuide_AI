from pathlib import Path
import csv
import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

BASE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(BASE / 'data' / 'training_data.csv', encoding='utf-8')))
X = [r['text'] for r in rows]
y = [r['category'] for r in rows]
model = Pipeline([('tfidf', TfidfVectorizer(ngram_range=(1, 2), stop_words='english')), ('classifier', MultinomialNB())])
model.fit(X, y)
(BASE / 'models').mkdir(exist_ok=True)
joblib.dump(model, BASE / 'models' / 'category_model.joblib')
print(f'Trained category classifier using {len(rows)} examples.')
