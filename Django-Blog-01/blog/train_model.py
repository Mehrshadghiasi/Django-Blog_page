
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

stop_words_persian = [
    'از', 'به', 'با', 'در', 'برای', 'که', 'و', 'یا', 'تا'
]
stop_words_english = [
    'the', 'is', 'are', 'and', 'or', 'in', 'on', 'to', 'for', 'of'
]
stop_words1 = stop_words_persian + stop_words_english


print("dataset is uploading.")


BASE_DIR = os.path.dirname(__file__)
dataset_path = os.path.join(BASE_DIR, "dataset_test2_ok.csv")
model_path = os.path.join(BASE_DIR, "comment_filter_model.joblib")

#  یکی از چالش ها
df = pd.read_csv(dataset_path, encoding="utf-8-sig")


print(f"the number of records : {len(df)}")

#  X, y >> features, values
X = df["text"]
y = df["label"]


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=9)

print(" در حال آموزش مدل")

# ساخت pipeline

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2),  stop_words=stop_words1, max_features=5000)),
    ("clf", MultinomialNB())
    # alpha = 0.1
])
# ,  stop_words=stop_words1
# آموزش مدل

pipeline.fit(X_train, y_train)

# تست مدل
y_pred = pipeline.predict(X_test)
print("دقت مدل:", accuracy_score(y_test, y_pred))
print("گزارش جزئیات:\n", classification_report(y_test, y_pred))

# ذخیره مدل
os.makedirs(os.path.dirname(model_path), exist_ok=True)
joblib.dump(pipeline, model_path)

print(" مدل آموزش داده شد و در فایل comment_filter_model.joblib ذخیره شد.")