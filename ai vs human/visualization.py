import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import pandas as pd
import string

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# 1. Load Dataset
# -----------------------------
df = pd.read_csv("ai_vs_human_dataset_5000.csv", sep='\t', engine='python')
df.columns = df.columns.str.strip()

# Reduce size (avoid memory issue)
df = df.sample(n=2000, random_state=42)

print("✅ Dataset Loaded Successfully!")
print("Columns:", df.columns)

# -----------------------------
# 2. Preprocessing
# -----------------------------
def preprocess_text(text):
    text = str(text).lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

df['clean_text'] = df['text_content'].apply(preprocess_text)

# -----------------------------
# 3. Label Fix
# -----------------------------
df['label'] = df['label'].astype(str).str.strip().str.lower()

df['label'] = df['label'].map({
    'human': 0,
    'ai': 1,
    'ai-generated': 1,
    'ai_generated': 1
})

df = df.dropna(subset=['label'])

print("\n📊 Label Distribution:")
print(df['label'].value_counts())

# -----------------------------
# 4. TEXT LENGTH FEATURE
# -----------------------------
df['text_length'] = df['text_content'].apply(lambda x: len(str(x).split()))

print("\n📝 Sample Text Lengths:")
print(df[['text_content', 'text_length']].head())

# -----------------------------
# 5. LABEL DISTRIBUTION GRAPH
# -----------------------------
plt.figure(figsize=(6,4))
sns.countplot(x='label', data=df)

plt.title("AI vs Human Distribution")
plt.xlabel("Label (0 = Human, 1 = AI)")
plt.ylabel("Count")

plt.tight_layout()
plt.savefig("label_distribution.png")
plt.close()

# -----------------------------
# 6. TEXT LENGTH HISTOGRAM
# -----------------------------
plt.figure(figsize=(8,5))
sns.histplot(df['text_length'], bins=50, kde=True)

plt.title("Text Length Distribution")
plt.xlabel("Number of Words")
plt.ylabel("Frequency")

plt.tight_layout()
plt.savefig("text_length_distribution.png")
plt.close()

# -----------------------------
# 7. TEXT LENGTH vs LABEL
# -----------------------------
avg_length = df.groupby('label')['text_length'].mean()

plt.figure(figsize=(6,4))
avg_length.plot(kind='bar')

plt.title("Average Text Length (AI vs Human)")
plt.xlabel("Label (0 = Human, 1 = AI)")
plt.ylabel("Average Words")

plt.tight_layout()
plt.savefig("avg_text_length.png")
plt.close()

# -----------------------------
# 8. BOXPLOT
# -----------------------------
plt.figure(figsize=(8,5))
sns.boxplot(x='label', y='text_length', data=df)

plt.title("AI vs Human Text Length Comparison")
plt.xlabel("Label")
plt.ylabel("Text Length")

plt.tight_layout()
plt.savefig("boxplot.png")
plt.close()

# -----------------------------
# 9. TRAIN TEST SPLIT
# -----------------------------
from sklearn.model_selection import train_test_split

X = df['clean_text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# 10. TF-IDF VECTORIZATION
# -----------------------------
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(
    stop_words='english',
    max_features=5000
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print("\n✅ TF-IDF Vectorization Done")

# -----------------------------
# 11. LOGISTIC REGRESSION
# -----------------------------
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train_vec, y_train)

log_preds = log_model.predict(X_test_vec)

print("\n📈 Logistic Regression Results")
print("Accuracy:", accuracy_score(y_test, log_preds))
print(classification_report(y_test, log_preds))

# -----------------------------
# 12. MULTINOMIAL NAIVE BAYES
# -----------------------------
from sklearn.naive_bayes import MultinomialNB

nb_model = MultinomialNB()
nb_model.fit(X_train_vec, y_train)

nb_preds = nb_model.predict(X_test_vec)

print("\n📈 Multinomial Naive Bayes Results")
print("Accuracy:", accuracy_score(y_test, nb_preds))
print(classification_report(y_test, nb_preds))

# -----------------------------
# 13. MODEL COMPARISON GRAPH
# -----------------------------
models = ['Logistic Regression', 'Multinomial NB']
scores = [
    accuracy_score(y_test, log_preds),
    accuracy_score(y_test, nb_preds)
]

plt.figure(figsize=(6,4))
plt.bar(models, scores)

plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")

plt.tight_layout()
plt.savefig("model_comparison.png")
plt.close()

# -----------------------------
# DONE
# -----------------------------
print("\n✅ Graphs generated successfully!")
print("Saved files:")
print(" - label_distribution.png")
print(" - text_length_distribution.png")
print(" - avg_text_length.png")
print(" - boxplot.png")
print(" - model_comparison.png")