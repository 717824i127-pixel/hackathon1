from flask import Flask, request, jsonify, render_template
import pandas as pd
import numpy as np
import string

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report


app = Flask(__name__)

# -----------------------------
# 1. Load Dataset
# -----------------------------
df = pd.read_csv("ai_vs_human_dataset_5000.csv", sep='\t', engine='python')

print("Columns:", df.columns)

# -----------------------------
# 2. Clean Column Names (IMPORTANT FIX)
# -----------------------------
df.columns = df.columns.str.strip()

# -----------------------------
# 3. Preprocessing
# -----------------------------
def preprocess_text(text):
    text = str(text).lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

df['clean_text'] = df['text_content'].apply(preprocess_text)

# -----------------------------
# 4. FIX LABELS PROPERLY (VERY IMPORTANT)
# -----------------------------
print("Before Mapping:", df['label'].unique())

# Normalize labels
df['label'] = df['label'].astype(str).str.strip().str.lower()

df['label'] = df['label'].map({
    'human': 0,
    'ai': 1,
    'ai-generated': 1,
    'ai_generated': 1
})

print("After Mapping:", df['label'].unique())

# Drop invalid rows
df = df.dropna(subset=['label'])

print("Label Distribution:\n", df['label'].value_counts())

# -----------------------------
# 5. Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df['clean_text'],
    df['label'],
    test_size=0.2,
    random_state=42,
    stratify=df['label']
)

# -----------------------------
# 6. STRONG Vectorizer
# -----------------------------
vectorizer = TfidfVectorizer(
    max_features=8000,
    ngram_range=(1,2),
    stop_words='english'
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# -----------------------------
# 7. STRONG Model
# -----------------------------
model = LogisticRegression(
    class_weight='balanced',
    max_iter=2000
)

model.fit(X_train_vec, y_train)

# -----------------------------
# 8. Evaluation
# -----------------------------
y_pred = model.predict(X_test_vec)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

accuracy = model.score(X_test_vec, y_test)
print("Accuracy:", accuracy)

# -----------------------------
# 9. Routes
# -----------------------------
@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    text = data['text']

    processed = preprocess_text(text)
    vectorized = vectorizer.transform([processed])

    prediction = model.predict(vectorized)[0]
    prob = np.max(model.predict_proba(vectorized))

    # 🔥 SAFER LABEL LOGIC
    if prediction == 1:
        label = "AI-generated"
    else:
        label = "Human-written"

    # Decision layer
    if prob >= 0.80:
        decision = "✅ Acceptable (High certainty)"
    elif prob >= 0.60:
        decision = "❓ Needs Review"
    else:
        decision = "⚠ Likely AI-generated / Uncertain"

    return jsonify({
        "prediction": label,
        "confidence": round(float(prob), 2),
        "decision": decision
    })

# -----------------------------
# Run
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)