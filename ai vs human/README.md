# AI vs Human Text Detection System

## Objective
Classify whether a given text is Human-written or AI-generated.

## Dataset
- Source: AI vs Human Dataset (local CSV file)
- Samples: 5000
- Columns:
  - text_content
  - label

## Preprocessing
- Lowercasing
- Removing punctuation

## Models Used
- Logistic Regression
- Naive Bayes

## Evaluation
- Accuracy Score
- Classification Report

## Decision Layer
Based on confidence score:

- ≥ 0.80 → Acceptable
- 0.60 – 0.79 → Needs Review
- < 0.60 → Likely AI / Uncertain

## How to Run
```bash
python main.py