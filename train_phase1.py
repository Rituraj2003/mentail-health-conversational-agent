import os
import re
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("="*60)
print("PHASE 1: RIGOROUS DATA PIPELINE & CALIBRATED MODEL TRAINING")
print("="*60)

# 1. Download stopwords
nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))
NEGATIONS = {'not', 'no', 'never', 'none', 'nobody', 'nothing', 'neither', 'nor'}

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    words = [w for w in words if w not in stop_words or w in NEGATIONS]
    return " ".join(words)

# 2. Load Dataset
data_path = "/Users/riturajmishra/Documents/Year2/Sem4/nlp/Project/MHCA/MHCA/Combined_data.csv"
print(f"\n[1/7] Loading dataset from: {data_path}")
df = pd.read_csv(data_path)

if 'statement' in df.columns and 'status' in df.columns:
    df = df[['statement', 'status']].dropna()
    df.columns = ['text', 'label']
else:
    df = df.iloc[:, [1, 2]].dropna()
    df.columns = ['text', 'label']

print(f"Total valid samples: {len(df):,}")
print("\nRaw Class Distribution:")
print(df['label'].value_counts())

# 3. Clean Text
print("\n[2/7] Preprocessing text with negation preservation...")
df['clean_text'] = df['text'].apply(clean_text)

# 4. Train-Test Split (BEFORE any resampling/rebalancing to prevent Data Leakage)
print("\n[3/7] Splitting train (80%) and test (20%) with stratification...")
X = df['clean_text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train samples: {len(X_train):,} | Test samples: {len(X_test):,}")

# 5. Feature Extraction (TF-IDF 15,000 features, bigrams, sublinear TF)
print("\n[4/7] Fitting sublinear TF-IDF vectorizer (max_features=15000, ngram_range=(1,2))...")
vectorizer = TfidfVectorizer(
    max_features=15000,
    ngram_range=(1, 2),
    sublinear_tf=True,
    min_df=2
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)
print(f"TF-IDF feature matrix shape: {X_train_vec.shape}")

# 6. Benchmark Logistic Regression baseline vs LinearSVC
print("\n[5/7] Benchmarking models...")
models = {
    "Logistic Regression (baseline)": LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced'),
    "LinearSVC (balanced)": LinearSVC(C=1.0, max_iter=2000, class_weight='balanced', random_state=42)
}

trained_models = {}
for name, m in models.items():
    print(f"--> Training {name}...")
    m.fit(X_train_vec, y_train)
    preds = m.predict(X_test_vec)
    acc = accuracy_score(y_test, preds)
    trained_models[name] = (acc, m)
    print(f"    Accuracy: {acc*100:.2f}%")

# 7. Platt Scaling Calibration (CalibratedClassifierCV) on LinearSVC
print("\n[6/7] Training Calibrated LinearSVC (Platt Scaling via Sigmoid) for true probabilities...")
# LinearSVC with balanced class weights wrapped in CalibratedClassifierCV
base_svc = LinearSVC(C=1.0, max_iter=2000, class_weight='balanced', random_state=42)
calibrated_svc = CalibratedClassifierCV(estimator=base_svc, cv=3, method='sigmoid')
calibrated_svc.fit(X_train_vec, y_train)

calibrated_preds = calibrated_svc.predict(X_test_vec)
calibrated_acc = accuracy_score(y_test, calibrated_preds)
print(f"Calibrated LinearSVC Test Accuracy: {calibrated_acc*100:.2f}%")

print("\n" + "="*60)
print("CLASSIFICATION REPORT (Calibrated LinearSVC on Unseen Test Data):")
print("="*60)
report = classification_report(y_test, calibrated_preds)
print(report)

# 8. Save Metrics & Visualizations (Confusion Matrix & Error Slices)
print("\n[7/7] Generating Confusion Matrix & Error Analysis artifacts...")
eval_dir = "/Users/riturajmishra/Documents/Year2/Sem4/nlp/Project/MHCA/MHCA/evaluation"
os.makedirs(eval_dir, exist_ok=True)

# Confusion Matrix
labels = sorted(list(df['label'].unique()))
cm = confusion_matrix(y_test, calibrated_preds, labels=labels)
cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

plt.figure(figsize=(9, 7))
sns.heatmap(cm_norm, annot=True, fmt='.2f', xticklabels=labels, yticklabels=labels, cmap='Blues')
plt.title('Normalized Confusion Matrix (Calibrated LinearSVC)', fontsize=14)
plt.ylabel('Ground Truth', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.tight_layout()
cm_path = os.path.join(eval_dir, "confusion_matrix.png")
plt.savefig(cm_path, dpi=200)
plt.close()
print(f"Saved confusion matrix: {cm_path}")

# Length Slicing Analysis
test_df = pd.DataFrame({
    'text': df.loc[X_test.index, 'text'],
    'true_label': y_test,
    'pred_label': calibrated_preds,
    'word_count': df.loc[X_test.index, 'text'].apply(lambda x: len(str(x).split()))
})

short_mask = test_df['word_count'] <= 5
med_mask = (test_df['word_count'] > 5) & (test_df['word_count'] <= 25)
long_mask = test_df['word_count'] > 25

print("\nError Slicing by Input Length:")
print(f"  Short texts (<= 5 words):   Accuracy = {accuracy_score(test_df.loc[short_mask, 'true_label'], test_df.loc[short_mask, 'pred_label'])*100:.2f}% ({short_mask.sum()} samples)")
print(f"  Medium texts (6-25 words):  Accuracy = {accuracy_score(test_df.loc[med_mask, 'true_label'], test_df.loc[med_mask, 'pred_label'])*100:.2f}% ({med_mask.sum()} samples)")
print(f"  Long texts (> 25 words):    Accuracy = {accuracy_score(test_df.loc[long_mask, 'true_label'], test_df.loc[long_mask, 'pred_label'])*100:.2f}% ({long_mask.sum()} samples)")

# Save artifacts to model directory for backend use
target_model_dirs = [
    "/Users/riturajmishra/Documents/Year2/Sem4/nlp/Project/MHCA/MHCA/MHCA/backend/model",
    "/Users/riturajmishra/Documents/Year2/Sem4/nlp/Project/MHCA/MHCA/model"
]

for d in target_model_dirs:
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "model.pkl"), "wb") as f:
        pickle.dump(calibrated_svc, f)
    with open(os.path.join(d, "vectorizer.pkl"), "wb") as f:
        pickle.dump(vectorizer, f)
    print(f"Exported model.pkl & vectorizer.pkl to: {d}")

print("\nPhase 1 Training & Evaluation Successfully Completed!")
