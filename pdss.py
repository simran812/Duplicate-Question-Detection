import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import numpy as np
import matplotlib.pyplot as plt
from nltk.corpus import wordnet as wn

# Load dataset
data = pd.read_csv("questions.csv")

# Check the first few rows to inspect the structure
print(data.head())

# Select the first 100-200 rows from the dataset
data = data.iloc[:200]  # You can change this to 100 for the first 100 rows

# Remove rows with NaN values in 'question1' or 'question2'
data = data.dropna(subset=['question1', 'question2'])

# Preprocess dataset
# Extract the 'question1', 'question2', and 'is_duplicate' columns
sentence1 = data['question1'].tolist()
sentence2 = data['question2'].tolist()
labels = data['is_duplicate'].tolist()  # This is the target label (0 or 1)

# Feature extraction using TF-IDF
vectorizer = TfidfVectorizer()
tfidf_matrix1 = vectorizer.fit_transform(sentence1)
tfidf_matrix2 = vectorizer.transform(sentence2)

# Compute feature vectors for similarity (absolute difference between the TF-IDF vectors)
features = np.abs(tfidf_matrix1 - tfidf_matrix2)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42)

# WordNet-based semantic similarity function
def semantic_similarity(sentence1, sentence2):
    words1 = sentence1.split()
    words2 = sentence2.split()
    similarities = []
    for word1 in words1:
        synsets1 = wn.synsets(word1)
        for word2 in words2:
            synsets2 = wn.synsets(word2)
            if synsets1 and synsets2:
                similarity = max((wn.wup_similarity(s1, s2) or 0) for s1 in synsets1 for s2 in synsets2)
                similarities.append(similarity)
    return np.mean(similarities) if similarities else 0

# Compute semantic similarity for both training and test data
semantic_train_scores = [semantic_similarity(s1, s2) for s1, s2 in zip(sentence1[:len(y_train)], sentence2[:len(y_train)])]
semantic_test_scores = [semantic_similarity(s1, s2) for s1, s2 in zip(sentence1[len(y_train):], sentence2[len(y_train):])]

# Combine semantic similarity with TF-IDF features for both training and test data
X_train_combined = np.hstack([X_train.toarray(), np.array(semantic_train_scores).reshape(-1, 1)])
X_test_combined = np.hstack([X_test.toarray(), np.array(semantic_test_scores).reshape(-1, 1)])

# Define and train models

# 1. TF-IDF Only Model (SVM)
model_tfidf = SVC(kernel="linear")
model_tfidf.fit(X_train, y_train)
y_pred_tfidf = model_tfidf.predict(X_test)
accuracy_tfidf = accuracy_score(y_test, y_pred_tfidf)

# 2. Combined Model (TF-IDF + Semantic Similarity, SVM)
model_combined = SVC(kernel="linear")
model_combined.fit(X_train_combined, y_train)
y_pred_combined = model_combined.predict(X_test_combined)
accuracy_combined = accuracy_score(y_test, y_pred_combined)

# 3. SVM Only Model (without TF-IDF and semantic similarity)
model_svm = SVC(kernel="linear")
model_svm.fit(X_train_combined, y_train)  # Using combined features for SVM model
y_pred_svm = model_svm.predict(X_test_combined)
accuracy_svm = accuracy_score(y_test, y_pred_svm)

# 4. Logistic Regression Model
model_lr = LogisticRegression(max_iter=1000)
model_lr.fit(X_train_combined, y_train)
y_pred_lr = model_lr.predict(X_test_combined)
accuracy_lr = accuracy_score(y_test, y_pred_lr)

# 5. Random Forest Model
model_rf = RandomForestClassifier(n_estimators=100)
model_rf.fit(X_train_combined, y_train)
y_pred_rf = model_rf.predict(X_test_combined)
accuracy_rf = accuracy_score(y_test, y_pred_rf)

# Printing results
print(f"TF-IDF Only Model Accuracy (SVM): {accuracy_tfidf}")
print(f"Combined Model Accuracy (SVM): {accuracy_combined}")
print(f"SVM Only Model Accuracy: {accuracy_svm}")
print(f"Logistic Regression Model Accuracy: {accuracy_lr}")
print(f"Random Forest Model Accuracy: {accuracy_rf}")

# Plotting the comparison of all models using a line graph
categories_comparison = ['TF-IDF Only', 'Combined Model', 'SVM Only', 'Logistic Regression', 'Random Forest']
accuracy_values_comparison = [accuracy_tfidf, accuracy_combined, accuracy_svm, accuracy_lr, accuracy_rf]

plt.figure(figsize=(8, 6))
plt.plot(categories_comparison, accuracy_values_comparison, marker='o', linestyle='-', color='b', label='Accuracy Comparison')
plt.xlabel('Model')
plt.ylabel('Accuracy')
plt.title('Comparison of Model Accuracy for Paraphrase Detection')
plt.ylim([0, 1])
plt.grid(True)
plt.legend()
plt.show()

# Plotting Predicted vs Actual for the Combined Model (Line Graph)
plt.figure(figsize=(8, 6))
plt.plot(range(len(y_test)), y_test, label='Actual', color='blue', alpha=0.7)
plt.plot(range(len(y_pred_combined)), y_pred_combined, label='Predicted', color='red', alpha=0.7)
plt.title('Predicted vs Actual for Combined Model')
plt.xlabel('Test Data Index')
plt.ylabel('Label (0 or 1)')
plt.legend(loc='upper left')
plt.grid(True)
plt.show()

# Plotting Predicted vs Actual for TF-IDF Only Model (Line Graph)
plt.figure(figsize=(8, 6))
plt.plot(range(len(y_test)), y_test, label='Actual', color='blue', alpha=0.7)
plt.plot(range(len(y_pred_tfidf)), y_pred_tfidf, label='Predicted', color='red', alpha=0.7)
plt.title('Predicted vs Actual for TF-IDF Only Model')
plt.xlabel('Test Data Index')
plt.ylabel('Label (0 or 1)')
plt.legend(loc='upper left')
plt.grid(True)
plt.show()

