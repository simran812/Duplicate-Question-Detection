import pandas as pd
from nltk.tokenize import word_tokenize
from nltk.corpus import wordnet
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import nltk

# Download necessary NLTK data
nltk.download('punkt')
nltk.download('wordnet')

# Preprocessing text: Tokenizing and converting to lowercase
def preprocess_text(text):
    return word_tokenize(text.lower())

# Calculate WordNet similarity between two words
def calculate_wordnet_similarity(word1, word2):
    syn1 = wordnet.synsets(word1)
    syn2 = wordnet.synsets(word2)
    if syn1 and syn2:
        return syn1[0].wup_similarity(syn2[0]) or 0
    return 0

# Calculate semantic similarity between two texts
def calculate_semantic_similarity(text1, text2):
    words1 = preprocess_text(text1)
    words2 = preprocess_text(text2)
    total_similarity = sum(
        calculate_wordnet_similarity(w1, w2) for w1 in words1 for w2 in words2
    )
    return total_similarity / (len(words1) * len(words2)) if len(words1) and len(words2) else 0

# Calculate TF-IDF similarity between two texts
def calculate_tfidf_similarity(text1, text2, vectorizer):
    tfidf_matrix = vectorizer.transform([text1, text2])
    return cosine_similarity(tfidf_matrix[0], tfidf_matrix[1])[0][0]

# Calculate hybrid similarity score (TF-IDF + WordNet similarity)
def calculate_hybrid_score(text1, text2, vectorizer):
    semantic_score = calculate_semantic_similarity(text1, text2)
    tfidf_score = calculate_tfidf_similarity(text1, text2, vectorizer)
    return 0.5 * semantic_score + 0.5 * tfidf_score

# Load dataset
file_path = r"C:\Users\HP\questions.csv"  # Update with your file path
data = pd.read_csv(file_path)
data = data[['is_duplicate', 'question1', 'question2']].dropna()

# Split dataset into training and testing sets
train_data, test_data = train_test_split(data, test_size=0.2, random_state=42)
test_data = test_data.head(4000) 
# Initialize TF-IDF vectorizer
tfidf_vectorizer = TfidfVectorizer()
all_questions = pd.concat([data['question1'], data['question2']])
tfidf_vectorizer.fit(all_questions)

# Function to predict duplicate or not
def predict_duplicate(question1, question2, vectorizer, threshold=0.3):
    # Exact match check
    if question1 == question2:
        return 1  # Exact match is duplicate
    
    # Calculate hybrid score
    score = calculate_hybrid_score(question1, question2, vectorizer)
    return 1 if score >= threshold else 0  # 1: Duplicate, 0: Not Duplicate

# Evaluate the model on the test set
y_true = []
y_pred = []

for _, row in test_data.iterrows():
    question1 = row['question1']
    question2 = row['question2']
    true_label = row['is_duplicate']
    
    predicted_label = predict_duplicate(question1, question2, tfidf_vectorizer)
    
    y_true.append(true_label)
    y_pred.append(predicted_label)

# Compute evaluation metrics
accuracy = accuracy_score(y_true, y_pred) * 100
precision = precision_score(y_true, y_pred) * 100
recall = recall_score(y_true, y_pred) * 100
f1 = f1_score(y_true, y_pred) * 100
conf_matrix = confusion_matrix(y_true, y_pred)

# Print metrics in percentage form
print("Evaluation Metrics (in %):")
print(f"Accuracy: {accuracy:.2f}%")
print(f"Precision: {precision:.2f}%")
print(f"Recall: {recall:.2f}%")
print(f"F1 Score: {f1:.2f}%")
print("\nConfusion Matrix:")
print(conf_matrix)

# Plot the evaluation metrics
metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
values = [accuracy, precision, recall, f1]

plt.figure(figsize=(8, 6))
plt.bar(metrics, values, color=['blue', 'green', 'orange', 'red'])
plt.xlabel("Metrics")
plt.ylabel("Percentage")
plt.title("Evaluation Metrics")
plt.ylim(0, 100)
for i, value in enumerate(values):
    plt.text(i, value + 1, f"{value:.2f}%", ha='center')
plt.show()
