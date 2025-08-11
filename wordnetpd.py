import pandas as pd
from nltk.tokenize import word_tokenize
from nltk.corpus import wordnet
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import nltk
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# Download NLTK resources
nltk.download('punkt')
nltk.download('wordnet')

# Preprocessing Function
def preprocess_text(text):
    return word_tokenize(text.lower())

# WordNet Similarity Calculation
def calculate_wordnet_similarity(word1, word2):
    syn1 = wordnet.synsets(word1)
    syn2 = wordnet.synsets(word2)
    if syn1 and syn2:
        return syn1[0].wup_similarity(syn2[0]) or 0
    return 0

def calculate_semantic_similarity(text1, text2):
    words1 = preprocess_text(text1)
    words2 = preprocess_text(text2)
    total_similarity = sum(
        calculate_wordnet_similarity(w1, w2) for w1 in words1 for w2 in words2
    )
    return total_similarity / (len(words1) * len(words2)) if len(words1) and len(words2) else 0
# Load the dataset from your provided path
file_path = r"C:\Users\HP\questions.csv"
data = pd.read_csv(file_path) 
print(data.head())
data = data[['is_duplicate', 'question1', 'question2']]  
data = data.head(4000)
results = []
for index, row in tqdm(data.iterrows(), total=data.shape[0]):
    text1 = row['question1']
    text2 = row['question2']
    true_label = row['is_duplicate']
    score = calculate_semantic_similarity(text1, text2)
    predicted_label = 1 if score > 0.3 else 0  # Adjust threshold here
    results.append({
        'Sentence1': text1,
        'Sentence2': text2,
        'True Label': true_label,
        'Predicted Label': predicted_label,
        'Similarity Score': score
    })
# Convert results to DataFrame
results_df = pd.DataFrame(results)
results_df.to_csv(r"C:\Users\HP\wordnet_results_4000.csv", index=False)
print("WordNet model results saved for first 4000 rows.")
# Evaluate the results
y_true = results_df['True Label']
y_pred = results_df['Predicted Label']
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, zero_division=1)  # Avoid undefined precision
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)
# Print evaluation metrics
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")
# Plotting the metrics
metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
values = [accuracy, precision, recall, f1]
plt.plot(metrics, values, marker='o', color='skyblue')
plt.ylabel('Score')
plt.title('Model Evaluation Metrics - WordNet (First 4000 rows)')
plt.ylim([0, 1])
plt.show()
