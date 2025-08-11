import pandas as pd
from nltk.tokenize import word_tokenize
from nltk.corpus import wordnet
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
import matplotlib.pyplot as plt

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

# Load and train on sample dataset
file_path = r"C:\Users\HP\questions.csv"
data = pd.read_csv(file_path) 
data = data.head(4000)
data = data[['is_duplicate', 'question1', 'question2']] 

# Initialize TF-IDF vectorizer
tfidf_vectorizer = TfidfVectorizer()
all_questions = pd.concat([data['question1'], data['question2']])
tfidf_vectorizer.fit(all_questions)

# Function for real-time input and prediction
def real_time_input():
    print("Welcome! This model checks if two questions are duplicates.")
    print("Please enter two questions below (or type 'exit' to quit).")
    
    while True:
        question1 = input("Enter the first question: ")
        if question1.lower() == 'exit':
            break
        question2 = input("Enter the second question: ")
        if question2.lower() == 'exit':
            break
        
        # Calculate hybrid score
        score = calculate_hybrid_score(question1, question2, tfidf_vectorizer)
        
        # Predict duplicate or not (if score < 0.3, classify as duplicate)
        predicted_label = 1 if score < 0.3 else 0
        
        print(f"\nPredicted label: {'Duplicate' if predicted_label == 1 else 'Not Duplicate'}")
        print(f"Similarity Score: {score:.4f}")
        print("\n")

# Run the real-time input function
real_time_input()
