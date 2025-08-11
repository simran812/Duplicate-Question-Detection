import pandas as pd
from nltk.tokenize import word_tokenize
from nltk.corpus import wordnet
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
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
data = data[['is_duplicate', 'question1', 'question2']]

# Initialize TF-IDF vectorizer
tfidf_vectorizer = TfidfVectorizer()
all_questions = pd.concat([data['question1'], data['question2']]).dropna()
tfidf_vectorizer.fit(all_questions)

# Function for real-time input and dataset search
def search_plagiarism():
    print("Welcome! This model checks if a question is plagiarized from the dataset.")
    print("Please enter your question below (or type 'exit' to quit).")
    
    while True:
        input_question = input("Enter your question: ").strip()
        if input_question.lower() == 'exit':
            break
        
        highest_score = 0
        most_similar_question = None
        
        # Check similarity against all questions in the dataset
        for index, row in data.iterrows():
            question1 = row['question1']
            question2 = row['question2']
            
            # Exact match check
            if input_question == question1 or input_question == question2:
                highest_score = 1.0  # Exact match results in 100% similarity
                most_similar_question = input_question
                break  # No need to check further since we found an exact match
            
            # Calculate hybrid scores if not an exact match
            if pd.notna(question1):
                score1 = calculate_hybrid_score(input_question, question1, tfidf_vectorizer)
                if score1 > highest_score:
                    highest_score = score1
                    most_similar_question = question1
            
            if pd.notna(question2):
                score2 = calculate_hybrid_score(input_question, question2, tfidf_vectorizer)
                if score2 > highest_score:
                    highest_score = score2
                    most_similar_question = question2
        
        # Predict plagiarized or not (if highest score >= 0.3, consider plagiarized)
        is_plagiarized = highest_score >= 0.3

        # Display similarity score as a percentage
        similarity_percentage = highest_score * 100

        print(f"\nMost similar question: {most_similar_question}")
        print(f"Similarity Score: {similarity_percentage:.2f}%")  # Display score in percentage
        print(f"Plagiarized: {'Yes' if is_plagiarized else 'No'}\n")

# Run the plagiarism search function
search_plagiarism()
