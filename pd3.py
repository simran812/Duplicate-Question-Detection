import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import Levenshtein

# Text similarity with TF-IDF
text1 = """
Machine learning (ML) is a subfield of artificial intelligence (AI) that focuses on the use of algorithms and statistical models to allow computers to improve their performance on tasks over time with experience. Machine learning is based on the idea that systems can learn from data, identify patterns, and make decisions with minimal human intervention. There are various types of machine learning, including supervised learning, unsupervised learning, semi-supervised learning, and reinforcement learning. Each of these methods has its unique applications, strengths, and limitations.
Supervised learning involves training a model on a labeled dataset, where the desired output is already known. The goal is to make predictions or classify data accurately. In contrast, unsupervised learning works with unlabeled data and focuses on finding hidden patterns or structures within the data. Semi-supervised learning is a hybrid approach, where the model is trained on a combination of labeled and unlabeled data. Reinforcement learning is a more complex paradigm where an agent learns to make decisions through trial and error, aiming to maximize cumulative rewards.
"""
text2 = """
Artificial intelligence (AI) is a branch of computer science that aims to create machines or systems that can perform tasks typically requiring human intelligence, such as visual perception, speech recognition, decision-making, and language translation. Machine learning (ML) is one of the most prominent techniques used in AI. It allows computers to automatically improve their performance based on data, by recognizing patterns and making decisions without explicit programming. Machine learning algorithms have been applied to various domains, including image recognition, natural language processing, and robotics.
There are several key approaches to machine learning, including supervised learning, unsupervised learning, reinforcement learning, and deep learning. Supervised learning requires a labeled dataset, where the correct output is known for each input. Unsupervised learning, on the other hand, works with unlabeled data to discover hidden patterns or groupings. Reinforcement learning involves agents learning to make decisions through feedback from their environment, while deep learning involves neural networks that can model complex relationships in large datasets.
"""

vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform([text1, text2])
text_similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])
print(f"Text similarity: {text_similarity[0][0]}")

# Code similarity with Levenshtein Distance
code1 = "def foo(): return 1"
code2 = "def foo(): return 2"
code_similarity = 1 - (Levenshtein.distance(code1, code2) / max(len(code1), len(code2)))
print(f"Code similarity: {code_similarity}")

# Plotting the similarity results using a pie chart
similarities = [text_similarity[0][0], code_similarity]
labels = ['Text Similarity (TF-IDF)', 'Code Similarity (Levenshtein)']

plt.pie(similarities, labels=labels, autopct='%1.1f%%', colors=['blue', 'green'])
plt.title('Text and Code Similarity Comparison')
plt.show()
