import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from nltk import ngrams
import numpy as np

# Function for n-gram comparison
def ngram_similarity(text1, text2, n):
    ngrams1 = set(ngrams(text1.split(), n))
    ngrams2 = set(ngrams(text2.split(), n))
    overlap = len(ngrams1.intersection(ngrams2))
    total = len(ngrams1.union(ngrams2))
    return overlap / total

# Example usage
text1 = "This is a test document."
text2 = "This document is a test."

# Calculate similarity for different n-grams
n_values = range(1, 6)  # From unigrams (1) to 5-grams
similarities = [ngram_similarity(text1, text2, n) for n in n_values]

# Plotting the n-gram similarity
plt.plot(n_values, similarities, marker='o', color='skyblue')
plt.xlabel('N-gram size (n)')
plt.ylabel('Similarity')
plt.title('N-gram Similarity Between Text1 and Text2')
plt.grid(True)
plt.xticks(n_values)
plt.show()
