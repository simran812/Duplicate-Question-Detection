# Import libraries
import nltk
from nltk.corpus import wordnet
from nltk.tokenize import word_tokenize
import matplotlib.pyplot as plt
import os

# Step 1: Set NLTK Data Path and Download Resources
nltk.data.path.append(os.path.join(os.getcwd(), 'nltk_data'))  # Custom NLTK data path
nltk.download('punkt_tab')  # Tokenizer
nltk.download('wordnet')  # WordNet

# Step 2: Example Texts
doc1 = "The quick brown fox jumps over the lazy dog and runs to hide."
doc2 = "A fast dark-colored fox leaps above a sleeping canine to disappear."

# Step 3: Tokenize and Preprocess
tokens1 = word_tokenize(doc1.lower())  # Tokenize Doc1
tokens2 = word_tokenize(doc2.lower())  # Tokenize Doc2

# Step 4: Compute WordNet-based Semantic Similarity
similarities = []
for word1 in tokens1:
    max_similarity = 0
    for word2 in tokens2:
        syn1 = wordnet.synsets(word1)  # Synsets for word1
        syn2 = wordnet.synsets(word2)  # Synsets for word2
        if syn1 and syn2:
            # Compute Wu-Palmer similarity
            similarity = wordnet.wup_similarity(syn1[0], syn2[0])
            max_similarity = max(max_similarity, similarity or 0)
    similarities.append(max_similarity if max_similarity > 0 else 0)

# Step 5: Aggregate and Print Similarity
overall_similarity = sum(similarities) / len(similarities)
print("Overall Semantic Similarity:", overall_similarity)

# Step 6: Plot Results
plt.bar(tokens1, similarities)  # Bar chart
plt.ylabel('Semantic Similarity')
plt.xlabel('Words in Doc1')
plt.title('WordNet-Based Semantic Similarity')
plt.xticks(rotation=45)  # Rotate labels for clarity
plt.tight_layout()
plt.show()
