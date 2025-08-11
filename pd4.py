import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split

# Sample dataset 1: Simple text classification dataset (plagiarism detection)
documents = [
    "This is plagiarized text.", 
    "Original work here.", 
    "Copied text.", 
    "This is a new plagiarized piece of work.",
    "Completely original and unique writing.",
    "This text is copied from a source.",
    "This is a completely new text.",
    "Highly plagiarized content from somewhere.",
    "A brand new and unique piece of content.",
    "Plagiarized work is easily detected by systems."
]
labels = [1, 0, 1, 1, 0, 1, 0, 1, 0, 1]  # 1 for plagiarized, 0 for original

# Feature extraction
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(documents)

# Feature selection
selector = SelectKBest(chi2, k=2)
X_new = selector.fit_transform(X, labels)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_new, labels, test_size=0.2, random_state=42)

# SVM model
model = SVC(kernel='linear')

# Accuracy for different training set sizes
accuracy_values = []
train_sizes = np.linspace(0.1, 0.9, 9)  # Varying train sizes from 10% to 90%

for train_size in train_sizes:
    X_train_subset, _, y_train_subset, _ = train_test_split(X_new, labels, train_size=train_size, random_state=42)
    
    # Check if both classes are present in the subset
    if len(set(y_train_subset)) > 1:  # Ensure there are at least two classes
        model.fit(X_train_subset, y_train_subset)
        accuracy = model.score(X_test, y_test)
        accuracy_values.append(accuracy)
    else:
        accuracy_values.append(np.nan)  # If only one class, skip and append NaN

# Plotting accuracy comparison (Line Chart)
plt.plot(train_sizes, accuracy_values, marker='o', color='skyblue')
plt.xlabel('Training Set Size')
plt.ylabel('Accuracy')
plt.title('Accuracy vs. Training Set Size for Plagiarism Detection')
plt.grid(True)
plt.show()
