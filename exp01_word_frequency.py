import re
from collections import Counter

corpus = """Data science is the future. Machine learning and data analysis are
key parts of data science. Python is a popular language for machine learning."""

words = re.findall(r'[a-z]+', corpus.lower())   # lowercase + remove punctuation + tokenize
for word, freq in Counter(words).items():
    print(f"{word}: {freq}")
