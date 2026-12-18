# pip install scikit-learn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

docs = ["Python is a programming language",
        "Java and Python are both popular programming language",
        "Artificial Intelligence and Machine Learning use Python",
        "C language is mainly used for system programming"]
query = input("Enter your search query: ")

tfidf = TfidfVectorizer().fit_transform(docs + [query])
scores = cosine_similarity(tfidf[-1], tfidf[:-1]).ravel()
for i in scores.argsort()[::-1]:
    print(f"Score: {scores[i]:.4f} | {docs[i]}")
