import math
from collections import Counter

def ngram_prob(sentence, corpus, n=2):
    c, s = corpus.lower().split(), sentence.lower().split()
    V = len(set(c))
    grams = lambda t, k: list(zip(*[t[i:] for i in range(k)]))
    num, den = Counter(grams(c, n)), Counter(grams(c, n - 1))
    log_p = sum(math.log((num[g] + 1) / (den[g[:-1]] + V)) for g in grams(s, n))   # Laplace smoothing
    return math.exp(log_p)

corpus = "I love travelling and I want to go to this year's IV."
sentence = "I will go to the IV if they go to kerela this time."
print("Bigram probability:", ngram_prob(sentence, corpus, 2))
