# pip install nltk
import nltk
from nltk.corpus import wordnet as wn
nltk.download("wordnet", quiet=True)

word = input("Enter a word: ")
syns = wn.synsets(word)
print(f"'{word}' has {len(syns)} meanings")
for s in syns:
    print(s.name(), "-", s.definition(), s.examples())

lemmas = [l for s in syns for l in s.lemmas()]
print("Synonyms:", {l.name() for l in lemmas})
print("Antonyms:", {a.name() for l in lemmas for a in l.antonyms()})
if syns:
    print("Hypernyms:", syns[0].hypernyms())
    print("Hyponyms:", syns[0].hyponyms()[:5])
    print("Meronyms:", syns[0].part_meronyms()[:5])
