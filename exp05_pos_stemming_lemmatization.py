import re

def pos(w):
    if w.endswith(("ing", "ed")): return "VERB"
    if w.endswith("ly"): return "ADV"
    if w.endswith(("ous", "ful", "able")): return "ADJ"
    if w in ("he", "she", "it", "they", "we", "i"): return "PRON"
    if w in ("and", "or", "but"): return "CONJ"
    return "NOUN"

def stem(w):
    for suf in ("ing", "ly", "ed", "es", "s"):
        if w.endswith(suf) and len(w) > len(suf) + 2:
            return w[:-len(suf)]
    return w

LEMMAS = {"was": "be", "were": "be", "feet": "foot", "better": "good", "mice": "mouse", "ran": "run", "ate": "eat"}
lemma = lambda w: LEMMAS.get(w, stem(w) if pos(w) == "VERB" else w)

sentence = "He was running quickly with better shoes."
for w in re.findall(r'[a-z]+', sentence.lower()):
    print(f"{w:<10} POS: {pos(w):<5} Stem: {stem(w):<8} Lemma: {lemma(w)}")
