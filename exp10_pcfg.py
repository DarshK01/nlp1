# pip install nltk
from nltk import PCFG
from nltk.parse import ViterbiParser

grammar = PCFG.fromstring("""
S -> NP VP [1.0]
NP -> Det Noun [0.6] | Name [0.4]
VP -> Verb NP [0.5] | Verb [0.5]
Det -> 'a' [0.5] | 'the' [0.5]
Noun -> 'dog' [0.5] | 'cat' [0.5]
Name -> 'John' [1.0]
Verb -> 'sees' [1.0]
""")

for tree in ViterbiParser(grammar).parse("John sees a dog".split()):
    print(tree)
    tree.pretty_print()
    print("Probability:", tree.prob())
