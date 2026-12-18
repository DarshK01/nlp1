import re

text = """Natural Language Processing (NLP) is a fascinating field of AI. It allows computers to understand, interpret, and generate human language.
Can machines truly understand us? That's a question researchers are still working on!
NLP isn't perfect. Sarcasm, cultural nuances, and mixed languages pose a challenge."""

print("Sentences:", re.split(r'(?<=[.!?])\s+', text))
print("Words:", len(re.findall(r'\b\w+\b', text)))
print("Lines:", len(text.split('\n')))
print("Punctuation marks:", len(re.findall(r'[^\w\s]', text)))
print("Space tokens:", len(text.split(' ')))

# Type-Token Ratio
tokens = re.findall(r'[a-z]+', text.lower())
print("Tokens:", len(tokens), "| Types:", len(set(tokens)),
      "| TTR:", round(len(set(tokens)) / len(tokens), 3))
