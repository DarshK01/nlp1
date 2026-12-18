# pip install spacy && python -m spacy download en_core_web_sm
import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp(input("Enter a sentence or a paragraph: "))
for ent in doc.ents:
    print(f"{ent.text} ({ent.label_})")
if not doc.ents:
    print("No entities found.")
