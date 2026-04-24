# create_synset_to_word_map_imagenet_mini.py
import json
from nltk.corpus import wordnet as wn
import os

MINI_ROOT = r"data\imagenet-mini\train"
mapping = {}

def synset_to_word(synset_id):
    syn = wn.synset_from_pos_and_offset('n', int(synset_id[1:]))
    return syn.lemma_names()[0].replace('_', ' ').lower()

for syn in os.listdir(MINI_ROOT):
    if not syn.startswith("n"):
        continue
    try:
        mapping[syn] = synset_to_word(syn)
    except:
        mapping[syn] = syn  # fallback

json.dump(mapping, open("synset_to_word_mini.json", "w"), indent=2)
print("Saved synset_to_word_mini.json")
