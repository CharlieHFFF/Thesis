# sample_named_subset_imagenet_mini.py
import random, csv, json

N_NAMED = 5000
mapping = json.load(open("synset_to_word_mini.json"))

pool = []
with open("imagenet_mini_pool.txt", "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        line = line.strip()
        if not line:
            print("Skipping empty line at", i)
            continue

        parts = line.split(",")
        if len(parts) != 2:
            print("Malformed line at", i, ":", repr(line))
            continue

        path, syn = parts
        pool.append((path, syn))

named_samples = random.sample(pool, N_NAMED)

with open("named_mini_subset.csv", "w") as f:
    writer = csv.writer(f)
    writer.writerow(["image_path", "word"])
    for path, syn in named_samples:
        word = mapping.get(syn, "unknown")
        writer.writerow([path, word])

print("Wrote named_mini_subset.csv")
