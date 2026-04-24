# build_unified_dataset_imagenet_mini.py
import csv, json

# load named subset
named = {}
with open("named_mini_subset_clean.csv") as f:
    next(f)
    for line in f:
        path, word = line.strip().split(",")
        named[path] = word

# pool
pool = []
with open("imagenet_mini_pool.txt") as f:
    for line in f:
        path, syn = line.strip().split(",")
        pool.append((path, syn))

with open("imagenet_mini_multimodal.csv", "w") as f:
    writer = csv.writer(f)
    writer.writerow(["image_path", "word"])
    for path, syn in pool:
        word = named.get(path, "NULL")
        writer.writerow([path, word])

print("Wrote imagenet_mini_multimodal.csv")
