# clean_named_subset.py
import csv

cleaned = []
with open("imagenet_mini_multimodal.csv", "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        parts = line.split(",")
        if len(parts) == 2:
            cleaned.append(parts)

with open("imagenet_mini_multimodal_clean.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["image_path", "word"])
    writer.writerows(cleaned)

print("Wrote imagenet_mini_multimodal_clean.csv")
