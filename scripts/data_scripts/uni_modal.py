import csv

# --------- Load the naming subset ---------
named_paths = set()

with open("named_mini_subset_clean.csv", "r", encoding="utf-8") as f:
    next(f)  # skip header
    for line in f:
        parts = line.strip().split(",")
        if len(parts) == 2:
            path, _ = parts
            named_paths.add(path)

print("Loaded", len(named_paths), "named images.")


# --------- Load the full pool (all images) ---------
pool = []

with open("imagenet_mini_pool.txt", "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        parts = line.split(",")
        if len(parts) != 2:
            continue   # skip malformed lines
        path, syn = parts
        pool.append(path)

print("Loaded", len(pool), "total images from pool.")


# --------- Build the non-naming dataset ---------
non_naming_paths = [p for p in pool if p not in named_paths]

print("Non-naming images:", len(non_naming_paths))


# --------- Write CSV ---------
with open("imagenet_mini_non_naming.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["image_path", "word"])
    for path in non_naming_paths:
        writer.writerow([path, "NULL"])

print("Wrote imagenet_mini_non_naming.csv")
