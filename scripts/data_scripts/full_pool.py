# build_pool_imagenet_mini.py
import os, csv

MINI_ROOT = r"data\imagenet-mini\train"

with open("imagenet_mini_pool.txt", "w") as f:
    for syn in os.listdir(MINI_ROOT):
        syn_dir = os.path.join(MINI_ROOT, syn)
        if not os.path.isdir(syn_dir):
            continue
        for img in os.listdir(syn_dir):
            if img.lower().endswith((".jpg", ".jpeg", ".png")):
                f.write(f"{os.path.join(syn_dir, img)},{syn}\n")

print("Wrote imagenet_mini_pool.txt")
