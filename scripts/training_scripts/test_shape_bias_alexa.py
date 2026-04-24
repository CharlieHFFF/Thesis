import os
import argparse
import json
import torch
import torch.nn.functional as F
import pandas as pd
from PIL import Image
from torchvision import transforms

from .train import MultiModalContrastiveModel


# -------------------------
# Dataset Loader
# -------------------------
class PrototypeEvalDataset(torch.utils.data.Dataset):
    def __init__(self, csv_path, image_transform):
        self.df = pd.read_csv(csv_path)
        self.transform = image_transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        target = Image.open(row["target_path"]).convert("RGB")
        shape = Image.open(row["shape_path"]).convert("RGB")
        texture = Image.open(row["texture_path"]).convert("RGB")

        target = self.transform(target)
        shape = self.transform(shape)
        texture = self.transform(texture)

        word = row.get("word", None)
        if pd.isna(word):
            word = None
        elif isinstance(word, str):
            word = word.lower().strip()

        return {
            "triplet_id": row["triplet_id"],
            "target_path": row["target_path"],
            "shape_path": row["shape_path"],
            "texture_path": row["texture_path"],
            "target": target,
            "shape": shape,
            "texture": texture,
            "word": word,
        }


# -------------------------
# Helpers
# -------------------------
def l2_normalize(x):
    return x / x.norm(dim=-1, keepdim=True)


def encode_single_image(model, img_path, transform, device):
    img = Image.open(img_path).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        z = model.encode_image(x)
        z = l2_normalize(z)
    return z.squeeze(0)


# -------------------------
# Build word prototypes
# -------------------------
def build_word_lookup(vocab):
    return {w: i for i, w in enumerate(vocab)}
    
# -------------------------
# Evaluation
# -------------------------
def evaluate(
    model,
    dataset,
    device,
    print_every=100,
):
    model.eval()

    results = []
    rep_running = []
    total = len(dataset)

    with torch.no_grad():
        for i, sample in enumerate(dataset):
            z_t = model.encode_image(sample["target"].unsqueeze(0).to(device))
            z_s = model.encode_image(sample["shape"].unsqueeze(0).to(device))
            z_x = model.encode_image(sample["texture"].unsqueeze(0).to(device))

            z_t = l2_normalize(z_t)
            z_s = l2_normalize(z_s)
            z_x = l2_normalize(z_x)

            sim_shape = F.cosine_similarity(z_t, z_s).item()
            sim_texture = F.cosine_similarity(z_t, z_x).item()

            rep_bias = int(sim_shape > sim_texture)
            rep_running.append(rep_bias)

            results.append({
                "triplet_id": sample["triplet_id"],
                "target_path": sample["target_path"],
                "shape_path": sample["shape_path"],
                "texture_path": sample["texture_path"],
                "rep_shape_sim": sim_shape,
                "rep_texture_sim": sim_texture,
                "rep_shape_bias": rep_bias,
            })

            if (i + 1) % print_every == 0 or (i + 1) == total:
                rep_mean = sum(rep_running) / len(rep_running)
                print(f"[{i+1}/{total}] rep={rep_mean:.3f}")

    df = pd.DataFrame(results)
    rep_index = df["rep_shape_bias"].mean()

    return df, rep_index