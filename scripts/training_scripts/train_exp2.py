import os
import math
import time
import json
import random
import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from .data_module_exp2 import ImageNetMiniDataModule


# -------------------------
# Utilities
# -------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cosine_scheduler(base_lr, final_lr, total_steps, warmup_steps=0):
    def lr_fn(step):
        if step < warmup_steps:
            return base_lr * float(step + 1) / float(max(1, warmup_steps))
        t = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return final_lr + 0.5 * (base_lr - final_lr) * (1.0 + math.cos(math.pi * t))
    return lr_fn


# -------------------------
# Multiview NT-Xent Loss
# -------------------------
def multiview_nt_xent(z_list, group_ids, temperature=0.1):
    """
    z_list: list of tensors [N_i, D] (e.g., image views + optional word views)
    group_ids: tensor [N_total], same id = same underlying sample
    """
    z = torch.cat(z_list, dim=0)                 # [N_total, D]
    z = F.normalize(z, dim=-1)

    sim = (z @ z.t()) / temperature              # cosine similarities

    # mask self-similarity
    self_mask = torch.eye(len(z), device=z.device, dtype=torch.bool)
    sim.masked_fill_(self_mask, -1e4)

    # positives = same group id
    group_ids = group_ids.unsqueeze(0)
    pos_mask = (group_ids == group_ids.t()) & ~self_mask

    log_prob = F.log_softmax(sim, dim=1)

    # average log-prob over positives for each anchor
    loss = - (log_prob * pos_mask).sum(1) / pos_mask.sum(1).clamp(min=1)
    return loss.mean()


# -------------------------
# Model
# -------------------------
class VisionEncoderViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(
            "vit_base_patch16_224",
            pretrained=False,
            num_classes=0
        )
        self.out_dim = self.backbone.num_features

    def forward(self, x):
        return self.backbone(x)


class MultiModalContrastiveModel(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 256):
        super().__init__()
        self.vision = VisionEncoderViT()
        self.vision_proj = nn.Linear(self.vision.out_dim, embed_dim)

        self.word_embed = nn.Embedding(vocab_size, 256)
        self.text_proj = nn.Linear(256, embed_dim)

    def encode_image(self, x):
        z = self.vision_proj(self.vision(x))
        return F.normalize(z, dim=-1)

    def encode_word_ids(self, word_ids):
        z = self.text_proj(self.word_embed(word_ids))
        return F.normalize(z, dim=-1)


# -------------------------
# Vocabulary
# -------------------------
def build_vocab_from_csv(csv_path: str):
    df = pd.read_csv(csv_path, keep_default_na=False)
    words = sorted(set(df["word"].astype(str)))
    words = [w for w in words if w != "NULL"]
    vocab = ["NULL"] + words
    word2id = {w: i for i, w in enumerate(vocab)}
    return vocab, word2id


# -------------------------
# Config
# -------------------------
@dataclass
class TrainConfig:
    csv_path: str
    out_dir: str
    batch_size: int
    epochs: int
    lr: float
    weight_decay: float
    temperature: float
    warmup_frac: float
    num_workers: int
    seed: int
    device: str
    save_every: int


# -------------------------
# Training
# -------------------------
def train(cfg: TrainConfig):
    os.makedirs(cfg.out_dir, exist_ok=True)
    set_seed(cfg.seed)

    vocab, word2id = build_vocab_from_csv(cfg.csv_path)
    print(f"[INFO] vocab size = {len(vocab)}")

    with open(os.path.join(cfg.out_dir, "vocab.json"), "w") as f:
        json.dump(vocab, f, indent=2)

    dm = ImageNetMiniDataModule(
        csv_path=cfg.csv_path,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers
    )
    dm.setup()
    loader = dm.train_dataloader()

    device = torch.device(cfg.device)
    model = MultiModalContrastiveModel(len(vocab)).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay
    )

    steps_per_epoch = len(loader)
    total_steps = cfg.epochs * steps_per_epoch
    warmup_steps = int(cfg.warmup_frac * total_steps)
    lr_fn = cosine_scheduler(cfg.lr, cfg.lr * 0.1, total_steps, warmup_steps)

    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    global_step = 0
    model.train()

    # store per-batch training metrics here
    metrics_rows = []

    for epoch in range(cfg.epochs):
        start = time.time()
        running_loss = 0.0

        print(f"\n[INFO] Starting epoch {epoch+1}/{cfg.epochs}")

        for epoch_step, batch in enumerate(loader, start=1):
            global_step += 1

            x1 = batch["image_aug1"].to(device)
            x2 = batch["image_aug2"].to(device)
            x3 = batch["image_aug3"].to(device)   # NEW: third image view
            words = batch["word"]

            lr_now = lr_fn(global_step - 1)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                z1 = model.encode_image(x1)
                z2 = model.encode_image(x2)
                z3 = model.encode_image(x3)

                B = z1.size(0)

                named_idx = [i for i, w in enumerate(words) if w != "NULL"]
                unnamed_idx = [i for i, w in enumerate(words) if w == "NULL"]

                z_chunks = []
                group_ids = []

                # Named samples: use 2 image views + 1 word view
                if len(named_idx) > 0:
                    word_ids = torch.tensor(
                        [word2id[words[i]] for i in named_idx],
                        dtype=torch.long,
                        device=device
                    )
                    z_word = model.encode_word_ids(word_ids)

                    z_chunks.append(z1[named_idx])
                    z_chunks.append(z2[named_idx])
                    z_chunks.append(z_word)

                    group_ids.extend(named_idx)
                    group_ids.extend(named_idx)
                    group_ids.extend(named_idx)

                # Unnamed samples: use 3 image views
                if len(unnamed_idx) > 0:
                    z_chunks.append(z1[unnamed_idx])
                    z_chunks.append(z2[unnamed_idx])
                    z_chunks.append(z3[unnamed_idx])

                    group_ids.extend(unnamed_idx)
                    group_ids.extend(unnamed_idx)
                    group_ids.extend(unnamed_idx)

                group_ids = torch.tensor(group_ids, dtype=torch.long, device=device)

                loss = multiview_nt_xent(
                    z_chunks,
                    group_ids,
                    temperature=cfg.temperature
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            batch_loss = float(loss.detach().cpu())
            running_loss += batch_loss
            epoch_avg_loss = running_loss / epoch_step
            named_frac = len(named_idx) / B

            # save one row per batch
            metrics_rows.append({
                "epoch": epoch + 1,
                "epoch_step": epoch_step,
                "global_step": global_step,
                "steps_per_epoch": steps_per_epoch,
                "total_steps": total_steps,
                "batch_size": B,
                "named_frac": named_frac,
                "batch_loss": batch_loss,
                "epoch_avg_loss": epoch_avg_loss,
                "learning_rate": lr_now,
            })

            print(
                f"[epoch {epoch+1}/{cfg.epochs}] "
                f"[step {epoch_step:4d}/{steps_per_epoch}] "
                f"[global {global_step:5d}/{total_steps}] "
                f"batch_loss={batch_loss:.4f} "
                f"epoch_avg_loss={epoch_avg_loss:.4f} "
                f"named_frac={named_frac:.3f} "
                f"lr={lr_now:.2e}"
            )

        print(
            f"[EPOCH {epoch+1}/{cfg.epochs}] "
            f"loss={running_loss/steps_per_epoch:.4f} "
            f"time={time.time()-start:.1f}s"
        )

        save_epochs = set([1] + list(range(5, cfg.epochs + 1, 5)))

        if (epoch + 1) in save_epochs:
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "config": cfg.__dict__,
                },
                os.path.join(cfg.out_dir, f"ckpt_epoch{epoch+1}.pt")
            )

    # convert saved rows to dataframe
    metrics_df = pd.DataFrame(metrics_rows)

    # save to disk
    metrics_csv_path = os.path.join(cfg.out_dir, "training_metrics.csv")
    metrics_df.to_csv(metrics_csv_path, index=False)

    print(f"[INFO] Saved training metrics to: {metrics_csv_path}")
    print("[DONE] training complete")

    return model, metrics_df
# -------------------------
#python training_scripts/train.py `
#  --csv_path ..\thesis\processed_data\imagenet_multimodal.csv `
#  --out_dir ..\thesis\runs\M2 `
#  --batch_size 32 `
#  --epochs 2 `
#  --lr 1e-4 `
#  --num_workers 0
#### -------------------------