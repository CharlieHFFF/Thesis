import pandas as pd
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

class MultiModalImageNet(Dataset):
    def __init__(self, csv_path):
        self.df = pd.read_csv(
            csv_path,
            keep_default_na=False
        )

        # contrastive augmentations
        self.augment = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.2, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.4, 0.4, 0.4, 0.1),
            transforms.GaussianBlur(3),
            transforms.RandomRotation(5),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")

        x1 = self.augment(image)
        x2 = self.augment(image)
        x3 = self.augment(image)   # NEW third augmentation

        return {
            "image_aug1": x1,
            "image_aug2": x2,
            "image_aug3": x3,      # NEW
            "word": row["word"]
        }