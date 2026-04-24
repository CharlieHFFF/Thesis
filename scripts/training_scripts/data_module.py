from torch.utils.data import DataLoader
from .imagenet_multimodal_dataset import MultiModalImageNet

class ImageNetMiniDataModule:
    def __init__(
        self,
        csv_path,
        batch_size=256,
        num_workers=8,
        shuffle=True
    ):
        self.csv_path = csv_path
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.shuffle = shuffle

    def setup(self):
        self.train_dataset = MultiModalImageNet(self.csv_path)

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=True
        )
