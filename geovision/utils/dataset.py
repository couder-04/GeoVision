import json
from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

# Project root (GeoVision/)
PROJECT_ROOT = Path(__file__).resolve().parents[1]


class EuroSatDataset(Dataset):
    """
    EuroSAT Dataset.

    Returns:
        image, label
    """

    def __init__(
        self,
        csv_path: str,
        cfg: dict,
        transform=None,
    ):
        self.df = pd.read_csv(PROJECT_ROOT / csv_path)

        self.transform = transform

        self.image_dir = PROJECT_ROOT / cfg["dataset"]["image_dir"]

        with open(PROJECT_ROOT / cfg["dataset"]["label_map"], "r") as f:
            label_map = json.load(f)

        # int -> folder name
        self.label_to_folder = {
            int(v): k
            for k, v in label_map.items()
        }

        self.filename_col = "Filename"
        self.label_col = "Label"

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        filename = Path(row[self.filename_col]).name

        label = int(row[self.label_col])

        class_folder = self.label_to_folder[label]

        image_path = (
            self.image_dir
            / class_folder
            / filename
        )

        image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label
    
