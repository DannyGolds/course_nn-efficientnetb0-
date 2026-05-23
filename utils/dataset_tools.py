import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import torch

class ForensicsDataset(Dataset):
    def __init__(self, images_dir, masks_dir, img_size=(256, 256)):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.images = sorted(os.listdir(images_dir))

        self.img_transform = transforms.Compose([
            transforms.Resize(img_size),
            transforms.ToTensor(),
        ])

        self.mask_transform = transforms.Compose([
            transforms.Resize(img_size),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.images_dir, img_name)
        mask_path = os.path.join(self.masks_dir, img_name)

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")  # 0/255

        image = self.img_transform(image)
        mask = self.mask_transform(mask)

        # маска в [0,1]
        mask = (mask > 0.5).float()

        return image, mask