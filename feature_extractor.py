"""Extract ResNet-152 features from images in a directory.

Usage:
    python feature_extractor.py --input_dir output_shapes --output_file features.npz --batch_size 32 --device cpu

Output:
    A single .npz file containing:
      - filenames: array of filenames
      - features: float32 array of shape (N, 2048)

Requirements: torch, torchvision, pillow, numpy
"""

import argparse
import os
from pathlib import Path
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
import contextlib


def build_model(device='cpu'):
    # Load pretrained ResNet-152 and return model that outputs pooled features (2048-d)
    model = models.resnet152(weights=models.ResNet152_Weights.IMAGENET1K_V2)
    # Remove the final fc layer
    modules = list(model.children())[:-1]  # remove fc
    feat_extractor = nn.Sequential(*modules)
    feat_extractor.to(device)
    feat_extractor.eval()
    return feat_extractor


class ImageFolderDataset(Dataset):
    def __init__(self, files, transform=None):
        self.files = files
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        p = self.files[idx]
        img = Image.open(p).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, str(p.name)


def make_transform(image_size=224):
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def extract_features(input_dir, output_file, batch_size=32, device='cpu', image_size=224, num_workers=0, use_amp=False):
    p = Path(input_dir)
    files = sorted([f for f in p.glob('*.png')])
    if len(files) == 0:
        raise SystemExit(f"No PNG files found in {input_dir}")

    # resolve device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = build_model(device=device)

    transform = make_transform(image_size=image_size)
    dataset = ImageFolderDataset(files, transform=transform)
    pin_memory = True if device != 'cpu' else False
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory)

    all_feats = []
    filenames = []
    scaler = torch.cuda.amp.autocast if use_amp else contextlib.nullcontext

    with torch.no_grad():
        for batch in tqdm(loader, desc="Extracting features"):
            imgs, names = batch
            if device != 'cpu':
                imgs = imgs.to(device, non_blocking=True)
            else:
                imgs = imgs.to(device)

            # optional autocast for faster fp16 inference
            if use_amp and device != 'cpu':
                with torch.cuda.amp.autocast():
                    feats = model(imgs)
            else:
                feats = model(imgs)

            feats = feats.view(feats.size(0), -1).cpu().numpy()
            print("Feature shape:", feats.shape)
            all_feats.append(feats)
            filenames.extend(names)

    features = np.vstack(all_feats).astype(np.float32)
    np.savez_compressed(output_file, filenames=np.array(filenames), features=features)
    print(f"Saved features to {output_file} (shape {features.shape})")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Extract ResNet-152 features from images')
    parser.add_argument('--input_dir', type=str, default='output_shapes')
    parser.add_argument('--output_file', type=str, default='features.npz')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--device', type=str, default='cuda', help='cpu or cuda')
    parser.add_argument('--image_size', type=int, default=224)
    parser.add_argument('--num_workers', type=int, default=0, help='Number of DataLoader workers')
    parser.add_argument('--amp', action='store_true', help='Use automatic mixed precision on CUDA')
    args = parser.parse_args()

    extract_features(args.input_dir, args.output_file, batch_size=args.batch_size, device=args.device, image_size=args.image_size, num_workers=args.num_workers, use_amp=args.amp)
