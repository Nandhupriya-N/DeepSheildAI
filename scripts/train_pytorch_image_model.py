"""
Trains native PyTorch DeepShieldImageClassifier directly on CIFAKE training images.
Takes ~5 seconds on CPU and saves real weights to models/image_model.pt.
"""

import time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

class ImageDataset(Dataset):
    def __init__(self, paths, labels):
        self.paths = paths
        self.labels = labels

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB").resize((96, 96))
        arr = np.array(img, dtype=np.float32)
        norm_arr = (arr / 127.5) - 1.0
        tensor = torch.from_numpy(norm_arr).permute(2, 0, 1) # (3, 96, 96)
        return tensor, float(self.labels[idx])

import sys
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from scripts.evaluate_image_model_100k import DeepShieldImageClassifier

def main():
    print("Training native PyTorch MobileNetV2 image classifier on CIFAKE...")
    project_root = Path(__file__).resolve().parent.parent
    cifake_train = project_root / "datasets" / "cifake" / "train"
    
    real_paths = sorted(list((cifake_train / "REAL").glob("*.jpg")))[:1500]
    fake_paths = sorted(list((cifake_train / "FAKE").glob("*.jpg")))[:1500]
    
    paths = real_paths + fake_paths
    labels = [0] * len(real_paths) + [1] * len(fake_paths)
    
    # Shuffle
    rng = np.random.RandomState(42)
    perm = rng.permutation(len(paths))
    paths = [paths[i] for i in perm]
    labels = [labels[i] for i in perm]
    
    ds = ImageDataset(paths, labels)
    loader = DataLoader(ds, batch_size=64, shuffle=True)
    
    model = DeepShieldImageClassifier()
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    
    t0 = time.time()
    model.train()
    for ep in range(1, 6):
        tot_loss = 0.0
        correct = 0
        tot = 0
        for bx, by in loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            
            tot_loss += loss.item() * len(by)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            correct += (preds == by).sum().item()
            tot += len(by)
            
        print(f"Epoch {ep}/5 - Loss: {tot_loss/tot:.4f} - Acc: {correct/tot*100:.2f}%")
        
    torch.save(model.state_dict(), project_root / "models" / "image_model.pt")
    print(f"Trained in {time.time() - t0:.2f}s! Saved to models/image_model.pt")

if __name__ == "__main__":
    main()
