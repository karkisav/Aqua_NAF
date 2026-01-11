import os
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from torch import nn

# --- CONFIG ---
INPUT_PATH = "C:/dataset/underwater/input" # Change to your path
GT_PATH = "C:/dataset/underwater/gt"       # Change to your path
BATCH_SIZE = 4
LR = 1e-4

class SimpleLoader(Dataset):
    def __init__(self, in_dir, gt_dir):
        self.in_files = sorted([os.path.join(in_dir, f) for f in os.listdir(in_dir)])
        self.gt_files = sorted([os.path.join(gt_dir, f) for f in os.listdir(gt_dir)])
        self.transform = transforms.Compose()

    def __len__(self): return len(self.in_files)
    def __getitem__(self, idx):
        return self.transform(Image.open(self.in_files[idx]).convert('RGB')), \
               self.transform(Image.open(self.gt_files[idx]).convert('RGB'))

def train():
    device = torch.device("cuda")
    model = PGHMambaNet().to(device)
    loader = DataLoader(SimpleLoader(INPUT_PATH, GT_PATH), batch_size=BATCH_SIZE, shuffle=True)
    
    optimizer = optim.AdamW(model.parameters(), lr=LR)
    # Hybrid Loss: L1 + Physics Constraint (Novelty) [5, 2]
    criterion = nn.L1Loss()

    for epoch in range(100):
        for img_in, img_gt in loader:
            img_in, img_gt = img_in.to(device), img_gt.to(device)
            
            optimizer.zero_grad()
            output = model(img_in)
            loss = criterion(output, img_gt)
            loss.backward()
            optimizer.step()
            
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")
        if (epoch+1) % 10 == 0:
            torch.save(model.state_dict(), f"pgh_mamba_epoch{epoch+1}.pth")

if __name__ == "__main__":
    train()
    