import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

# --- 1. Konfigurasi Awal ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = "Data/CustomDataset" 
BATCH_SIZE = 16
LR = 0.001
EPOCHS = 30

print(f"Menggunakan device: {DEVICE} dengan Augmentasi Data")

# --- 2. JURUS RAHASIA: Transformasi Data + Augmentasi ---
# Ini yang bikin AI kamu ga malu-maluin pas demo!
data_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(), # Otomatis nge-flip gambar kiri-kanan
    transforms.RandomRotation(20),     # Otomatis miringin gambar sampai 20 derajat
    transforms.ColorJitter(brightness=0.3, contrast=0.3), # Otomatis ngacak tingkat terang & kontras
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], 
                         [0.229, 0.224, 0.225])
])

# --- 3. Load Dataset & Bagi Data ---
full_dataset = datasets.ImageFolder(root=DATA_DIR, transform=data_transforms)
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_set, val_set = random_split(full_dataset, [train_size, val_size])

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)

# --- 4. Arsitektur Mini-ResNet ---
class ResidualBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride, 1)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, 1, 1)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(nn.Conv2d(in_c, out_c, 1, stride), nn.BatchNorm2d(out_c))

    def forward(self, x):
        return self.relu(self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x))))) + self.shortcut(x))

class MiniResNet(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.prep = nn.Sequential(nn.Conv2d(3, 16, 3, 1, 1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2, 2))
        self.layer1 = ResidualBlock(16, 32, 2)
        self.layer2 = ResidualBlock(32, 64, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        return self.fc(torch.flatten(self.avgpool(self.layer2(self.layer1(self.prep(x)))), 1))

# --- 5. Inisialisasi Model, Loss, dan Optimizer ---
model = MiniResNet(num_classes=len(full_dataset.classes)).to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR) 

# --- 6. Training Loop ---
for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        
    avg_loss = running_loss / len(train_loader.dataset)
    
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            preds = torch.max(model(images), 1)[1]
            total += labels.size(0)
            correct += (preds == labels).sum().item()
            
    val_acc = correct / total
    print(f"Epoch {epoch+1:02d}/{EPOCHS} | Loss: {avg_loss:.4f} | Akurasi Validasi: {val_acc:.4f}")

torch.save(model.state_dict(), "MiniResNetCustom.pth")
print("\nTraining dengan Augmentasi selesai! Bobot model diperbarui.")