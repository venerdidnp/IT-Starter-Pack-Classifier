import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import time # Ini library buat ngitung stopwatch kayak punya temenmu

# 1. Konfigurasi Awal
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = "Data/CustomDataset" 
BATCH_SIZE = 16
LR = 0.0001
EPOCHS = 30

print(f"Menggunakan perangkat: {DEVICE} untuk melatih AlexNet")

# 2. Transformasi Data
data_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], 
                         [0.229, 0.224, 0.225])
])

# 3. Load Dataset & Bagi Data
full_dataset = datasets.ImageFolder(root=DATA_DIR, transform=data_transforms)
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_set, val_set = random_split(full_dataset, [train_size, val_size])

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)

# 4. Bikin Model AlexNet (Diadaptasi dari Modul Caltech-101)
class AlexNetCustom(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

# 5. Inisialisasi Model, Loss, dan Optimizer
model = AlexNetCustom(num_classes=len(full_dataset.classes)).to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

# 6. Training Loop dengan Timer
print(f"\nMulai proses pelatihan AlexNet selama {EPOCHS} Epoch...")
start_total = time.time() # Mulai stopwatch total

for epoch in range(EPOCHS):
    start_epoch = time.time() # Mulai stopwatch per epoch
    model.train()
    running_loss = 0.0
    
    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        
    avg_loss = running_loss / len(train_loader.dataset)
    
    # Validasi
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()
            
    val_acc = correct / total
    
    end_epoch = time.time() # Stop stopwatch per epoch
    waktu_epoch = end_epoch - start_epoch
    
    print(f"Epoch {epoch+1:02d}/{EPOCHS} | Loss: {avg_loss:.4f}, Akurasi Val: {val_acc:.4f} | Waktu: {waktu_epoch:.2f} detik")

end_total = time.time() # Stop stopwatch total
waktu_total = end_total - start_total

print(f"\nPelatihan AlexNet selesai dalam total waktu: {waktu_total:.2f} detik!")
torch.save(model.state_dict(), "AlexNetCustom.pth")
print("Bobot model berhasil disimpan!")