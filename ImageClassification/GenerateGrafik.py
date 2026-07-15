import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt

# --- 1. Konfigurasi ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = "Data/CustomDataset"
BATCH_SIZE = 16
LR = 0.001
EPOCHS = 30

print(f"Persiapan membuat grafik... Menggunakan: {DEVICE}")

# --- 2. Siapkan Data ---
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

dataset = datasets.ImageFolder(root=DATA_DIR, transform=transform)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_set, val_set = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)
num_classes = len(dataset.classes)

# --- 3. Definisi Model (Disingkat biar rapi) ---
# Custom ResNet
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
    def __init__(self, num_classes):
        super().__init__()
        self.prep = nn.Sequential(nn.Conv2d(3, 16, 3, 1, 1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2, 2))
        self.layer1 = ResidualBlock(16, 32, 2)
        self.layer2 = ResidualBlock(32, 64, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, num_classes)
    def forward(self, x):
        x = self.layer2(self.layer1(self.prep(x)))
        return self.fc(torch.flatten(self.avgpool(x), 1))

# AlexNet
class AlexNetCustom(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 11, 4, 2), nn.ReLU(), nn.MaxPool2d(3, 2),
            nn.Conv2d(64, 192, 5, 1, 2), nn.ReLU(), nn.MaxPool2d(3, 2),
            nn.Conv2d(192, 384, 3, 1, 1), nn.ReLU(),
            nn.Conv2d(384, 256, 3, 1, 1), nn.ReLU(),
            nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(3, 2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(0.5), nn.Linear(256 * 6 * 6, 4096), nn.ReLU(),
            nn.Dropout(0.5), nn.Linear(4096, 4096), nn.ReLU(),
            nn.Linear(4096, num_classes)
        )
    def forward(self, x):
        x = self.features(x)
        return self.classifier(torch.flatten(self.avgpool(x), 1))

# --- 4. Fungsi Pelatihan Pembantu ---
def latih_model(model, nama_model, lr):
    print(f"\nMemulai pelatihan {nama_model}...")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    history_loss = []
    history_acc = []
    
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
        history_loss.append(avg_loss)
        
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                preds = torch.max(model(images), 1)[1]
                total += labels.size(0)
                correct += (preds == labels).sum().item()
        val_acc = correct / total
        history_acc.append(val_acc)
        print(f"{nama_model} - Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.4f} | Acc: {val_acc:.4f}")
        
    return history_loss, history_acc

# --- 5. Eksekusi & Plot Grafik ---
# Latih AlexNet
alexnet = AlexNetCustom(num_classes).to(DEVICE)
alex_loss, alex_acc = latih_model(alexnet, "AlexNet", lr=0.0001)

# Latih ResNet
resnet = MiniResNet(num_classes).to(DEVICE)
res_loss, res_acc = latih_model(resnet, "Custom ResNet", lr=0.001)

# Menggambar Grafik
epochs_range = range(1, EPOCHS + 1)
fig, axs = plt.subplots(2, 2, figsize=(14, 10))

# AlexNet Loss
axs[0, 0].plot(epochs_range, alex_loss, 'r-o', label='Training Loss')
axs[0, 0].set_title('Kurva Loss (AlexNet)')
axs[0, 0].set_xlabel('Epoch')
axs[0, 0].set_ylabel('Loss')
axs[0, 0].legend()

# AlexNet Akurasi
axs[0, 1].plot(epochs_range, alex_acc, 'b-o', label='Validation Akurasi')
axs[0, 1].set_title('Kurva Akurasi (AlexNet)')
axs[0, 1].set_xlabel('Epoch')
axs[0, 1].set_ylabel('Akurasi')
axs[0, 1].legend()

# ResNet Loss
axs[1, 0].plot(epochs_range, res_loss, 'purple', marker='o', label='Training Loss')
axs[1, 0].set_title('Kurva Loss (Custom ResNet)')
axs[1, 0].set_xlabel('Epoch')
axs[1, 0].set_ylabel('Loss')
axs[1, 0].legend()

# ResNet Akurasi
axs[1, 1].plot(epochs_range, res_acc, 'orange', marker='o', label='Validation Akurasi')
axs[1, 1].set_title('Kurva Akurasi (Custom ResNet)')
axs[1, 1].set_xlabel('Epoch')
axs[1, 1].set_ylabel('Akurasi')
axs[1, 1].legend()

plt.tight_layout()
plt.savefig("GrafikPerbandingan.png", dpi=300)
print("\nSelesai! Gambar GrafikPerbandingan.png berhasil disimpan di folder ImageClassification.")