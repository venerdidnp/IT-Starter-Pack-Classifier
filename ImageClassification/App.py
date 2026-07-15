from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import io

# --- 1. Definisi Arsitektur Model (Biar file .pth bisa dibaca) ---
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
        x = self.layer2(self.layer1(self.prep(x)))
        return self.fc(torch.flatten(self.avgpool(x), 1))

# --- 2. Inisialisasi Aplikasi & Load Model ---
app = FastAPI()
DEVICE = torch.device("cpu") # Kita load di CPU laptop aja
CLASSES = ['charger', 'keyboard', 'mouse'] # Urutan alfabetis folder datasetmu

# Load model Custom ResNet yang udah dilatih
model = MiniResNet(num_classes=3).to(DEVICE)
model.load_state_dict(torch.load("MiniResNetCustom.pth", map_location=DEVICE, weights_only=True))
model.eval()

# Transformasi wajib sebelum gambar ditebak AI
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# --- 3. Halaman Web (HTML) ---
@app.get("/", response_class=HTMLResponse)
async def home():
    html_content = """
    <html>
        <head><title>Deteksi Starter Pack IT</title></head>
        <body style="font-family: Arial; padding: 40px; background-color: #f4f4f9;">
            <div style="max-width: 500px; margin: auto; background: white; padding: 20px; border-radius: 10px; box-shadow: 0 4px 8px rgba(0,0,0,0.1);">
                <h2 style="text-align: center;">Pendeteksi Barang</h2>
                <p style="text-align: center;">Upload foto Mouse, Keyboard, atau Charger kamu!</p>
                <form action="/predict" method="post" enctype="multipart/form-data" style="text-align: center; margin-top: 20px;">
                    <input type="file" name="file" accept="image/*" required style="margin-bottom: 15px;">
                    <br>
                    <button type="submit" style="background-color: #4CAF50; color: white; padding: 10px 20px; border: none; border-radius: 5px; cursor: pointer;">Cek Gambar</button>
                </form>
            </div>
        </body>
    </html>
    """
    return HTMLResponse(content=html_content)

# --- 4. Endpoint Prediksi ---
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Baca gambar
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    
    # Proses gambar ke dalam model AI
    input_tensor = transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        confidence, predicted_idx = torch.max(probabilities, 0)
        
    hasil = CLASSES[predicted_idx.item()]
    persentase = confidence.item() * 100
    
    # Tampilkan hasil tebakan
    html_result = f"""
    <html>
        <body style="font-family: Arial; text-align: center; padding: 50px;">
            <h2>Hasil Prediksi AI:</h2>
            <h1 style="color: #4CAF50;">Ini adalah {hasil.upper()}!</h1>
            <p>Tingkat Keyakinan: {persentase:.2f}%</p>
            <a href="/" style="text-decoration: none; color: blue;">⬅ Coba gambar lain</a>
        </body>
    </html>
    """
    return HTMLResponse(content=html_result)