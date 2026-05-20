import torch
import torch.nn as nn
import torch.nn.functional as F

class CNNTier1(nn.Module):
    def __init__(self, num_classes=7):
        super(CNNTier1, self).__init__()
        
        # Input shape: (batch, 1, 128, 130)
        
        # Block 1
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2)
        
        # Block 2
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2)
        
        # Block 3
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2)
        
        # Global Average Pooling
        # In PyTorch, AdaptiveAvgPool2d with output size (1, 1) acts as GlobalAveragePooling
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        self.dropout = nn.Dropout(0.4)
        self.fc1 = nn.Linear(128, 256)
        self.fc2 = nn.Linear(256, num_classes)
        
    def forward(self, x):
        # x shape: (batch, 1, 128, 130)
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        
        x = self.global_pool(x)
        x = torch.flatten(x, 1) # shape: (batch, 128)
        
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        
        # Note: Softmax is omitted here because CrossEntropyLoss applies it internally
        return x

if __name__ == "__main__":
    model = CNNTier1()
    x = torch.randn(16, 1, 128, 130)
    out = model(x)
    print("CNNTier1 output shape:", out.shape) # Expected (16, 8)
