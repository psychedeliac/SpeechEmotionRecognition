import torch
import torch.nn as nn
import torch.nn.functional as F

class AttentionPooling(nn.Module):
    def __init__(self, hidden_size):
        super(AttentionPooling, self).__init__()
        self.attention = nn.Linear(hidden_size, 1)
        
    def forward(self, x):
        # x shape: (batch_size, seq_length, hidden_size)
        attn_weights = F.softmax(self.attention(x), dim=1) # shape: (batch_size, seq_length, 1)
        
        # Weighted sum across seq_length
        # (batch_size, seq_length, hidden_size) * (batch_size, seq_length, 1)
        weighted_x = x * attn_weights
        
        # Sum over sequence length
        return torch.sum(weighted_x, dim=1) # shape: (batch_size, hidden_size)

class HybridTier2(nn.Module):
    def __init__(self, num_classes=7, lstm_hidden_size=128, dropout_rate=0.3):
        super(HybridTier2, self).__init__()
        
        # Input shape: (batch, 40, seq_len)
        
        # CNN Block
        self.conv1 = nn.Conv1d(40, 64, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(64)
        self.pool1 = nn.MaxPool1d(2)
        
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(128)
        self.pool2 = nn.MaxPool1d(2)
        
        # Bidirectional LSTM (lstm_hidden_size is tunable)
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=lstm_hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )
        
        # Bidirectional doubles the output size
        lstm_output_size = lstm_hidden_size * 2
        self.attention = AttentionPooling(lstm_output_size)
        
        # Fully Connected Block (dropout_rate is tunable)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc1 = nn.Linear(lstm_output_size, 256)
        self.fc2 = nn.Linear(256, num_classes)
        
    def forward(self, x):
        # x shape: (batch, 40, seq_len)
        
        # CNN
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        
        # Prepare for LSTM: swap channels and seq_len
        x = x.transpose(1, 2)  # Now (batch, seq_len_downsampled, 128)
        
        # LSTM
        lstm_out, _ = self.lstm(x)
        
        # Attention Pooling
        x = self.attention(lstm_out)
        
        # FC
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        
        # Softmax is omitted as it's included in CrossEntropyLoss
        return x

if __name__ == "__main__":
    model = HybridTier2()
    x = torch.randn(16, 40, 130)
    out = model(x)
    print("HybridTier2 output shape:", out.shape) # Expected (16, 8)
