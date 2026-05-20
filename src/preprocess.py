import os
import numpy as np
import librosa
import torch
from torch.utils.data import Dataset

class RAVDESSDataset(Dataset):
    def __init__(self, data_list, is_train=False, mean_mel=None, std_mel=None, mean_mfcc=None, std_mfcc=None):
        """
        data_list: list of dicts with 'filepath' and 'emotion'
        """
        self.data_list = data_list
        self.is_train = is_train
        
        # Normalization stats
        self.mean_mel = mean_mel
        self.std_mel = std_mel
        self.mean_mfcc = mean_mfcc
        self.std_mfcc = std_mfcc

        self.sr = 22050
        self.target_length = self.sr * 3 # 66,150 samples

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        filepath = self.data_list[idx]['filepath']
        emotion = self.data_list[idx]['emotion']
        
        # Step 1: Load and standardize
        y, _ = librosa.load(filepath, sr=self.sr, mono=True)
        
        # Step 2: Trim silence
        y, _ = librosa.effects.trim(y, top_db=20)
        
        # Apply augmentation randomly (training only)
        if self.is_train:
            # 1. Add Gaussian noise (50% chance)
            if np.random.random() < 0.5:
                noise_level = np.random.uniform(0.001, 0.008)
                y = y + np.random.randn(len(y)) * noise_level

            # 2. Pitch shift ±1-2 semitones (50% chance)
            if np.random.random() < 0.5:
                steps = np.random.choice([-2, -1, 1, 2])
                y = librosa.effects.pitch_shift(y=y, sr=self.sr, n_steps=steps)

            # 3. Time stretch 90-110% speed (50% chance)
            if np.random.random() < 0.5:
                rate = np.random.uniform(0.9, 1.1)
                y = librosa.effects.time_stretch(y=y, rate=rate)

            # 4. Time shift: roll the audio forward/backward by up to 0.5s (50% chance)
            if np.random.random() < 0.5:
                shift_samples = int(np.random.uniform(-0.5, 0.5) * self.sr)
                y = np.roll(y, shift_samples)

        # Step 3: Fixed-length padding/truncation
        if len(y) < self.target_length:
            y = np.pad(y, (0, self.target_length - len(y)))
        else:
            y = y[:self.target_length]
            
        # Step 4: Extract two features in parallel
        # MFCC
        mfcc = librosa.feature.mfcc(y=y, sr=self.sr, n_mfcc=40) # shape (40, ~130)
        
        # Mel Spectrogram
        mel = librosa.feature.melspectrogram(y=y, sr=self.sr, n_mels=128)
        mel_db = librosa.power_to_db(mel, ref=np.max) # shape (128, ~130)
        
        # Add channel dimension for CNN
        mel_db = np.expand_dims(mel_db, axis=0) # shape (1, 128, ~130)
        
        # Convert to tensors
        mfcc_tensor = torch.tensor(mfcc, dtype=torch.float32)
        mel_tensor = torch.tensor(mel_db, dtype=torch.float32)
        
        # Step 5: Normalize (using provided stats)
        if self.mean_mfcc is not None and self.std_mfcc is not None:
            mfcc_tensor = (mfcc_tensor - self.mean_mfcc) / (self.std_mfcc + 1e-8)
            
        if self.mean_mel is not None and self.std_mel is not None:
            mel_tensor = (mel_tensor - self.mean_mel) / (self.std_mel + 1e-8)
            
        return {
            'mfcc': mfcc_tensor,
            'mel': mel_tensor,
            'label': torch.tensor(emotion, dtype=torch.long)
        }

def compute_normalization_stats(train_data_list):
    """
    Computes mean and std over the training dataset for normalization.
    Extracts features without augmentation to compute true stats.
    Saves to disk to avoid recomputing.
    """
    stats_file = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'normalization_stats.pt'))
    if os.path.exists(stats_file):
        print(f"Loading cached normalization stats from {stats_file}", flush=True)
        return torch.load(stats_file)
        
    print("Computing normalization stats on training set. This may take a moment...", flush=True)
    mel_list = []
    mfcc_list = []
    
    sr = 22050
    target_length = sr * 3
    
    from tqdm import tqdm
    for i, item in enumerate(tqdm(train_data_list, desc="Computing Stats")):
        y, _ = librosa.load(item['filepath'], sr=sr, mono=True)
        y, _ = librosa.effects.trim(y, top_db=20)
        
        if len(y) < target_length:
            y = np.pad(y, (0, target_length - len(y)))
        else:
            y = y[:target_length]
            
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        mel_db = np.expand_dims(mel_db, axis=0)
        
        mfcc_list.append(mfcc)
        mel_list.append(mel_db)
            
    all_mfcc = np.stack(mfcc_list) # (N, 40, T)
    all_mel = np.stack(mel_list)   # (N, 1, 128, T)
    
    # Compute stats. 
    # MFCC shape: (N, 40, T). Mean over N and T -> shape (40, 1)
    mean_mfcc = all_mfcc.mean(axis=(0, 2), keepdims=True).squeeze(0)
    std_mfcc = all_mfcc.std(axis=(0, 2), keepdims=True).squeeze(0)
    
    # Mel shape: (N, 1, 128, T). Mean over N and T -> shape (1, 128, 1)
    mean_mel = all_mel.mean(axis=(0, 3), keepdims=True).squeeze(0)
    std_mel = all_mel.std(axis=(0, 3), keepdims=True).squeeze(0)
    
    stats = {
        'mean_mfcc': torch.tensor(mean_mfcc, dtype=torch.float32),
        'std_mfcc': torch.tensor(std_mfcc, dtype=torch.float32),
        'mean_mel': torch.tensor(mean_mel, dtype=torch.float32),
        'std_mel': torch.tensor(std_mel, dtype=torch.float32)
    }
    
    torch.save(stats, stats_file)
    print(f"Stats computed and cached to {stats_file}", flush=True)
    return stats

if __name__ == "__main__":
    from dataset import create_stratified_splits
    import os
    
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
    train_data, val_data, test_data = create_stratified_splits(data_dir)
    
    print("Testing compute_normalization_stats on a small subset (10 clips)...")
    stats = compute_normalization_stats(train_data[:10])
    print("Stats computed successfully!")
    print(f"MFCC mean shape: {stats['mean_mfcc'].shape}")
    print(f"Mel mean shape: {stats['mean_mel'].shape}")
