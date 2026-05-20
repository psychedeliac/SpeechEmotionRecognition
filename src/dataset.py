import os
import glob
import numpy as np

# Emotion mapping for reference (7 classes after merging Neutral and Calm)
# NOTE: CREMA-D has no 'calm' or 'surprised'. Calm merges into neutral (0).
#       Surprised (6) is RAVDESS-only.
EMOTION_MAP = {
    0: 'neutral/calm',
    1: 'happy',
    2: 'sad',
    3: 'angry',
    4: 'fearful',
    5: 'disgust',
    6: 'surprised'
}

# CREMA-D emotion code -> class index (matches RAVDESS schema above)
CREMAD_EMOTION_MAP = {
    'ANG': 3,
    'DIS': 5,
    'FEA': 4,
    'HAP': 1,
    'NEU': 0,
    'SAD': 2,
}

def parse_ravdess_filename(filepath):
    """
    Parses the RAVDESS filename to extract the emotion and actor ID.
    Filename example: 03-01-06-01-02-01-12.wav
    """
    filename = os.path.basename(filepath)
    name_without_ext = os.path.splitext(filename)[0]
    parts = name_without_ext.split('-')
    
    if len(parts) != 7:
        return None, None
        
    # Emotion is at index 2 (0-indexed). 01=neutral, 02=calm, 03=happy...
    emotion_code = int(parts[2])
    
    # Merge 01 (neutral) and 02 (calm) into index 0
    if emotion_code <= 2:
        emotion_idx = 0
    else:
        # Shift others (03 becomes 1, 04 becomes 2, etc.)
        emotion_idx = emotion_code - 2
    
    # Actor is at index 6
    actor_id = int(parts[6])
    
    return emotion_idx, actor_id

def create_stratified_splits(data_dir):
    """
    Splits the RAVDESS dataset based on actors to avoid data leakage:
    Train: actors 1-17
    Val: actors 18-21
    Test: actors 22-24
    """
    train_data, val_data, test_data = [], [], []
    
    # Use glob to find all .wav files in Actor_* subdirectories
    wav_files = glob.glob(os.path.join(data_dir, 'Actor_*', '*.wav'))
    
    for filepath in wav_files:
        emotion, actor = parse_ravdess_filename(filepath)
        
        if emotion is None or actor is None:
            continue
            
        record = {
            'filepath': filepath,
            'emotion': emotion,
            'actor': actor
        }
        
        if 1 <= actor <= 17:
            train_data.append(record)
        elif 18 <= actor <= 21:
            val_data.append(record)
        elif 22 <= actor <= 24:
            test_data.append(record)
            
    return train_data, val_data, test_data


def parse_cremad_filename(filepath):
    """
    Parses a CREMA-D filename to extract emotion label and actor ID.
    Filename format: <actorID>_<sentence>_<emotion>_<intensity>.wav
    Example: 1001_DFA_ANG_XX.wav
    Actor IDs range from 1001 to 1091 (91 actors).
    """
    filename = os.path.basename(filepath)
    name_without_ext = os.path.splitext(filename)[0]
    parts = name_without_ext.split('_')

    if len(parts) < 3:
        return None, None

    try:
        actor_id = int(parts[0])  # e.g. 1001
    except ValueError:
        return None, None

    emotion_code = parts[2].upper()  # e.g. 'ANG'
    emotion_idx = CREMAD_EMOTION_MAP.get(emotion_code, None)

    if emotion_idx is None:
        return None, None

    return emotion_idx, actor_id


def load_cremad_data(cremad_dir):
    """
    Loads CREMA-D audio files from <cremad_dir>/AudioWAV/ and splits by actor ID:
      Train : actors 1001-1072  (72 actors)
      Val   : actors 1073-1082  (10 actors)
      Test  : actors 1083-1091  ( 9 actors)
    Returns three lists of dicts with keys 'filepath', 'emotion', 'actor'.
    """
    audio_dir = os.path.join(cremad_dir, 'AudioWAV')
    wav_files = glob.glob(os.path.join(audio_dir, '*.wav'))

    train_data, val_data, test_data = [], [], []

    for filepath in wav_files:
        emotion, actor_id = parse_cremad_filename(filepath)
        if emotion is None or actor_id is None:
            continue

        record = {'filepath': filepath, 'emotion': emotion, 'actor': actor_id}

        if 1001 <= actor_id <= 1072:
            train_data.append(record)
        elif 1073 <= actor_id <= 1082:
            val_data.append(record)
        elif 1083 <= actor_id <= 1091:
            test_data.append(record)

    return train_data, val_data, test_data


def combine_datasets(*split_tuples):
    """
    Merges multiple (train, val, test) tuples into a single combined tuple.
    Usage:
        ravdess_splits = create_stratified_splits(ravdess_dir)
        cremad_splits  = load_cremad_data(cremad_dir)
        train, val, test = combine_datasets(ravdess_splits, cremad_splits)
    """
    combined_train, combined_val, combined_test = [], [], []
    for train, val, test in split_tuples:
        combined_train.extend(train)
        combined_val.extend(val)
        combined_test.extend(test)
    return combined_train, combined_val, combined_test


if __name__ == "__main__":
    # Test the splitting logic
    data_dir    = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
    cremad_dir  = os.path.join(data_dir, 'crema d')

    ravdess_splits = create_stratified_splits(data_dir)
    cremad_splits  = load_cremad_data(cremad_dir)
    train_data, val_data, test_data = combine_datasets(ravdess_splits, cremad_splits)

    print(f"=== RAVDESS ===")
    print(f"  Train: {len(ravdess_splits[0])} | Val: {len(ravdess_splits[1])} | Test: {len(ravdess_splits[2])}")
    print(f"=== CREMA-D ===")
    print(f"  Train: {len(cremad_splits[0])} | Val: {len(cremad_splits[1])} | Test: {len(cremad_splits[2])}")
    print(f"=== COMBINED ===")
    print(f"  Train: {len(train_data)} | Val: {len(val_data)} | Test: {len(test_data)}")
