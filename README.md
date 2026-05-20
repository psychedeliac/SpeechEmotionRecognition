# Speech Emotion Recognition with Deep Learning

A deep learning project for detecting and classifying human emotions from voice audio. This system uses multi-tiered architectures combining CNNs, LSTMs, and attention mechanisms to achieve robust emotion recognition across 8 emotional classes.

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Model Architectures](#model-architectures)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [File Descriptions](#file-descriptions)
- [References](#references)

## Overview

This project implements a comprehensive pipeline for Speech Emotion Recognition (SER) using the RAVDESS dataset. The system recognizes 8 distinct emotions:
- Neutral, Calm, Happy, Sad, Angry, Fearful, Disgust, Surprised

The project includes:
- Data preprocessing and feature extraction (Mel Spectrograms, MFCCs)
- Multiple model architectures with hyperparameter tuning via Optuna
- Comprehensive evaluation metrics and visualization
- Interactive dashboard for inference

## Dataset

**RAVDESS** (Ryerson Audio-Visual Emotion Speech and Song Database)
- **Total Clips:** 1,440 audio files
- **Actors:** 24 professional actors (12 female, 12 male)
- **Emotions:** 8 classes with 2 intensities (normal, strong)
- **Sample Rate:** 16 kHz
- **Audio Duration:** ~3 seconds per clip

### Data Split Strategy
To prevent data leakage, an actor-stratified split is used:
- **Training:** Actors 1-17 (1,020 clips, ~71%)
- **Validation:** Actors 18-21 (240 clips, ~17%)
- **Test:** Actors 22-24 (180 clips, ~12%)

## Project Structure

```
SpeechRecognitionDetection/
├── README.md                          # Project documentation
├── requirements.txt                   # Python dependencies
├── optuna_all_trials.json            # Hyperparameter tuning results
├── optuna_strategy.md                # Tuning strategy documentation
├── implementation_plan.md            # Detailed implementation plan
├── training_phase_*.md               # Training phase documentation
├── evaluation_report_*.md            # Evaluation results
│
├── src/
│   ├── dataset.py                    # Dataset loading and preprocessing
│   ├── preprocess.py                 # Audio feature extraction
│   ├── train.py                      # Main training loop with Optuna
│   ├── evaluate.py                   # Evaluation metrics and visualization
│   ├── optuna_tune.py               # Optuna hyperparameter tuning
│   ├── retrain_*.py                 # Model retraining scripts
│   │
│   └── models/
│       ├── cnn_tier1.py             # Simple CNN architecture
│       └── hybrid_tier2.py          # CNN + Bi-LSTM with attention
│
├── data/
│   ├── Actor_01/ to Actor_24/       # RAVDESS audio files by actor
│   └── audio_speech_actors_01-24/   # Additional audio dataset
│
└── graphs/                           # Training/validation visualizations
```

## Model Architectures

### Tier 1: Simple CNN
A 3-layer 2D Convolutional Neural Network designed for Mel Spectrogram input.
- **Input:** Mel Spectrograms (128 bins × 130 frames)
- **Architecture:** Conv2D → BatchNorm → ReLU → MaxPool × 3 layers
- **Pooling:** Global Average Pooling
- **Output:** 8-class emotion classification

**Performance:**
- Test Accuracy: 38.89%
- Weighted F1-score: 0.3467
- UAR: 0.3750

### Tier 2: Hybrid CNN + Bi-LSTM with Attention
A sophisticated architecture combining convolutional feature extraction with recurrent temporal modeling.
- **Input:** MFCCs (40 coefficients × 130 frames)
- **Feature Extraction:** 1D CNN layers to capture local patterns
- **Temporal Modeling:** Bidirectional LSTM
- **Attention Mechanism:** Attention pooling to focus on salient features
- **Output:** 8-class emotion classification

**Key Features:**
- Bidirectional LSTM for capturing both forward and backward temporal context
- Attention pooling to automatically weight important time steps
- Class weighting to handle emotion imbalance

## Installation

### Prerequisites
- Python 3.8+
- pip or conda

### Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/psychedeliac/SpeechRecognitionDetection.git
   cd SpeechRecognitionDetection
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Prepare dataset:**
   - Download RAVDESS dataset from [official repository](https://zenodo.org/record/5196424)
   - Extract to `data/` directory maintaining the actor folder structure

## Usage

### 1. Preprocessing
Extract and normalize audio features:
```bash
python src/preprocess.py
```

### 2. Model Training with Hyperparameter Tuning
Train a model with automatic hyperparameter optimization:
```bash
python src/optuna_tune.py
```

### 3. Evaluate Model
Evaluate on test set and generate metrics:
```bash
python src/evaluate.py --model best_model_combined.pt
```

### 4. Visualization
Generate training curves:
```bash
python plot_loss.py
```

### 5. Interactive Dashboard
Launch the interactive inference dashboard:
```bash
python dashboard.py
```

## Results

### Best Model Performance
The optimized combined model achieves:
- **Test Accuracy:** Optimized through Optuna trials
- **Weighted F1-score:** Enhanced through hyperparameter tuning
- **Unweighted Average Recall (UAR):** Balanced across all emotions

### Hyperparameter Tuning
- **Framework:** Optuna
- **Optimization Metric:** Validation accuracy
- **Total Trials:** 22+
- **Search Space:** Learning rate, batch size, dropout, model architecture variants

### Training Phases
1. **Phase 1:** Baseline development with initial models
2. **Phase 2:** Data preprocessing and augmentation
3. **Phase 3:** Model architecture refinement
4. **Phase 4:** Hyperparameter tuning with Optuna
5. **Phase 5:** Evaluation and analysis

## File Descriptions

### Core Training Files
- `src/train.py` - Main training loop with optimizer, scheduler, and early stopping
- `src/optuna_tune.py` - Optuna optimization framework for hyperparameter tuning
- `src/evaluate.py` - Comprehensive evaluation with metrics and visualizations

### Data Files
- `src/dataset.py` - RAVDESS dataset loader with actor-stratified split
- `src/preprocess.py` - Audio loading, feature extraction, augmentation

### Models
- `src/models/cnn_tier1.py` - Simple CNN for Mel Spectrogram classification
- `src/models/hybrid_tier2.py` - Advanced CNN + Bi-LSTM with attention

### Model Checkpoints
- `best_model_*.pt` - Trained model weights
- `normalization_stats.pt` - Feature normalization parameters
- `training_history_*.json` - Training metrics per epoch

### Analysis & Documentation
- `optuna_all_trials.json` - Complete hyperparameter tuning history
- `optuna_strategy.md` - Tuning strategy and decisions
- `training_phase_*.md` - Detailed documentation per phase
- `evaluation_report_*.md` - Performance evaluation reports

## Key Features

✅ **Robust Data Split:** Actor-stratified split prevents data leakage
✅ **Feature Engineering:** Parallel extraction of Mel Spectrograms and MFCCs
✅ **Data Augmentation:** Noise injection, pitch shifting, time stretching (training only)
✅ **Hyperparameter Optimization:** Automatic tuning with Optuna
✅ **Advanced Architectures:** Hybrid models with attention mechanisms
✅ **Regularization:** Dropout, weight decay, early stopping, learning rate scheduling
✅ **Class Weighting:** Handles emotion class imbalance
✅ **Comprehensive Evaluation:** F1-score, UAR, confusion matrices, loss curves
✅ **Interactive Dashboard:** Gradio-based inference interface

## Technologies

- **PyTorch** - Deep learning framework
- **torchaudio** - Audio processing
- **librosa** - Audio feature extraction
- **scikit-learn** - Metrics and utilities
- **Optuna** - Hyperparameter optimization
- **Gradio** - Interactive interface
- **Matplotlib & Seaborn** - Visualization

## Requirements

See `requirements.txt` for complete dependencies:
- torch
- torchaudio
- librosa
- numpy
- scikit-learn
- gradio
- sounddevice
- openai-whisper
- matplotlib
- seaborn
- optuna

## Future Work

- Integration with chatbot for empathetic responses
- Real-time emotion detection from microphone input
- Ensemble methods combining multiple model architectures
- Multi-lingual emotion recognition
- Extended dataset support (CREMA-D, TESS, etc.)

## References

- Livingstone, S. R., & Russo, F. A. (2018). The Ryerson Audio-Visual Emotion Speech and Song Database. PLoS ONE, 13(5), e0196391.
- Busso, C., et al. (2008). IEMOCAP: Interactive Emotional Dyadic Motion Capture Database. Language Resources and Evaluation, 42(4), 335-359.

## License

MIT License - Feel free to use this project for research and educational purposes.

## Author

**psychedeliac** - Speech Emotion Recognition Developer

---

For questions or contributions, please open an issue or submit a pull request.
