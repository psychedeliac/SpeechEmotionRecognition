# Speech Emotion Recognition with Empathetic Chatbot

The goal of this project is to build an AI system that detects human emotion from voice audio. The project is split into 6 phases. Based on your instructions, we will focus on Phases 1 through 5 initially, which cover data setup, preprocessing, model building, tuning, and evaluation. We will tackle Phase 6 (Chatbot Integration) once the evaluation of the models is complete.

## User Review Required

> [!IMPORTANT]
> The current workspace `c:\Users\wasay\DL Project` is completely empty. We will need the RAVDESS dataset to proceed. 

## Open Questions

> [!WARNING]
> 1. **RAVDESS Dataset**: Do you already have the dataset downloaded locally that you can move into the `c:\Users\wasay\DL Project\data` directory? If not, would you like me to write a script to download it automatically?
> 2. **Environment Setup**: Do you prefer to use a virtual environment (like `venv` or `conda`) for installing the dependencies? Should I go ahead and set up a Python `venv` and install the requirements?

## Proposed Changes

We will set up the project structure modularly to support the different phases smoothly.

### Project Structure Setup

#### [NEW] [requirements.txt](file:///c:/Users/wasay/DL%20Project/requirements.txt)
- Contains all required dependencies: `torch`, `torchaudio`, `librosa`, `numpy`, `scikit-learn`, `gradio`, `sounddevice`, `openai-whisper`, `matplotlib`, `seaborn`, `optuna`.

#### [NEW] [src/dataset.py](file:///c:/Users/wasay/DL%20Project/src/dataset.py)
- **Phase 1 (Dataset Setup)**: Functions to parse the RAVDESS filenames, extract emotion labels and actor IDs, and perform the actor-stratified split (Train: 1–17, Val: 18–21, Test: 22–24) to prevent data leakage.

#### [NEW] [src/preprocess.py](file:///c:/Users/wasay/DL%20Project/src/preprocess.py)
- **Phase 2 (Preprocessing)**: Functions to load audio at 22,050 Hz (mono), trim silence, apply fixed-length padding/truncation (3 seconds), extract MFCCs and Mel Spectrograms in parallel, and apply augmentation (noise, pitch shift, time stretch) only to the training set. It will also handle normalization based on training statistics.

#### [NEW] [src/models/cnn_tier1.py](file:///c:/Users/wasay/DL%20Project/src/models/cnn_tier1.py)
- **Phase 3 (Tier 1 Model)**: The CNN model architecture designed to take Mel Spectrograms as input.

#### [NEW] [src/models/hybrid_tier2.py](file:///c:/Users/wasay/DL%20Project/src/models/hybrid_tier2.py)
- **Phase 3 (Tier 2 Model)**: The CNN + Bidirectional LSTM hybrid model architecture with attention pooling, taking MFCCs as input.

#### [NEW] [src/train.py](file:///c:/Users/wasay/DL%20Project/src/train.py)
- **Phase 4 (Training & Tuning)**: The main training loop with Optuna for hyperparameter optimization, early stopping, learning rate scheduling (ReduceLROnPlateau), gradient clipping, and class weighting.

#### [NEW] [src/evaluate.py](file:///c:/Users/wasay/DL%20Project/src/evaluate.py)
- **Phase 5 (Evaluation)**: Scripts to calculate Weighted F1-score, Unweighted Average Recall (UAR), plot the confusion matrix, and generate training vs validation loss curves.

## Verification Plan

### Automated Tests
- **Data Integrity**: Verify the stratified split yields approximately 1,020 training clips, 240 validation clips, and 180 test clips, with no overlapping actors between splits.
- **Preprocessing Checks**: Verify that the output tensors match the expected shapes (e.g., MFCCs: `(batch, 40, 130)`, Mel Spectrograms: `(batch, 1, 128, 130)`).
- **Training Sanity Check**: Run `src/train.py` on a tiny subset of the data (or for just 1-2 epochs) to ensure the forward and backward passes execute without runtime errors and loss decreases.

### Manual Verification
- Once the best model is trained, evaluate the confusion matrix and loss curves to ensure the model isn't overfitting and handles difficult classes as expected.
