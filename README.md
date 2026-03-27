# Emotion Diarization

Real-time speech emotion recognition using a causal pipeline: **ECAPA-TDNN** → **Causal Q-Former** → **CLAP-aligned Projection Head**. Trained on multilingual Indian speech data (Kannada, Tamil, Sanskrit, Marathi, Punjabi) with contrastive learning against CLAP text embeddings.

## Architecture

```
Raw Audio → ECAPA-TDNN (speaker encoder) → Causal Q-Former Bridge → Projection Head → CLAP embedding space
                                                                                              ↕ InfoNCE
                                                                               CLAP text embeddings per emotion
```

- **ECAPA-TDNN**: Pretrained speaker encoder fine-tuned for emotion-relevant features (from `speechbrain/spkrec-ecapa-voxceleb`)
- **Causal Q-Former**: Streaming-compatible transformer bridge with causal attention mask, producing fixed-size query representations
- **Projection Head**: 3-layer MLP mapping Q-Former output into the CLAP embedding space
- **CLAP**: `laion/clap-htsat-fused` used to generate frozen text embeddings for the 6 emotion classes

**Emotions**: HAPPY, SAD, ANGER, FEAR, DISGUST, SURPRISE

## Installation

```bash
chmod +x install.sh
./install.sh
```

Or install manually:

```bash
pip install speechtokenizer
pip install torchcodec==0.7.0
sudo apt-get update && sudo apt-get install -y ffmpeg
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu126
pip install transformers speechbrain
```

Additional Python dependencies:

```bash
pip install datasets librosa soundfile scikit-learn matplotlib seaborn tqdm
```

## Project Structure

```
emotion_diarization/
├── main.py                  # Entry point
├── config.py                # CONFIG dict, EMOTIONS, label2idx, set_seed
├── install.sh               # Dependency installation script
├── models/
│   ├── ecapa_encoder.py     # ECAPA-TDNN wrapper (SpeechBrain)
│   ├── qformer.py           # CausalQFormerBridge
│   └── projection.py        # EmotionProjectionHead
├── data/
│   ├── segmenter.py         # AudioSegmenter (overlapping chunks)
│   └── dataset.py           # MultilingualCausalAudioDataset + collate fn
├── training/
│   ├── loss.py              # InfoNCE contrastive loss
│   └── trainer.py           # Training loop, optimizer setup
└── utils/
    └── metrics.py           # MetricsTracker, confusion matrix plotting
```

## Configuration

Edit `config.py` to set dataset paths and hyperparameters. Dataset paths can also be set via environment variables:

```bash
export DATASET_KANNADA=/path/to/kannada
export DATASET_TAMIL=/path/to/tamil
export DATASET_SANSKRIT=/path/to/sanskrit
export DATASET_MARATHI=/path/to/marathi
export DATASET_PUNJABI=/path/to/punjabi
```

Set your Hugging Face token for downloading CLAP:

```bash
export HF_TOKEN=your_token_here
```

## Training

```bash
python main.py
```

Checkpoints are saved to `checkpoints/epoch_{n}.pt` after each epoch, with the best validation accuracy checkpoint saved to `checkpoints/best_model.pt`. Confusion matrix plots are saved to `plots/`.

## Key Hyperparameters

| Parameter | Default | Description |
|---|---|---|
| `batch_size` | 16 | Training batch size |
| `num_epochs` | 7 | Number of training epochs |
| `learning_rate` | 5e-5 | Base learning rate |
| `ecapa_lr_multiplier` | 0.1 | LR multiplier for ECAPA fine-tuning |
| `temperature` | 0.07 | InfoNCE temperature |
| `chunk_duration_sec` | 3.5 | Audio chunk length in seconds |
| `chunk_stride_sec` | 2.5 | Sliding window stride |
| `n_queries` | 32 | Q-Former query token count |
| `q_dim` | 768 | Q-Former hidden dimension |

## Dataset Format

Datasets must be HuggingFace `DatasetDict` with `train` and `test` splits saved to disk via `save_to_disk`. Each example should contain:
- `audio`: dict with `array` (numpy float32) and `sampling_rate` (int), or a `wav_path` field
- `style` or `emotion`: one of `HAPPY`, `SAD`, `ANGER`, `FEAR`, `DISGUST`, `SURPRISE`
- `language`: language identifier string (optional)
