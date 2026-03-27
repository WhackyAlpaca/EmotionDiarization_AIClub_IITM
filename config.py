import os
import random
import numpy as np
import torch

EMOTIONS = ["HAPPY", "SAD", "ANGER", "FEAR", "DISGUST", "SURPRISE"]
label2idx = {lab: i for i, lab in enumerate(EMOTIONS)}

CONFIG = {
    "dataset_paths": {
        "kannada": os.environ.get("DATASET_KANNADA", "data/kannada"),
        "tamil": os.environ.get("DATASET_TAMIL", "data/tamil"),
        "sanskrit": os.environ.get("DATASET_SANSKRIT", "data/sanskrit"),
        "marathi": os.environ.get("DATASET_MARATHI", "data/marathi"),
        "punjabi": os.environ.get("DATASET_PUNJABI", "data/punjabi"),
    },
    "target_styles": {"HAPPY", "SAD", "ANGER", "FEAR", "DISGUST", "SURPRISE"},
    "clap_model_id": "laion/clap-htsat-fused",
    "clap_dim": 512,
    "ecapa_output_dim": 192,
    "n_queries": 32,
    "q_dim": 768,
    "hidden_dim": 1024,
    "n_heads": 8,
    "n_layers": 2,
    "dropout": 0.1,
    "temperature": 0.07,
    "batch_size": 16,
    "num_epochs": 7,
    "learning_rate": 5e-5,
    "ecapa_lr_multiplier": 0.1,
    "weight_decay": 1e-2,
    "use_amp": True,
    "use_pretrained_ecapa": True,
    "chunk_duration_sec": 3.5,
    "chunk_stride_sec": 2.5,
    "sample_rate": 16000,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "seed": 42,
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
