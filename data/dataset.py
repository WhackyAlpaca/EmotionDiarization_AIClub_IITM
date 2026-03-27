import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm
import librosa
from datasets import load_from_disk, concatenate_datasets

from config import label2idx


def load_multilingual_datasets(dataset_paths, target_styles):
    train_datasets, test_datasets, lang_stats = [], [], {}
    for lang_name, path in dataset_paths.items():
        try:
            ds = load_from_disk(path)
            train_datasets.append(ds["train"])
            test_datasets.append(ds["test"])
            lang_stats[lang_name] = {"train": len(ds["train"]), "test": len(ds["test"])}
        except Exception as e:
            print(f"Error loading {lang_name}: {e}")
    combined_train = concatenate_datasets(train_datasets)
    combined_test = concatenate_datasets(test_datasets)
    return combined_train, combined_test, lang_stats


class MultilingualCausalAudioDataset(Dataset):
    def __init__(self, hf_dataset_split, segmenter, target_sr=16000):
        self.ds = hf_dataset_split
        self.sr = target_sr
        self.segmenter = segmenter
        self.segments = []

        for idx in tqdm(range(len(self.ds))):
            item = self.ds[int(idx)]
            if "audio" in item and item["audio"] is not None:
                arr, sr = item["audio"]["array"], item["audio"]["sampling_rate"]
            else:
                import soundfile as sf
                arr, sr = sf.read(item.get("wav_path"))
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            arr = arr.astype(np.float32)
            if sr != self.sr:
                arr = librosa.resample(arr, orig_sr=sr, target_sr=self.sr)
            label = item.get("style") or item.get("emotion")
            if label not in label2idx:
                continue
            label_idx = label2idx[label]
            language = item.get("language", "unknown")
            segments = self.segmenter.segment_audio(arr, label_idx, language)
            self.segments.extend(segments)

    def __len__(self):
        return len(self.segments)

    def __getitem__(self, idx):
        return self.segments[idx]


def collate_fn_causal(batch):
    return {
        "audio": torch.stack([torch.tensor(b["audio"], dtype=torch.float32) for b in batch]),
        "label_idx": torch.LongTensor([b["label_idx"] for b in batch]),
        "languages": [b["language"] for b in batch],
    }
