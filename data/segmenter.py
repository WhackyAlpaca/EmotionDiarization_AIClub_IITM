import numpy as np


class AudioSegmenter:
    def __init__(self, chunk_duration_sec=3.0, stride_sec=1.5, sample_rate=16000):
        self.chunk_size = int(chunk_duration_sec * sample_rate)
        self.stride = int(stride_sec * sample_rate)
        self.sample_rate = sample_rate

    def segment_audio(self, audio_array, label_idx, language):
        segments = []
        audio_len = len(audio_array)

        if audio_len < self.chunk_size:
            padded = np.zeros(self.chunk_size, dtype=audio_array.dtype)
            padded[:audio_len] = audio_array
            segments.append({"audio": padded, "label_idx": label_idx, "language": language})
        else:
            start = 0
            while start + self.chunk_size <= audio_len:
                chunk = audio_array[start : start + self.chunk_size]
                segments.append({"audio": chunk, "label_idx": label_idx, "language": language})
                start += self.stride
            if start < audio_len:
                chunk = audio_array[-self.chunk_size :]
                segments.append({"audio": chunk, "label_idx": label_idx, "language": language})

        return segments
