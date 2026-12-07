"""
Dataset wrapper with optional random modality dropout.

dropout_prob controls the training-time intervention being studied:
  0.0  -> baseline (variant A), all modalities always present
  >0.0 -> each modality is independently zeroed with this probability
          (variant B), forcing the fusion head to cope with missing inputs.
"""
import random
import torch
from torch.utils.data import Dataset


class MOSEIDataset(Dataset):
    def __init__(self, samples, dropout_prob=0.0, train=True):
        self.samples = samples
        self.dropout_prob = dropout_prob
        self.train = train

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        text = torch.tensor(s["text"])
        audio = torch.tensor(s["audio"])
        video = torch.tensor(s["video"])
        label = torch.tensor(s["label"], dtype=torch.float32)

        if self.train and self.dropout_prob > 0:
            if random.random() < self.dropout_prob:
                text = torch.zeros_like(text)
            if random.random() < self.dropout_prob:
                audio = torch.zeros_like(audio)
            if random.random() < self.dropout_prob:
                video = torch.zeros_like(video)

        return text, audio, video, label
