import torch
import torch.nn as nn
from speechbrain.pretrained import EncoderClassifier


class ECAPAEncoder(nn.Module):
    def __init__(self, config, device, load_pretrained=True):
        super().__init__()
        self.device = device
        self.config = config

        if load_pretrained:
            self.ecapa = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir="pretrained_models/ecapa",
                run_opts={"device": str(self.device)},
            )
        self.ecapa.train()

    def forward(self, wave):
        wave = wave.to(self.device)
        with torch.set_grad_enabled(self.training):
            emb = self.ecapa.encode_batch(wave)
        return emb
