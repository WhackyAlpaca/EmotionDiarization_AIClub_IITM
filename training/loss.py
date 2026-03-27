import torch
import torch.nn.functional as F


def infonce_loss(audio_embeds, emotion_embeds, labels, temperature=0.07):
    logits = torch.matmul(audio_embeds, emotion_embeds.T) / temperature
    loss = F.cross_entropy(logits, labels)
    preds = torch.argmax(logits, dim=1)
    accuracy = (preds == labels).float().mean().item()
    return loss, accuracy, logits
