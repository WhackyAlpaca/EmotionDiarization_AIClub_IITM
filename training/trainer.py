import os
import time
import torch
from tqdm.auto import tqdm

from training.loss import infonce_loss
from utils.metrics import MetricsTracker, plot_confusion_matrix


def build_optimizer(ecapa_encoder, qformer_bridge, projection_head, config):
    if config["use_pretrained_ecapa"]:
        ecapa_params = list(ecapa_encoder.parameters())
        new_params = list(qformer_bridge.parameters()) + list(projection_head.parameters())
        optimizer = torch.optim.AdamW(
            [
                {"params": ecapa_params, "lr": config["learning_rate"] * config["ecapa_lr_multiplier"]},
                {"params": new_params, "lr": config["learning_rate"]},
            ],
            weight_decay=config["weight_decay"],
        )
    else:
        optimizer = torch.optim.AdamW(
            list(ecapa_encoder.parameters())
            + list(qformer_bridge.parameters())
            + list(projection_head.parameters()),
            lr=config["learning_rate"],
            weight_decay=config["weight_decay"],
        )
    return optimizer


def train(
    ecapa_encoder,
    qformer_bridge,
    projection_head,
    emotion_embeds,
    train_loader,
    test_loader,
    optimizer,
    config,
    emotions,
    device,
):
    scaler = torch.amp.GradScaler(enabled=config["use_amp"])
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("plots", exist_ok=True)

    best_val_acc = 0.0

    for epoch in range(config["num_epochs"]):
        print(f"\n{'='*80}\nEPOCH {epoch + 1}/{config['num_epochs']}\n{'='*80}")

        qformer_bridge.train()
        projection_head.train()
        ecapa_encoder.train()
        train_metrics = MetricsTracker(len(emotions), emotions)

        for batch in tqdm(train_loader, desc="Training"):
            batch_start_time = time.time()
            audios = batch["audio"].to(device)
            labels = batch["label_idx"].to(device)
            acoustic_feats = ecapa_encoder(audios)
            with torch.amp.autocast("cuda", enabled=config["use_amp"]):
                _, q_pooled = qformer_bridge(acoustic_feats)
                audio_embeds = projection_head(q_pooled)
                loss, acc, logits = infonce_loss(audio_embeds, emotion_embeds, labels, config["temperature"])
                preds = logits.argmax(dim=1)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            batch_time = time.time() - batch_start_time
            train_metrics.update(preds, labels, loss.item(), batch["languages"], batch_time)

        train_results = train_metrics.print_summary("Train")

        qformer_bridge.eval()
        projection_head.eval()
        ecapa_encoder.eval()
        val_metrics = MetricsTracker(len(emotions), emotions)

        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Validation"):
                batch_start_time = time.time()
                audios = batch["audio"].to(device)
                labels = batch["label_idx"].to(device)
                acoustic_feats = ecapa_encoder(audios)
                _, q_pooled = qformer_bridge(acoustic_feats)
                audio_embeds = projection_head(q_pooled)
                loss, acc, logits = infonce_loss(audio_embeds, emotion_embeds, labels, config["temperature"])
                batch_time = time.time() - batch_start_time
                val_metrics.update(logits.argmax(dim=1), labels, loss.item(), batch["languages"], batch_time)

        val_results = val_metrics.print_summary("Validation")

        plot_confusion_matrix(train_results["confusion_matrix"], emotions, epoch, "Train")
        plot_confusion_matrix(val_results["confusion_matrix"], emotions, epoch, "Val")

        checkpoint = {
            "epoch": epoch,
            "ecapa_encoder_state": ecapa_encoder.state_dict(),
            "qformer_bridge_state": qformer_bridge.state_dict(),
            "projection_head_state": projection_head.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "emotion_embeds": emotion_embeds.cpu(),
            "config": config,
            "train_acc": train_results["accuracy"],
            "val_acc": val_results["accuracy"],
            "train_loss": train_results["loss"],
            "val_loss": val_results["loss"],
            "emotions": emotions,
            "label2idx": {e: i for i, e in enumerate(emotions)},
        }
        torch.save(checkpoint, f"checkpoints/epoch_{epoch}.pt")

        if val_results["accuracy"] > best_val_acc:
            best_val_acc = val_results["accuracy"]
            torch.save(checkpoint, "checkpoints/best_model.pt")
            print(f"New best model saved! Accuracy: {best_val_acc:.4f}")

    print(f"\nTraining finished! Best validation accuracy: {best_val_acc:.4f}")
