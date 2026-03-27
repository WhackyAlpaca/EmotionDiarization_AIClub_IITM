import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoProcessor, ClapModel

from config import CONFIG, EMOTIONS, label2idx, set_seed
from data import AudioSegmenter, MultilingualCausalAudioDataset, collate_fn_causal, load_multilingual_datasets
from models import ECAPAEncoder, CausalQFormerBridge, EmotionProjectionHead
from training import train, build_optimizer

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def build_clap_text_embeddings(clap_model_id, texts, device):
    hf_token = os.environ.get("HF_TOKEN")
    processor = AutoProcessor.from_pretrained(clap_model_id, use_auth_token=hf_token)
    clap = ClapModel.from_pretrained(clap_model_id, use_auth_token=hf_token).to(device).eval()
    with torch.no_grad():
        tok_inputs = processor(text=texts, padding=True, return_tensors="pt")
        for k in tok_inputs:
            tok_inputs[k] = tok_inputs[k].to(device)
        emb = clap.get_text_features(**tok_inputs)
        emb = F.normalize(emb, dim=-1)
    return emb


def main():
    set_seed(CONFIG["seed"])
    device = torch.device(CONFIG["device"])
    print(f"Device: {device}")

    combined_train, combined_test, lang_stats = load_multilingual_datasets(
        CONFIG["dataset_paths"], CONFIG["target_styles"]
    )
    for lang, stats in lang_stats.items():
        print(f"  {lang}: {stats}")

    segmenter = AudioSegmenter(
        CONFIG["chunk_duration_sec"],
        CONFIG["chunk_stride_sec"],
        CONFIG["sample_rate"],
    )

    print("Creating training dataset...")
    train_ds = MultilingualCausalAudioDataset(combined_train, segmenter)
    print("Creating test dataset...")
    test_ds = MultilingualCausalAudioDataset(combined_test, segmenter)

    train_loader = DataLoader(
        train_ds, batch_size=CONFIG["batch_size"], shuffle=True, num_workers=2, collate_fn=collate_fn_causal
    )
    test_loader = DataLoader(
        test_ds, batch_size=CONFIG["batch_size"], shuffle=False, num_workers=2, collate_fn=collate_fn_causal
    )

    emotion_embeds = build_clap_text_embeddings(CONFIG["clap_model_id"], EMOTIONS, device)

    ecapa_encoder = ECAPAEncoder(CONFIG, device, load_pretrained=CONFIG["use_pretrained_ecapa"])

    qformer_bridge = CausalQFormerBridge(
        ecapa_dim=CONFIG["ecapa_output_dim"],
        n_queries=CONFIG["n_queries"],
        q_dim=CONFIG["q_dim"],
        hidden_dim=CONFIG["hidden_dim"],
        n_heads=CONFIG["n_heads"],
        n_layers=CONFIG["n_layers"],
        dropout=CONFIG["dropout"],
    ).to(device)

    projection_head = EmotionProjectionHead(
        CONFIG["q_dim"], 512, CONFIG["clap_dim"], CONFIG["dropout"]
    ).to(device)

    n_gpus = torch.cuda.device_count()
    if n_gpus > 1:
        print(f"Using {n_gpus} GPUs with DataParallel")
        qformer_bridge = torch.nn.DataParallel(qformer_bridge)
        projection_head = torch.nn.DataParallel(projection_head)

    optimizer = build_optimizer(ecapa_encoder, qformer_bridge, projection_head, CONFIG)

    train(
        ecapa_encoder,
        qformer_bridge,
        projection_head,
        emotion_embeds,
        train_loader,
        test_loader,
        optimizer,
        CONFIG,
        EMOTIONS,
        device,
    )


if __name__ == "__main__":
    main()
