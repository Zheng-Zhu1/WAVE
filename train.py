from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader

from seemts.data import MultiviewDataset, load_dataset, normalize_mts
from seemts.metrics import cluster_embeddings, find_cluster_representatives, gate_diagnostics
from seemts.models import SeeMTS
from seemts.trainer import Trainer
from seemts.utils import load_config, resolve_device, save_json, set_seed
from seemts.waveform import WaveformRenderer


def parse_args():
    parser = argparse.ArgumentParser(description="Train numerical--visual MTS clustering")
    parser.add_argument("--config", required=True, help="Path to a YAML experiment config")
    parser.add_argument("--seed", type=int, help="Override the configured seed")
    parser.add_argument("--epochs", type=int, help="Override training epochs")
    parser.add_argument("--device", help="Override device, e.g. cuda:0 or cpu")
    parser.add_argument("--pairing", choices=["correct", "shuffled"], help="Cross-view pairing control")
    parser.add_argument("--output-dir", help="Override the configured output directory")
    parser.add_argument(
        "--no-checkpoint", action="store_true", help="Skip saving the large model checkpoint"
    )
    parser.add_argument("--lambda-cross-modal", type=float)
    parser.add_argument("--lambda-temporal", type=float)
    parser.add_argument("--lambda-fusion", type=float)
    parser.add_argument("--lambda-variance", type=float)
    parser.add_argument(
        "--fusion-mode", choices=["learned", "equal_average", "interaction_residual"]
    )
    parser.add_argument(
        "--fusion-objective", choices=["alignment", "fused_temporal"]
    )
    parser.add_argument("--ema-decay", type=float)
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
    if args.epochs is not None:
        config["train"]["epochs"] = args.epochs
    if args.device is not None:
        config["device"] = args.device
    if args.pairing is not None:
        config["train"]["pairing"] = args.pairing
    if args.output_dir is not None:
        config["output_dir"] = args.output_dir
    if args.no_checkpoint:
        config["train"]["save_checkpoint"] = False
    if args.fusion_mode is not None:
        config["model"]["fusion_mode"] = args.fusion_mode
    if args.fusion_objective is not None:
        config["train"]["fusion_objective"] = args.fusion_objective
    if args.ema_decay is not None:
        config["train"]["ema_decay"] = args.ema_decay
    loss_overrides = {
        "lambda_cross_modal": args.lambda_cross_modal,
        "lambda_temporal": args.lambda_temporal,
        "lambda_fusion": args.lambda_fusion,
        "lambda_variance": args.lambda_variance,
    }
    for key, value in loss_overrides.items():
        if value is not None:
            config["train"][key] = value

    set_seed(int(config["seed"]))
    device = resolve_device(config.get("device", "auto"))
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading {config['data']['name']}...")
    raw = load_dataset(config["data"])
    x = normalize_mts(raw.x, config["data"].get("normalize", "per_channel"))
    n_samples = len(x)
    print(f"samples={n_samples} length={x.shape[1]} channels={x.shape[2]} device={device}")

    # Adaptive epochs: small datasets benefit from more training iterations
    if args.epochs is None and config["train"].get("auto_epochs", True):
        adaptive_epochs = max(100, min(200, 5000 // n_samples))
        config["train"]["epochs"] = adaptive_epochs
        print(f"Adaptive epochs: {config['train']['epochs']} (based on {n_samples} samples)")

    # Adaptive batch size: ensure at least 2 batches
    bs = int(config["data"].get("batch_size", 32))
    if n_samples < bs * 2:
        bs = max(4, n_samples // 2)
        config["data"]["batch_size"] = bs
        print(f"Adaptive batch size: {bs} (small dataset)")

    # Save the fully resolved configuration after adaptive values are applied.
    with (output_dir / "config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    model = SeeMTS(input_channels=x.shape[2], config=config["model"])
    renderer = WaveformRenderer(
        config["waveform"], config["data"]["name"], x, preprocess=model.clip_preprocess
    )
    print("Preparing deterministic waveform cache...")
    renderer.ensure_cache()
    if config["train"].get("pairing", "correct") == "shuffled":
        visual_indices = np.random.default_rng(int(config["seed"])).permutation(len(x))
        print("Using deliberately shuffled numerical--visual pairs (control run).")
    else:
        visual_indices = None
    dataset = MultiviewDataset(x, renderer.load, visual_indices=visual_indices)
    loader = DataLoader(
        dataset,
        batch_size=int(config["data"].get("batch_size", 32)),
        shuffle=True,
        num_workers=int(config["data"].get("num_workers", 0)),
        pin_memory=device.type == "cuda",
        drop_last=False,
    )
    eval_loader = DataLoader(
        dataset,
        batch_size=int(config["data"].get("batch_size", 32)),
        shuffle=False,
        num_workers=int(config["data"].get("num_workers", 0)),
        pin_memory=device.type == "cuda",
    )

    trainer = Trainer(model, config["train"], device, output_dir)
    history = trainer.fit(loader)
    embeddings = trainer.embed(eval_loader)
    labels = raw.y
    if labels is not None:
        encoded_labels = LabelEncoder().fit_transform(labels)
    else:
        encoded_labels = None

    requested_k = config["clustering"].get("n_clusters", "auto")
    if requested_k == "auto":
        if encoded_labels is None:
            raise ValueError("Set clustering.n_clusters when y.npy is unavailable")
        n_clusters = len(np.unique(encoded_labels))
    else:
        n_clusters = int(requested_k)

    # ----- fused (full model) -----
    prediction, metrics, centroids, scaled_fused, scaler = cluster_embeddings(
        embeddings["fused"],
        n_clusters=n_clusters,
        seed=int(config["seed"]),
        n_init=int(config["clustering"].get("n_init", 20)),
        labels=encoded_labels,
        return_details=True,
    )
    ablation = {"full": metrics}

    # ----- time only ablation -----
    _, time_metrics, _ = cluster_embeddings(
        embeddings["time"],
        n_clusters=n_clusters,
        seed=int(config["seed"]),
        n_init=int(config["clustering"].get("n_init", 20)),
        labels=encoded_labels,
    )
    ablation["time_only"] = time_metrics

    # ----- visual only ablation -----
    _, visual_metrics, _ = cluster_embeddings(
        embeddings["visual"],
        n_clusters=n_clusters,
        seed=int(config["seed"]),
        n_init=int(config["clustering"].get("n_init", 20)),
        labels=encoded_labels,
    )
    ablation["visual_only"] = visual_metrics

    # ----- simple fusion controls and gate health -----
    _, gated_pre_refine_metrics, _ = cluster_embeddings(
        embeddings["gated_pre_refine"],
        n_clusters=n_clusters,
        seed=int(config["seed"]),
        n_init=int(config["clustering"].get("n_init", 20)),
        labels=encoded_labels,
    )
    ablation["gated_pre_refine"] = gated_pre_refine_metrics
    equal_average = embeddings["time"] + embeddings["visual"]
    equal_average /= np.maximum(np.linalg.norm(equal_average, axis=1, keepdims=True), 1e-12)
    _, average_metrics, _ = cluster_embeddings(
        equal_average,
        n_clusters=n_clusters,
        seed=int(config["seed"]),
        n_init=int(config["clustering"].get("n_init", 20)),
        labels=encoded_labels,
    )
    ablation["equal_average"] = average_metrics
    _, concat_metrics, _ = cluster_embeddings(
        np.concatenate([embeddings["time"], embeddings["visual"]], axis=1),
        n_clusters=n_clusters,
        seed=int(config["seed"]),
        n_init=int(config["clustering"].get("n_init", 20)),
        labels=encoded_labels,
    )
    ablation["aligned_concat"] = concat_metrics
    gate_health = gate_diagnostics(
        embeddings["gate"],
        collapse_threshold=float(config["train"].get("gate_collapse_std", 0.02)),
    )
    gate_health["refine_scale"] = float(model.fusion.refine_scale.detach().cpu())
    gate_health["fusion_mode"] = model.fusion.mode
    gate_health["full_minus_gated_pre_refine"] = {
        key: float(metrics[key] - gated_pre_refine_metrics[key])
        for key in metrics.keys() & gated_pre_refine_metrics.keys()
    }
    save_json(gate_health, output_dir / "fusion_diagnostics.json")
    if gate_health["collapsed"] and model.fusion.mode == "learned":
        print(
            "WARNING: fusion gate is nearly constant "
            f"(mean={gate_health['mean']:.4f}, std={gate_health['std']:.4f}). "
            "Compare full against equal_average before claiming adaptive fusion."
        )

    # ----- cluster representatives (interpretability) -----
    reps = find_cluster_representatives(scaled_fused, prediction, centroids)
    rep_dir = output_dir / "representatives"
    rep_dir.mkdir(parents=True, exist_ok=True)
    for entry in reps:
        img = renderer.render_representative(entry["index"], entry["cluster"])
        img.save(rep_dir / f"cluster_{entry['cluster']:02d}.png")
    save_json(reps, rep_dir / "representatives.json")
    print(f"Saved {len(reps)} cluster representative waveforms → {rep_dir}")

    np.savez_compressed(
        output_dir / "embeddings.npz",
        time=embeddings["time"],
        visual=embeddings["visual"],
        gated_pre_refine=embeddings["gated_pre_refine"],
        fused=embeddings["fused"],
        gate=embeddings["gate"],
        scaled_fused=scaled_fused,
        scaler_mean=scaler.mean_,
        scaler_scale=scaler.scale_,
        centroids=centroids,
        labels=np.array([]) if encoded_labels is None else encoded_labels,
        predictions=prediction,
        n_clusters=np.array(n_clusters),
        seed=np.array(int(config["seed"])),
    )
    save_json({"history": history, "ablation": ablation}, output_dir / "history.json")
    save_json(metrics, output_dir / "metrics.json")
    save_json(ablation, output_dir / "ablation.json")
    print("=" * 55)
    print(f"{'Ablation':<14} {'ACC':>8} {'NMI':>8} {'ARI':>8}")
    print("-" * 55)
    for name, m in ablation.items():
        acc_str = f"{m.get('acc', 0):.4f}" if 'acc' in m else "N/A"
        nmi_str = f"{m.get('nmi', 0):.4f}" if 'nmi' in m else "N/A"
        ari_str = f"{m.get('ari', 0):.4f}" if 'ari' in m else "N/A"
        print(f"{name:<14} {acc_str:>8} {nmi_str:>8} {ari_str:>8}")
    print("=" * 55)


if __name__ == "__main__":
    main()
