"""Train, select on validation, and evaluate three SMS classifiers."""

import argparse
import copy
import json
import os
import platform
import random
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import joblib
import numpy as np
import sklearn
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.pipeline import FeatureUnion
from torch import nn

from prepare import build_vocabulary, encode, load_corpus
from textcnn import TextCNN


MAX_LENGTH = 64
MAX_VOCAB = 10000
LR = 0.001
WEIGHT_DECAY = 0.01
BATCH_SIZE = 64
MAX_EPOCHS = 24
PATIENCE = 5
SEEDS = (42, 43, 44)


def metrics(labels, scores):
    preds = (scores >= 0.5).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "average_precision": float(average_precision_score(labels, scores)),
        "confusion": confusion_matrix(labels, preds, labels=[0, 1]).tolist(),
    }


def baseline(texts, labels, splits):
    train, val = splits["train"], splits["validation"]
    vectorizer = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, sublinear_tf=True)),
    ])
    train_x = vectorizer.fit_transform([texts[i] for i in train])
    val_x = vectorizer.transform([texts[i] for i in val])
    history = []
    candidates = []
    for weight in (None, "balanced"):
        for c in (0.5, 1.0, 2.0, 5.0):
            model = LogisticRegression(C=c, class_weight=weight, max_iter=1000, solver="liblinear")
            model.fit(train_x, labels[train])
            report = metrics(labels[val], model.predict_proba(val_x)[:, 1])
            history.append({"C": c, "weight": weight, "validation": report})
            candidates.append(model)
    selected = max(range(len(history)), key=lambda i: history[i]["validation"]["f1"])
    return (vectorizer, candidates[selected]), {"selected": history[selected], "grid": history}


@torch.inference_mode()
def evaluate_cnn(model, x, y):
    model.eval()
    logits = torch.cat([model(batch) for batch in x.split(256)])
    loss = nn.functional.cross_entropy(logits, y).item()
    scores = logits.softmax(dim=1)[:, 1].cpu().numpy()
    return loss, scores


def train_cnn(x, y, labels, splits, vocab_size, device, seed, weighted):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train, val = splits["train"], splits["validation"]
    train_x, train_y = x[train], y[train]
    val_x, val_y = x[val], y[val]
    model = TextCNN(vocab_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    weight = None
    if weighted:
        counts = np.bincount(labels[train], minlength=2)
        weight = torch.as_tensor(len(train) / (2 * counts), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    best_state = None
    best_f1 = -1.0
    best_epoch = 0
    history = []
    started = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_losses = []
        for batch in torch.randperm(len(train), device=device).split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(train_x[batch]), train_y[batch])
            loss.backward()
            optimizer.step()
            train_losses.append(loss.detach())
        val_loss, val_scores = evaluate_cnn(model, val_x, val_y)
        val_metrics = metrics(labels[val], val_scores)
        history.append({
            "epoch": epoch,
            "train_loss": torch.stack(train_losses).mean().item(),
            "validation_loss": val_loss,
            "validation_f1": val_metrics["f1"],
        })
        if val_metrics["f1"] > best_f1:
            best_state = copy.deepcopy(model.state_dict())
            best_f1 = val_metrics["f1"]
            best_epoch = epoch
        if epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(best_state)
    _, val_scores = evaluate_cnn(model, val_x, val_y)
    result = {
        "seed": seed,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "seconds": time.perf_counter() - started,
        "class_weights": weight.tolist() if weighted else [1.0, 1.0],
        "validation": metrics(labels[val], val_scores),
        "history": history,
    }
    print(f"{'weighted' if weighted else 'unweighted'} seed={seed} epoch={best_epoch} val_F1={best_f1:.4f}", flush=True)
    return model, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/sms.zip"))
    parser.add_argument("--out", type=Path, default=Path("run"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requires an available CUDA GPU")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True, exist_ok=True)
    texts, labels, splits, data = load_corpus(args.data)
    start = time.perf_counter()
    (vectorizer, baseline_model), baseline_report = baseline(texts, labels, splits)
    baseline_report["seconds"] = time.perf_counter() - start
    joblib.dump((vectorizer, baseline_model), args.out / "baseline.joblib")
    train, test = splits["train"], splits["test"]
    vocab = build_vocabulary([texts[i] for i in train], MAX_VOCAB)
    x = torch.as_tensor(encode(texts, vocab, MAX_LENGTH), device=device)
    y = torch.as_tensor(labels, device=device)
    models = {}
    trials = {}
    for name, weighted in (("textcnn", False), ("weighted_textcnn", True)):
        models[name], trials[name] = [], []
        for seed in SEEDS:
            model, trial = train_cnn(x, y, labels, splits, len(vocab) + 2, device, seed, weighted)
            models[name].append(model)
            trials[name].append(trial)

    def validation_f1(name):
        return np.mean([trial["validation"]["f1"] for trial in trials[name]])

    selected = max(trials, key=validation_f1)
    print(f"Selected TextCNN variant by mean validation F1: {selected}", flush=True)
    checkpoint_model = models[selected][0]
    torch.save({
        "state_dict": {k: v.cpu() for k, v in checkpoint_model.state_dict().items()},
        "vocabulary": vocab,
        "max_length": MAX_LENGTH,
        "variant": selected,
        "seed": SEEDS[0],
    }, args.out / "textcnn.pt")

    # All selection decisions are fixed before any test metrics are computed.
    baseline_scores = baseline_model.predict_proba(vectorizer.transform([texts[i] for i in test]))[:, 1]
    baseline_report["test"] = metrics(labels[test], baseline_scores)
    selected_scores = None
    for name, candidates in models.items():
        for trial, model in zip(trials[name], candidates):
            _, scores = evaluate_cnn(model, x[test], y[test])
            trial["test"] = metrics(labels[test], scores)
            if name == selected and trial["seed"] == SEEDS[0]:
                selected_scores = scores

    summary = {
        "dataset": data,
        "environment": {
            "system": platform.system(), "python": platform.python_version(),
            "torch": str(torch.__version__), "sklearn": sklearn.__version__, "device": device,
            "cuda": torch.version.cuda if device == "cuda" else None,
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        },
        "config": {
            "max_length": MAX_LENGTH, "vocabulary_size": len(vocab) + 2, "batch_size": BATCH_SIZE,
            "learning_rate": LR, "weight_decay": WEIGHT_DECAY, "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE, "seeds": SEEDS, "decision_threshold": 0.5,
            "parameters": sum(p.numel() for p in checkpoint_model.parameters()),
        },
        "baseline": baseline_report,
        "textcnn_variants": trials,
        "selected_textcnn": selected,
        "report_seed": SEEDS[0],
    }
    error_rows = [
        {"truth": int(labels[i]), "score": float(score), "text": texts[i]}
        for i, score in zip(test, selected_scores) if (score >= 0.5) != labels[i]
    ]
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.out / "errors.json").write_text(json.dumps(error_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote metrics to {args.out / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
