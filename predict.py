"""Predict one SMS using the saved TextCNN checkpoint."""

import argparse
import json
from pathlib import Path

import torch

from prepare import encode, model_text, normalize
from textcnn import TextCNN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", help="An English SMS to classify")
    parser.add_argument("--checkpoint", type=Path, default=Path("run/textcnn.pt"))
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    vocabulary = checkpoint["vocabulary"]
    model = TextCNN(len(vocabulary) + 2)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    text = model_text(normalize(args.text))
    tokens = torch.as_tensor(encode([text], vocabulary, checkpoint["max_length"]))
    with torch.inference_mode():
        score = model(tokens).softmax(dim=1)[0, 1].item()
    print(json.dumps({"label": "spam" if score >= 0.5 else "ham", "spam_score": round(score, 6)}))


if __name__ == "__main__":
    main()
