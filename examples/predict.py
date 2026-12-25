"""Predict good vs. defect from one RGB image."""

import argparse
import json

from regnet import build_model, predict


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    classifier = build_model(args.checkpoint, device=args.device)
    print(json.dumps(predict(classifier, args.image)))
