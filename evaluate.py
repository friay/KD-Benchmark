import argparse
import json
from pathlib import Path
import torch
from kdbench.config import ROOT
from kdbench.models import ResNet
from kdbench.data import make_loaders
from kdbench.metrics import evaluate, profile
from kdbench.trainer import resolve_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=ROOT/'Data')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--no-profile', action='store_true')
    args = parser.parse_args()
    device = resolve_device(args.device)
    state = torch.load(args.checkpoint,map_location='cpu', weights_only=True)
    model = ResNet(state['depth']).to(device)
    model.load_state_dict(state['model'])
    _, _, test = make_loaders(args.data_dir, args.batch_size, args.workers, state['seed'])
    scores = evaluate(model, test, device)
    if not args.no_profile:
        scores.update(profile(model, device))
    print(json.dumps(scores, indent=2))


if __name__ == '__main__':
    main()
