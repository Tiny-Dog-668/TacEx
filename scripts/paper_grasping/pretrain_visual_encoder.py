"""Offline XY/occlusion supervision for ResNet18; does not start Isaac Sim."""

import argparse
import _bootstrap


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output')
    parser.add_argument('--resume', help='Own last.pt; continue into a new output directory')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--warmup_epochs', type=int, default=5)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--visual_lr', type=float, default=2.5e-5)
    parser.add_argument('--head_lr', type=float, default=1e-3)
    parser.add_argument('--xy_weight', type=float, default=1.)
    parser.add_argument('--occlusion_weight', type=float, default=1.)
    parser.add_argument('--threads', type=int, default=4)
    return parser.parse_args()


if __name__ == '__main__':
    _bootstrap.offline_module('visual_pretraining.training').train(parse_args())
