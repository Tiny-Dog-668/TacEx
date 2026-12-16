"""Train on a completed collection and export the best frozen A2 or B2 CNN without Isaac."""

import argparse
import _bootstrap


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dataset')
    mode.add_argument('--export_only', metavar='TRAINING_DIRECTORY')
    p.add_argument('--pool', choices=['1x1', '4x4'],
                   help='A2: 1x1, B2: 4x4 (default). Resume and export infer the saved pool.')
    p.add_argument('--output')
    p.add_argument('--export_dir')
    p.add_argument('--resume', help='last.pt from the same dataset and training settings')
    p.add_argument('--device', default='cuda')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--patience', type=int, default=10)
    p.add_argument('--weights', nargs=4, type=float, default=[.5, 2., 1., 2.],
                   metavar=('AREA', 'CENTER', 'DEPTH', 'MAP'))
    args = p.parse_args()
    if (args.output and args.resume) or (args.export_only and (args.resume or args.output)):
        p.error('Use --output only for new training, --export_dir for export')
    return args


if __name__ == '__main__':
    args = parse_args()
    training = _bootstrap.offline_module('tactile_pretraining.training')
    training.export(args.export_only or training.train(args), args.export_dir, pool=args.pool)
