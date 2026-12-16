"""Offline training, exact restart and export of frozen four-target touch features."""

from collections import defaultdict
from datetime import datetime
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from ..artifacts import code_identity, file_hash, state_hash, verify_code, write_json
from .artifact import export_dual
from .data import TouchData
from .model import TouchModel, TARGETS, spatial_cnn, loss_and_metrics

ROOT = Path(__file__).resolve().parents[5]/'logs/paper_grasping/tactile_pretraining'


def epoch(model, loader, device, weights, optimizer=None):
    model.train(optimizer is not None)
    totals = defaultdict(float)
    samples = contacts = 0
    with torch.set_grad_enabled(optimizer is not None):
        for cpu in loader:
            batch = {k: v.to(device) for k, v in cpu.items()}
            n = len(batch['rgb'])
            pos = int((cpu['area'] > 0).sum())
            loss, metrics = loss_and_metrics(model(batch['rgb']), batch, weights)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite tactile objective')
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            for k, value in dict(metrics, loss=loss.detach()).items():
                totals[k] += float(value)*(pos if k in ('center_px', 'center_loss') else n)
            totals['batch_center'] += float(metrics['center_loss'])*n
            samples += n
            contacts += pos
    metrics = {k: v/(max(1, contacts) if k in ('center_px', 'center_loss') else samples) for k, v in totals.items()}
    # Reweight center regression over all positive samples, independent of batch size.
    metrics['loss'] += weights[1] * (metrics['center_loss'] - totals['batch_center']/samples)
    del metrics['batch_center']
    if not contacts:
        metrics['center_px'] = None
    return dict(metrics, samples=samples, contacts=contacts)


def save_checkpoint(state, path):
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def resolve_pool(pool, saved=None):
    requested = {None: None, '1x1': 1, '4x4': 4}[pool]
    if saved is None:
        return requested or 4
    size = saved.get('pool_size', 4)
    if size not in (1, 4) or requested not in (None, size):
        raise ValueError('Tactile pooling mismatch with saved training run')
    return size


def train(args):
    if (min(args.epochs, args.batch_size, args.patience, args.threads) < 1 or args.seed < 0
            or not all(math.isfinite(x) and x > 0 for x in [args.lr, *args.weights])
            or not 0 <= args.weight_decay < 1):
        raise ValueError('Invalid training settings')
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    saved = torch.load(args.resume, map_location='cpu', weights_only=True) if args.resume else None
    size = resolve_pool(getattr(args, 'pool', None), saved['settings'] if saved else None)
    dataset = TouchData(args.dataset)
    if not any(dataset.meta['episodes'][eid]['contacts'] for eid in dataset.meta['splits']['train']):
        raise ValueError('Training split contains no contacts. Collect more episodes.')
    digest = file_hash(dataset.root/'metadata.json')
    settings = {k: getattr(args, k) for k in ('seed', 'epochs', 'batch_size', 'patience', 'lr',
                                               'weight_decay', 'weights')}
    settings['pool_size'] = size
    test_only = dataset.meta['test_only']
    folder = ('smoke' if test_only else 'training') + ('_1x1' if size == 1 else '')
    output = (Path(args.resume).resolve().parent if args.resume else
              Path(args.output or ROOT/folder/
                   datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve())
    output.mkdir(parents=True, exist_ok=bool(args.resume))
    model = TouchModel(size).to(args.device)
    initial_hash = state_hash(model.cnn.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    loaders = {k: DataLoader(Subset(dataset, ids), batch_size=args.batch_size, shuffle=k == 'train')
               for k, ids in dataset.ids.items()}
    start, best, best_epoch = 0, float('inf'), 0
    source = code_identity()
    if args.resume:
        saved['settings'].setdefault('pool_size', 4)
        verify_code(saved['code'])
        if saved['dataset_sha256'] != digest or saved['settings'] != settings or Path(args.resume).name != 'last.pt':
            raise ValueError('Resume requires matching last.pt, dataset and settings')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        torch.set_rng_state(saved['rng'])
        start, best, best_epoch = saved['epoch'], saved['best'], saved['best_epoch']
    print(f'[TOUCH] training={output}', flush=True)
    for e in range(start+1, args.epochs+1):
        if e-1-best_epoch >= args.patience:
            break
        train_metrics = epoch(model, loaders['train'], args.device, args.weights, optimizer)
        val = epoch(model, loaders['validation'], args.device, args.weights)
        scheduler.step()
        if val['loss'] < best:
            best, best_epoch = val['loss'], e
            save_checkpoint(dict(model=model.state_dict(), epoch=e, pool_size=size, dataset_sha256=digest, code=source),
                            output/'best.pt')
        save_checkpoint(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
            epoch=e, rng=torch.get_rng_state(), best=best, best_epoch=best_epoch, settings=settings,
            dataset_sha256=digest, code=source), output/'last.pt')
        record = dict(epoch=e, train=train_metrics, validation=val, best_epoch=best_epoch)
        with (output/'history.jsonl').open('a') as stream:
            stream.write(json.dumps(record)+'\n')
        print(json.dumps(record), flush=True)
    saved = torch.load(output/'best.pt', map_location='cpu', weights_only=True)
    resolve_pool(f'{size}x{size}', saved)
    if saved['dataset_sha256'] != digest or saved['epoch'] != best_epoch:
        raise ValueError('Best checkpoint is from another run')
    model.load_state_dict(saved['model'])
    metrics = {k: epoch(model, loaders[k], args.device, args.weights) for k in ('validation', 'test')}
    shared = dict(pool_size=size, cnn=model.cpu().cnn.state_dict(), targets=TARGETS, code=source, dataset_sha256=digest,
                  checkpoint_sha256=file_hash(output/'best.pt'), initial_hash=initial_hash, test_only=test_only,
                  scenes={k: v['scene_hash'] for k, v in dataset.meta['sources'].items()},
                  vision_hashes={k: v['vision_hash'] for k, v in dataset.meta['sources'].items()})
    save_checkpoint(shared, output/'tactile.pt')
    write_json(output/'summary.json', dict(complete=True, dataset=str(dataset.root), settings=settings,
        best_epoch=best_epoch, metrics=metrics, dataset_sha256=digest, tactile_sha256=file_hash(output/'tactile.pt')))
    return output


def export(output, destination=None, *, pool=None):
    output = Path(output).resolve()
    summary = json.loads((output/'summary.json').read_text())
    if not summary['complete'] or file_hash(output/'tactile.pt') != summary['tactile_sha256']:
        raise ValueError('Incomplete or damaged trained CNN')
    shared = torch.load(output/'tactile.pt', map_location='cpu', weights_only=True)
    verify_code(shared['code'])
    size = resolve_pool(pool, shared)
    if size != summary['settings'].get('pool_size', 4):
        raise ValueError('Training and export pooling mismatch')
    if shared['initial_hash'] != state_hash(spatial_cnn(size).state_dict()):
        raise ValueError('CNN must start from the matching random baseline')
    metadata = Path(summary['dataset'])/'metadata.json'
    if file_hash(metadata) != shared['dataset_sha256']:
        raise ValueError('Dataset metadata changed')
    sources = json.loads(metadata.read_text())['sources']
    if not shared['test_only'] and set(sources) != {'Cube', 'Cuboid', 'Cylinder'}:
        raise ValueError('Production export requires all three objects')
    folder = ('smoke_exports' if shared['test_only'] else 'exports') + ('_1x1' if size == 1 else '')
    path = Path(destination or ROOT/folder/
                datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve()
    path.mkdir(parents=True, exist_ok=False)
    for obj, source in sources.items():
        print('[TOUCH] export', export_dual(source['visual'], obj, path, shared), flush=True)
    write_json(path/'complete.json', dict(objects=sorted(sources), pool_size=size, test_only=shared['test_only'],
                                         tactile_sha256=summary['tactile_sha256']))
    return path
