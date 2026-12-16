"""Pure-PyTorch offline training, held-out evaluation, resume and frozen export."""

from datetime import datetime
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from ..artifacts import code_identity, file_hash, state_hash, verify_code, write_json
from ..encoders import SelectiveEncoders
from .artifact import PRETRAINED_KIND
from .data import VisualDataset, PREPROCESSING
from .model import PositionOcclusionModel


def evaluate(model, loader, device, weights):
    model.eval()
    totals, count = {}, 0
    with torch.no_grad():
        for rgb, xy, occ in loader:
            rgb, xy, occ = rgb.to(device), xy.to(device), occ.to(device)
            _, _, metrics = model.objectives(rgb, xy, occ)
            for name, value in metrics.items():
                totals[name] = totals.get(name, 0.) + float(value)*rgb.shape[0]
            count += rgb.shape[0]
    result = {name: value/count for name, value in totals.items()}
    result['loss'] = weights[0]*result['xy_mse'] + weights[1]*result['occlusion_mse']
    return result


def constant_baselines(dataset, model, weights):
    train = dataset.metadata['splits']['train']
    xy_mean = np.asarray(dataset.xy[train]).mean(0)
    occ_mean = float(np.asarray(dataset.occlusion[train]).mean())
    result = {}
    for name, ids in dataset.metadata['splits'].items():
        error = np.asarray(dataset.xy[ids])-xy_mean
        normalized = error/model.scale.detach().cpu().numpy()
        occ_error = np.asarray(dataset.occlusion[ids])-occ_mean
        xy_mse, occ_mse = float((normalized**2).mean()), float((occ_error**2).mean())
        result[name] = dict(xy_mse=xy_mse, occlusion_mse=occ_mse,
            loss=weights[0]*xy_mse+weights[1]*occ_mse,
            x_mae_mm=float(np.abs(error[:, 0]).mean()*1000),
            y_mae_mm=float(np.abs(error[:, 1]).mean()*1000),
            xy_l2_mm=float(np.linalg.norm(error, axis=1).mean()*1000),
            occlusion_mae=float(np.abs(occ_error).mean()))
    return result


def train(args):
    numeric = (args.visual_lr, args.head_lr, args.xy_weight, args.occlusion_weight)
    if (args.batch_size < 1 or args.epochs <= args.warmup_epochs or args.warmup_epochs < 0
            or args.patience < 1 or not all(math.isfinite(x) and x > 0 for x in numeric)):
        raise ValueError('Positive finite settings and epochs > warmup_epochs are required')
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    dataset = VisualDataset(args.dataset)
    m = dataset.metadata
    output = (Path(args.output).expanduser().resolve() if args.output else
        Path(__file__).resolve().parents[5]/'logs/paper_grasping/visual_pretraining'/m['object_name']/
        'training'/datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f'))
    if output.exists():
        raise FileExistsError('Use a new output directory, including when resuming')
    model = PositionOcclusionModel(str(dataset.root/'initial_encoders.pt')).to(device)
    optimizer = torch.optim.Adam([
        {'params': model.vision.parameters(), 'lr': args.visual_lr},
        {'params': [*model.xy_head.parameters(), *model.occlusion_head.parameters()], 'lr': args.head_lr},
    ])
    settings = dict(seed=args.seed, batch_size=args.batch_size, warmup_epochs=args.warmup_epochs,
                    visual_lr=args.visual_lr, head_lr=args.head_lr, xy_weight=args.xy_weight,
                    occlusion_weight=args.occlusion_weight, patience=args.patience,
                    frozen_batchnorm_statistics=True, precision='float32')
    dataset_digest = file_hash(dataset.root/'metadata.json')
    generator = torch.Generator().manual_seed(args.seed)
    start, best_value, best_epoch, best, stale, history = 0, float('inf'), 0, None, 0, []
    if args.resume:
        saved = torch.load(args.resume, map_location='cpu', weights_only=False)
        verify_code(saved['code'])
        if saved['settings'] != settings or saved['dataset_sha256'] != dataset_digest:
            raise ValueError('Resume must retain dataset, split, seed and optimizer/loss settings')
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        start, best_value, best_epoch = saved['epoch'], saved['best_value'], saved['best_epoch']
        best, stale, history = saved['best_model'], saved['stale'], saved['history']
        generator.set_state(saved['generator_state'])
        torch.set_rng_state(saved['torch_rng'])
        if device.type == 'cuda' and saved.get('cuda_rng') is not None:
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
        if args.epochs <= start:
            raise ValueError('epochs must exceed the resumed epoch')
    output.mkdir(parents=True, exist_ok=False)
    loaders = {name: DataLoader(Subset(dataset, ids), batch_size=args.batch_size,
        shuffle=name == 'train', generator=generator if name == 'train' else None, num_workers=0)
        for name, ids in m['splits'].items()}
    weights = (args.xy_weight, args.occlusion_weight)
    baselines = constant_baselines(dataset, model, weights)
    source = code_identity()
    for epoch in range(start, args.epochs):
        # Warm heads first. Every subsequent epoch trains ResNet affine/conv
        # parameters while pretrained BatchNorm running statistics remain fixed.
        model.vision.requires_grad_(epoch >= args.warmup_epochs)
        model.train()
        train_sum, count = 0., 0
        for rgb, xy, occ in loaders['train']:
            rgb, xy, occ = rgb.to(device), xy.to(device), occ.to(device)
            xy_loss, occ_loss, _ = model.objectives(rgb, xy, occ)
            loss = args.xy_weight*xy_loss + args.occlusion_weight*occ_loss
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite supervised loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            train_sum += float(loss.detach())*rgb.shape[0]
            count += rgb.shape[0]
        validation = evaluate(model, loaders['validation'], device, weights)
        record = dict(epoch=epoch+1, phase='heads' if epoch < args.warmup_epochs else 'resnet',
                      train_loss=train_sum/count, validation=validation)
        history.append(record)
        # Warmup is not a candidate: exported assets must include a fine-tuned
        # ResNet, not only a newly trained head on unchanged ImageNet features.
        if epoch >= args.warmup_epochs:
            if validation['loss'] < best_value:
                best_value, best_epoch, stale = validation['loss'], epoch+1, 0
                best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                torch.save(dict(model=best, epoch=best_epoch, validation=validation,
                                settings=settings, dataset_sha256=dataset_digest, code=source), output/'best.pt')
            else:
                stale += 1
        checkpoint = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch+1,
            best_model=best, best_value=best_value, best_epoch=best_epoch, stale=stale,
            settings=settings, dataset_sha256=dataset_digest, code=source, history=history,
            generator_state=generator.get_state(), torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else None)
        torch.save(checkpoint, output/'last.pt')
        write_json(output/'history.json', history)
        print(f'[VISUAL PRETRAIN] epoch={epoch+1} phase={record["phase"]} '
              f'train={record["train_loss"]:.6f} validation={validation}', flush=True)
        if stale >= args.patience:
            break
    model.load_state_dict(best, strict=True)
    metrics = {name: evaluate(model, loader, device, weights) for name, loader in loaders.items()}
    exported = SelectiveEncoders('VTP', artifact=str(dataset.root/'initial_encoders.pt'))
    exported.vision.load_state_dict(model.vision.state_dict(), strict=True)
    exported.requires_grad_(False)
    exported.eval()
    metadata = dict(kind=PRETRAINED_KIND, version=1, object_name=m['object_name'],
        reward_version=m['reward_version'],
        scene_hash=m['scene_hash'], scene=m['scene'], preprocessing=PREPROCESSING,
        targets=['env_local_xy', 'geometric_bbox_occlusion_ratio'],
        initialization='ResNet18.IMAGENET1K_V1', collection='static_initial_positions',
        collection_num_envs=m['num_envs'], heads_transferred=False, frozen_batchnorm_statistics=True,
        vision_state_hash=state_hash(exported.vision.state_dict()),
        tactile_state_hash=state_hash(exported.tactile.state_dict()),
        dataset_sha256=dataset_digest, dataset_path=str(dataset.root), settings=settings,
        best_epoch=best_epoch, metrics=metrics, constant_baselines=baselines, code=source)
    exported.visual_pretraining = metadata
    exported.save(output/'encoders.pt')
    write_json(output/'encoders.json', dict(metadata, file_sha256=file_hash(output/'encoders.pt')))
    write_json(output/'summary.json', dict(complete=True, best_epoch=best_epoch, epochs=epoch+1,
        metrics=metrics, constant_baselines=baselines, settings=settings,
        dataset_sha256=dataset_digest, encoder_sha256=file_hash(output/'encoders.pt')))
    print(f'[VISUAL PRETRAIN] complete; encoder={output/"encoders.pt"}', flush=True)
    return output
