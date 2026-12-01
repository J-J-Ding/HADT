"""Train the final MLP-based HDA-NQ model without architecture-search drivers."""
import argparse
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/hadt_latest.yaml')
    parser.add_argument('--dataset', default='ETTh1')
    parser.add_argument('--pred-len', type=int, default=96)
    parser.add_argument('--seed', type=int, default=2024)
    parser.add_argument('--device', help='auto, cpu, or cuda:0 (respects CUDA_VISIBLE_DEVICES)')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--run-name')
    parser.add_argument('--smoke', action='store_true', help='Check forward/backward only; no dataset required')
    args = parser.parse_args()

    import os
    os.chdir(ROOT)
    import torch
    from utils.config import load_config, validate_config
    from utils.model_registry import build_model
    from utils.seed import set_seed

    config = load_config(args.config)
    if args.device:
        config['runtime']['device'] = args.device
    if args.epochs is not None:
        if args.epochs < 1:
            parser.error('--epochs must be positive')
        config['training']['epochs'] = args.epochs
    config['experiment']['run_name'] = args.run_name or 'hadt_latest_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    if args.dataset not in config['data']['files']:
        parser.error(f'Unknown dataset: {args.dataset}')
    if config['training'].get('difference_weight', 0) != 0:
        parser.error('This entry trains pinball only; difference_weight must be zero')
    validate_config(config)
    set_seed(args.seed)
    torch.set_num_threads(config['runtime'].get('torch_threads', 3))
    model = build_model(config, args.pred_len, 2)
    print(f'Model: {type(model).__name__}; encoder: {type(model.encoder).__name__}; '
          f'correction: {model.median_skip_kind}', flush=True)
    print(model, flush=True)
    if args.smoke:
        from experiments.runner import _resolve_device
        from utils.losses import forecasting_loss
        device = _resolve_device(config)
        model.to(device)
        x = torch.randn(2, config['data']['seq_len'], 2, device=device)
        y = torch.randn(2, args.pred_len, 2, device=device)
        prediction = model(x)
        loss = forecasting_loss(prediction, y)
        loss.backward()
        assert torch.isfinite(loss)
        assert (prediction[..., 1:] >= prediction[..., :-1]).all()
        print(f'Smoke passed: output={tuple(prediction.shape)}, loss={loss.item():.6f}')
        return
    del model
    # The runner resets the seed and saves resolved config, logs and best checkpoint.
    from experiments.runner import run_single_experiment
    run_single_experiment(config, args.dataset, args.pred_len, args.seed)


if __name__ == '__main__':
    main()
