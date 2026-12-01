"""Memory-bounded evaluation for channel-independent reviewer-study models."""
import math
from pathlib import Path

import numpy as np
import torch

from utils.metrics import IntervalMetricAccumulator
from utils.provenance import atomic_json


def _check_chunk_size(chunk_size):
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")


def _finite(tensor, label):
    if not torch.isfinite(tensor).all():
        raise RuntimeError(f"Non-finite {label}")


@torch.no_grad()
def evaluate_extended(model, loader, device, bundle, run=None, chunk_size=32):
    """Evaluate every variable, retaining only one prediction chunk at a time.

    The model must process variables independently with shared parameters, as
    HDA-NQ does. Scaler indices always refer to the full dataset, rather than
    to positions within a chunk. Saved coverage retains one row per variable.
    """
    _check_chunk_size(chunk_size)
    model.eval()
    n_channels = len(bundle.scaler.mean_)
    quantiles = np.asarray(model.quantiles, dtype=np.float64)
    counts = np.zeros((n_channels, len(quantiles)), dtype=np.int64)
    denominator = 0
    accumulator = IntervalMetricAccumulator(bundle.scaler)
    for x, y in loader:
        if x.ndim != 3 or y.ndim != 3 or x.shape[-1] != n_channels or y.shape[-1] != n_channels:
            raise ValueError("Evaluation batches must contain all dataset variables")
        if x.shape[0] != y.shape[0]:
            raise ValueError("History and target batch sizes differ")
        for start in range(0, n_channels, chunk_size):
            end = min(start + chunk_size, n_channels)
            history = x[..., start:end].to(device)
            target = y[..., start:end].to(device)
            _finite(history, "evaluation input")
            _finite(target, "evaluation target")
            prediction = model(history)
            if prediction.shape != (*target.shape, len(quantiles)):
                raise ValueError("Prediction dimensions do not match target and quantiles")
            _finite(prediction, "review prediction")
            counts[start:end] += (target.unsqueeze(-1) <= prediction).sum((0, 1)).cpu().numpy()
            accumulator.update(
                prediction.float().cpu().numpy(), target.float().cpu().numpy(),
                np.arange(start, end), quantiles,
            )
            del history, target, prediction
        denominator += y.shape[0] * y.shape[1]
    if not denominator or not accumulator.pinball_count:
        raise ValueError("Empty reviewer evaluation population")
    coverage = counts / denominator
    metrics = accumulator.summary()
    metrics["ACE"] = float(np.abs(coverage - quantiles[None, :]).mean())
    if not np.isfinite(list(metrics.values())).all():
        raise RuntimeError("Non-finite evaluation metrics")
    if run is not None:
        run = Path(run)
        atomic_json(run / "metrics.json", metrics)
        np.savez_compressed(
            run / "quantile_calibration.npz", coverage=coverage,
            quantiles=model.quantiles, count_per_variable=denominator,
        )
        accumulator.horizon_frame().to_csv(run / "horizon_metrics.csv", index=False)
    return metrics


@torch.no_grad()
def boundary_diagnostics_extended(model, bundle, device, run, chunk_size=32):
    """Measure attention at three fixed test origins over all variables.

    Statistics use element counts, including the final shorter variable chunk.
    Only aggregate diagnostics are saved; auxiliary high-dimensional arrays are
    released after each chunk rather than written as an attention NPZ.
    """
    _check_chunk_size(chunk_size)
    model.eval()
    dataset = bundle.test_loader.dataset
    if not len(dataset):
        raise ValueError("Empty boundary diagnostic population")
    indices = sorted({0, len(dataset) // 2, len(dataset) - 1})
    histories = [dataset[i][0] for i in indices]
    n_channels = histories[0].shape[-1]
    sums = {}
    sizes = {}
    for start in range(0, n_channels, chunk_size):
        end = min(start + chunk_size, n_channels)
        x = torch.stack([history[..., start:end] for history in histories]).to(device)
        _finite(x, "boundary input")
        prediction, aux = model(x, return_aux=True)
        _finite(prediction, "boundary prediction")
        positions, offsets, attention = (aux[key] for key in ("positions", "offsets", "attention"))
        for name, tensor in (("positions", positions), ("offsets", offsets), ("attention", attention)):
            _finite(tensor, name)
        if positions.shape != offsets.shape or positions.shape != attention.shape:
            raise ValueError("Attention diagnostic shapes differ")
        if positions.ndim != 5 or positions.shape[:2] != (len(indices), end - start):
            raise ValueError("Expected attention diagnostics shaped [B,C,H,M,K]")
        k = positions.shape[-1]
        entropy = -(attention * attention.clamp_min(1e-12).log()).sum(-1)
        # A single point has zero uncertainty and avoids division by log(1).
        entropy = entropy / math.log(k) if k > 1 else torch.zeros_like(entropy)
        floors = positions.floor().sort(-1).values
        neighborhoods = 1 + (floors[..., 1:] != floors[..., :-1]).sum(-1)
        tensors = {
            "boundary_rate": ((positions <= 1e-6) | (positions >= model.n_patches - 1 - 1e-6)).float(),
            "mean_distinct_floor_neighbors": neighborhoods,
            "mean_absolute_offset": offsets.abs(),
            "normalized_entropy": entropy,
            "right_reference_absolute_offset": offsets[..., -1].abs(),
            "right_reference_attention": attention[..., -1],
        }
        for name, tensor in tensors.items():
            sums[name] = sums.get(name, 0.0) + float(tensor.double().sum())
            sizes[name] = sizes.get(name, 0) + tensor.numel()
        del prediction, aux, positions, offsets, attention, tensors, x
        del entropy, floors, neighborhoods, tensor
    if not sizes or any(size == 0 for size in sizes.values()):
        raise ValueError("Empty boundary diagnostic population")
    stats = {name: sums[name] / sizes[name] for name in sums}
    if not np.isfinite(list(stats.values())).all():
        raise RuntimeError("Non-finite boundary diagnostics")
    stats.update(
        sample_indices=indices,
        population=f"All {n_channels} variables, all future steps, {len(indices)} fixed test origins; per-seed diagnostic only.",
    )
    atomic_json(Path(run) / "attention_diagnostics.json", stats)
    return stats
