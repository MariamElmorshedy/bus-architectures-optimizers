"""
Computational cost of the eight architectures for one 224 x 224 image: number of parameters,
floating-point operations (FLOPs = 2 x multiply-accumulate operations, counted with thop) and
inference latency. These properties depend only on the architecture.

thop does not count the matrix products inside the self-attention layers; the operation counts
of ViT-B/16 and Swin-Tiny reported in the article are computed by analysis/flops_transformers.py.

Latency: batch size 1, 10 warm-up passes, mean of 50 timed passes, with device synchronization
before and after timing.

Usage:
    python training/profile_models.py --output results/efficiency.csv
"""
import argparse
import csv
import time

import torch

from train_evaluate import ALL_MODELS, build_model, pick_device

try:
    from thop import profile as thop_profile
except ImportError:
    thop_profile = None
    print("thop is not installed (pip install thop): FLOPs are skipped.")


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def measure_flops(model, device, img_size=224):
    if thop_profile is None:
        return None
    x = torch.randn(1, 3, img_size, img_size).to(device)
    macs, _ = thop_profile(model, inputs=(x,), verbose=False)
    return 2 * macs


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def measure_latency(model, device, img_size=224, n_warmup=10, n_runs=50):
    """Mean inference time of one image in milliseconds."""
    model.eval()
    x = torch.randn(1, 3, img_size, img_size).to(device)
    for _ in range(n_warmup):
        model(x)
    synchronize(device)
    start = time.perf_counter()
    for _ in range(n_runs):
        model(x)
    synchronize(device)
    return (time.perf_counter() - start) * 1000 / n_runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--n-runs", type=int, default=50)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--output", default="results/efficiency.csv")
    a = ap.parse_args()

    device = pick_device(a.device)
    print("Device:", device)
    rows = []
    for name in a.models:
        model = build_model(name, 3, pretrained=False).to(device)
        flops = measure_flops(model, device, a.img_size)
        row = dict(model=name, parameters=count_parameters(model),
                   flops_thop=flops, latency_ms=round(measure_latency(model, device, a.img_size, n_runs=a.n_runs), 2))
        rows.append(row)
        print(f"{name:20s} parameters {row['parameters'] / 1e6:7.2f}M   "
              f"FLOPs (thop) {flops / 1e9 if flops else float('nan'):7.2f}G   latency {row['latency_ms']:6.2f} ms")
        del model
    with open(a.output, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("written:", a.output)


if __name__ == "__main__":
    main()
