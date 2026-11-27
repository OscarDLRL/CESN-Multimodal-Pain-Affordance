"""Training cost: CESN (fixed reservoir + ridge readout) vs MLP (backprop), same training set.

1. one complete training with the configuration each method selected (CESN: selection.json; MLP:
   baseline_mlp/detector_selected.json, vision+proprio): wall time on GPU and CPU (median of REPS),
   peak GPU memory
2. analytical multiply-accumulates (MACs) of that training
3. scaling with the number of training episodes (25 / 50 / 100 %), GPU
4. cost of the whole selection as it was run (number of trainings x median time). One CESN fit serves
   all three observation modes (teacher forced on both modalities); the MLP needs one model per mode.
5. resources, each measured in its own subprocess (so memory/CPU of one method never mixes with the
   other): GPU energy from the NVML counter (total, and above the idle power with the CUDA context open),
   CPU time consumed (user + system, all cores), peak GPU memory. CPU energy (RAPL) needs root, so CPU
   cost is reported as CPU-seconds.
Writes <MM_RESULTS>/training_cost.json and prints a table.

    CLEAVER_MM_TASK=dense python -m CLEAVER_MM.experiments.training_cost
"""
import argparse
import json
import resource
import subprocess
import sys
import time

import numpy as np
import torch

from CLEAVER_MM import config as cfg
from CLEAVER_MM.cesn import multimodal as mm
from CLEAVER_MM.experiments import baseline_mlp as B
from CLEAVER_MM.experiments import early_decision_cv as E
from CLEAVER_MM.experiments.three_selection import perceived
from CLEAVER_MM.perception_three import ScenePerception

REPS = 3
OUT = cfg.MM_RESULTS / "training_cost.json"


def to(d, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in d.items()}


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def time_cesn(d, sel, device):
    sync(device)
    base = torch.cuda.memory_allocated() if device.type == "cuda" else 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    m = mm.MMCESN(device, leak=sel["leak"], gain_p=sel["gain_p"], gain_v=sel["gain_v"])
    t1 = time.perf_counter()
    m.fit(d)
    sync(device)
    t2 = time.perf_counter()
    mem = (torch.cuda.max_memory_allocated() - base) / 2**20 if device.type == "cuda" else None
    return dict(total_s=t2 - t0, reservoir_init_s=t1 - t0, fit_s=t2 - t1, peak_mem_mib=mem), m


def time_mlp(x, y, h, device):
    sync(device)
    base = torch.cuda.memory_allocated() if device.type == "cuda" else 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    model, _ = B.train(x, y, h)
    sync(device)
    mem = (torch.cuda.max_memory_allocated() - base) / 2**20 if device.type == "cuda" else None
    return dict(total_s=time.perf_counter() - t0, peak_mem_mib=mem), model


def median_of(fn):
    runs = [fn() for _ in range(REPS)]
    out = {k: float(np.median([r[0][k] for r in runs])) for k in runs[0][0] if runs[0][0][k] is not None}
    return out, runs[-1][1]


def prepare(device, method=None):
    """Training set (train+validation) and the two configurations, built the same way as main()."""
    sel = json.loads((cfg.MM_RESULTS / "selection.json").read_text())["selected"]
    h = json.loads((B.OUT / "detector_selected.json").read_text())["per_mode"]["vision+proprio"]["h"]
    rows = mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents.h5")
    tr = mm.split(rows, ["train", "validation"])
    info = mm.normalize(tr, [tr], torch.device("cuda"))
    _, xyn = perceived(tr, ScenePerception.fit(cfg.TRAIN + cfg.VALIDATION), info, torch.device("cuda"))
    x = B.windows(*B.streams(tr, xyn, "vision+proprio"), h["window"]) if method != "cesn" else None
    y = torch.as_tensor(tr["item"] * 2 + tr["speed"], device="cuda")
    if method == "mlp":  # the MLP only needs its windows: free the CESN tensors
        tr = {k: v for k, v in tr.items() if not torch.is_tensor(v)} | {"keys": tr["keys"]}
        torch.cuda.empty_cache()
    if device.type == "cpu":
        tr, y = to(tr, device), y.cpu()
        x = x.cpu() if x is not None else None
    return sel, h, tr, x, y


def resources(method, device_name, reps):
    """Run `reps` trainings of one method on one device and measure what they consume."""
    import pynvml
    pynvml.nvmlInit()
    gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
    device = torch.device(device_name)
    torch.set_float32_matmul_precision("high")
    sel, h, tr, x, y = prepare(device, method)
    fn = (lambda: time_cesn(tr, sel, device)) if method == "cesn" else (lambda: time_mlp(x, y, h, device))
    fn()  # warm-up (kernels, allocator)
    sync(device)
    time.sleep(8)  # let the GPU drop back to its idle power state before measuring idle power
    idle_w = []
    for _ in range(20):
        idle_w.append(pynvml.nvmlDeviceGetPowerUsage(gpu) / 1000)
        time.sleep(0.1)
    base = torch.cuda.memory_allocated() if device.type == "cuda" else 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    ru0, e0, t0 = resource.getrusage(resource.RUSAGE_SELF), pynvml.nvmlDeviceGetTotalEnergyConsumption(gpu), time.perf_counter()
    for _ in range(reps):
        fn()
    sync(device)
    ru1, e1, t1 = resource.getrusage(resource.RUSAGE_SELF), pynvml.nvmlDeviceGetTotalEnergyConsumption(gpu), time.perf_counter()
    wall = (t1 - t0) / reps
    gpu_j = (e1 - e0) / 1000 / reps
    idle = float(np.median(idle_w))
    return dict(method=method, device=device_name, reps=reps, wall_s=wall,
                cpu_seconds=((ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)) / reps,
                gpu_energy_j=gpu_j, gpu_idle_w=idle, gpu_energy_above_idle_j=gpu_j - idle * wall,
                gpu_mem_above_data_mib=(torch.cuda.max_memory_allocated() - base) / 2**20 if device.type == "cuda" else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--measure", nargs=3, metavar=("METHOD", "DEVICE", "REPS"), help="internal: one resource measurement")
    ap.add_argument("--cesn-only", action="store_true",
                    help="measure only the CESN (e.g. to compare reservoir sizes; the MLP does not depend on them) "
                         "and write <MM_RESULTS>/training_cost_cesn.json")
    a = ap.parse_args()
    if a.cesn_only:
        return cesn_only()
    if a.measure:
        print("RESULT " + json.dumps(resources(a.measure[0], a.measure[1], int(a.measure[2]))), flush=True)
        return
    torch.set_num_threads(torch.get_num_threads())
    gpu, cpu = torch.device("cuda"), torch.device("cpu")
    torch.set_float32_matmul_precision("high")
    sel, h, tr, x, y = prepare(gpu)
    N, Tc = len(tr["keys"]), tr["zn"].shape[1]
    print(f"training set: {N} episodes | CESN sequence {Tc} steps | MLP sequence {B.T} steps | MLP config {B.tag(h)} | "
          f"CPU threads {torch.get_num_threads()}", flush=True)

    res = {}
    res["cesn_gpu"], m = median_of(lambda: time_cesn(tr, sel, gpu))
    res["mlp_gpu"], net = median_of(lambda: time_mlp(x, y, h, gpu))
    tr_cpu = to(tr, cpu)
    res["cesn_cpu"], _ = median_of(lambda: time_cesn(tr_cpu, sel, cpu))
    res["mlp_cpu"], _ = median_of(lambda: time_mlp(x.cpu(), y.cpu(), h, cpu))

    # analytical MACs
    n, D, NO = m.n, m.D, mm.NV + mm.NP
    nnz = int((m.W != 0).sum())
    run_dense = N * Tc * (n * n + NO * n)          # reservoir recurrence (dense W as implemented)
    run_sparse = N * Tc * (nnz + NO * n)
    gram = N * Tc * (D * D + D * NO)               # accumulate F^T F and F^T Y
    solve = D ** 3 // 3 + D * D * NO               # Cholesky-like solve
    mlp_fwd = N * B.T * sum(p.numel() for p in net.parameters() if p.dim() > 1)  # one sample per step
    mlp_train = 3 * mlp_fwd * h["epochs"]          # forward + backward (~2x forward)
    macs = dict(cesn_reservoir_dense=run_dense, cesn_reservoir_sparse_equivalent=run_sparse, cesn_gram=gram, cesn_solve=solve,
                cesn_total=run_dense + gram + solve, mlp_forward_per_epoch=mlp_fwd, mlp_total=mlp_train, mlp_epochs=h["epochs"])

    # scaling with the number of training episodes (GPU)
    scaling = []
    for frac in (0.25, 0.5, 1.0):
        k = max(6, int(round(frac * N)))
        sub = {key: (v[:k] if (torch.is_tensor(v) or isinstance(v, (np.ndarray, list))) and len(v) == N else v) for key, v in tr.items()}
        c, _ = median_of(lambda: time_cesn(sub, sel, gpu))
        q, _ = median_of(lambda: time_mlp(x[:k], y[:k], h, gpu))
        scaling.append(dict(episodes=k, cesn_s=c["total_s"], mlp_s=q["total_s"]))

    # selection budget as it was run
    det_cesn = json.loads((cfg.MM_RESULTS / "early_decision" / "detector_selected.json").read_text())
    n_folds = len(E.folds(E.layouts_of(cfg.TRAIN + cfg.VALIDATION)))
    cesn_fits = 8 + n_folds + 1        # leak x gain grid on validation, one per CV fold, final fit
    mlp_fits = n_folds * len(mm.MODES) * len(B.GRID) + len(mm.MODES)
    budget = dict(cesn_fits=cesn_fits, mlp_fits=mlp_fits,
                  cesn_selection_s_gpu=cesn_fits * res["cesn_gpu"]["total_s"],
                  mlp_selection_s_gpu=mlp_fits * res["mlp_gpu"]["total_s"],
                  note="MLP fits have different windows/epochs in the grid; cost scaled with the chosen config. "
                       "One CESN fit covers all three observation modes; the MLP trains one model per mode.",
                  cesn_detector=det_cesn["per_mode"]["vision+proprio"])
    # resources, one subprocess per (method, device)
    meas = []
    for method in ("cesn", "mlp"):
        for dev, reps in (("cuda", 20), ("cpu", 3)):
            p = subprocess.run([sys.executable, "-m", "CLEAVER_MM.experiments.training_cost", "--measure", method, dev, str(reps)],
                               cwd=cfg.ROOT, capture_output=True, text=True, check=True)
            meas.append(json.loads(next(l for l in p.stdout.splitlines() if l.startswith("RESULT "))[7:]))
    out = dict(training_set_episodes=N, resources=meas, mlp_config=h, cesn_config=sel,
               cesn_trainable=int(m.readout.numel()), mlp_trainable=int(sum(p.numel() for p in net.parameters())),
               wall=res, macs=macs, scaling_gpu=scaling, selection_budget=budget)
    OUT.write_text(json.dumps(out, indent=2))

    print(f"\n{'':28s}{'CESN':>14s}{'MLP':>14s}")
    print(f"{'trainable parameters':28s}{out['cesn_trainable']:>14,d}{out['mlp_trainable']:>14,d}")
    print(f"{'one training, GPU [s]':28s}{res['cesn_gpu']['total_s']:>14.3f}{res['mlp_gpu']['total_s']:>14.3f}")
    print(f"{'one training, CPU [s]':28s}{res['cesn_cpu']['total_s']:>14.3f}{res['mlp_cpu']['total_s']:>14.3f}")
    print(f"{'GPU memory of training [MiB]':28s}{res['cesn_gpu']['peak_mem_mib']:>14.0f}{res['mlp_gpu']['peak_mem_mib']:>14.0f}")
    print(f"{'training MACs [GMAC]':28s}{macs['cesn_total'] / 1e9:>14.1f}{macs['mlp_total'] / 1e9:>14.1f}")
    print(f"{'  of which (CESN)':28s} reservoir {run_dense / 1e9:.1f} | gram {gram / 1e9:.1f} | solve {solve / 1e9:.2f}")
    for s in scaling:
        print(f"{'  ' + str(s['episodes']) + ' episodes, GPU [s]':28s}{s['cesn_s']:>14.3f}{s['mlp_s']:>14.3f}")
    print(f"{'trainings for selection':28s}{cesn_fits:>14d}{mlp_fits:>14d}")
    print(f"{'selection, GPU [s]':28s}{budget['cesn_selection_s_gpu']:>14.1f}{budget['mlp_selection_s_gpu']:>14.1f}")
    print("\nRESOURCES per training (own subprocess, warm):")
    print(f"{'':10s}{'device':>8s}{'wall s':>9s}{'CPU-s':>9s}{'GPU J':>9s}{'GPU J>idle':>12s}{'avg W':>8s}{'GPU MiB*':>9s}")
    for r in meas:
        g = r["device"] == "cuda"
        print(f"{r['method']:10s}{r['device']:>8s}{r['wall_s']:>9.3f}{r['cpu_seconds']:>9.2f}"
              + (f"{r['gpu_energy_j']:>9.1f}{r['gpu_energy_above_idle_j']:>12.1f}{r['gpu_energy_j'] / r['wall_s']:>8.0f}" if g else f"{'-':>9s}{'-':>12s}{'-':>8s}")
              + f"{r['gpu_mem_above_data_mib']:>9.0f}")
    by = {(r["method"], r["device"]): r for r in meas}
    print(f"\nWHOLE TRAINING PIPELINE (selection fits x energy per fit, GPU): CESN {cesn_fits} x {by[('cesn', 'cuda')]['gpu_energy_j']:.0f} J = "
          f"{cesn_fits * by[('cesn', 'cuda')]['gpu_energy_j'] / 1000:.1f} kJ | MLP {mlp_fits} x {by[('mlp', 'cuda')]['gpu_energy_j']:.0f} J = "
          f"{mlp_fits * by[('mlp', 'cuda')]['gpu_energy_j'] / 1000:.1f} kJ")
    print(f"WHOLE TRAINING PIPELINE (CPU-seconds, CPU): CESN {cesn_fits * by[('cesn', 'cpu')]['cpu_seconds']:.0f} | "
          f"MLP {mlp_fits * by[('mlp', 'cpu')]['cpu_seconds']:.0f}")
    print("* GPU memory used by the training itself, above the data already on the GPU")
    print("saved", OUT, flush=True)


def cesn_only():
    """CESN part of main() only: wall time GPU/CPU, MACs, resources (own subprocess), selection budget."""
    gpu, cpu = torch.device("cuda"), torch.device("cpu")
    torch.set_float32_matmul_precision("high")
    sel = json.loads((cfg.MM_RESULTS / "selection.json").read_text())["selected"]
    rows = mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents.h5")
    tr = mm.split(rows, ["train", "validation"])
    mm.normalize(tr, [tr], gpu)
    N, Tc = len(tr["keys"]), tr["zn"].shape[1]
    res = {}
    res["cesn_gpu"], m = median_of(lambda: time_cesn(tr, sel, gpu))
    res["cesn_cpu"], _ = median_of(lambda: time_cesn(to(tr, cpu), sel, cpu))
    n, D, NO = m.n, m.D, mm.NV + mm.NP
    run_dense = N * Tc * (n * n + NO * n)
    gram = N * Tc * (D * D + D * NO)
    solve = D ** 3 // 3 + D * D * NO
    meas = []
    for dev, reps in (("cuda", 20), ("cpu", 3)):
        p = subprocess.run([sys.executable, "-m", "CLEAVER_MM.experiments.training_cost", "--measure", "cesn", dev, str(reps)],
                           cwd=cfg.ROOT, capture_output=True, text=True, check=True)
        meas.append(json.loads(next(l for l in p.stdout.splitlines() if l.startswith("RESULT "))[7:]))
    n_folds = len(E.folds(E.layouts_of(cfg.TRAIN + cfg.VALIDATION)))
    out = dict(reservoir=n, training_set_episodes=N, cesn_config=sel, cesn_trainable=int(m.readout.numel()),
               wall=res, macs=dict(cesn_reservoir_dense=run_dense, cesn_gram=gram, cesn_solve=solve,
                                   cesn_total=run_dense + gram + solve),
               resources=meas, cesn_fits=8 + n_folds + 1)
    path = cfg.MM_RESULTS / "training_cost_cesn.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print("saved", path, flush=True)


if __name__ == "__main__":
    main()
