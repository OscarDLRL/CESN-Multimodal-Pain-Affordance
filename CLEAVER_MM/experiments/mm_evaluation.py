"""Two-modality evaluation on the TEST positions (K5, K6; 36 episodes).

Fit on train+validation (CESN B hyperparameters, untouched). Static vision on frame 1
gives the object and its XY; the CESN infers the approach speed from the dynamic
modalities; pain = rule(object, speed).

1. history.csv     speed / pain accuracy vs observed frames, per observed modality
                   (vision every OBS_EVERY frames, proprioception every frame, both)
2. crossmodal.csv  DMBN-like prediction of the unobserved modality from the observed one
3. online.csv      online stop before contact (decision after each observation)
4. examples.npz    one episode for the figures (joint predictions, imagined frames)

    python -m CLEAVER_MM.experiments.mm_evaluation
"""
import json

import h5py
import numpy as np
import torch

from CLEAVER_MM import config as cfg
from CLEAVER_MM.autoencoder.model import load_checkpoint
from CLEAVER_MM.cesn import multimodal as mm
from CLEAVER_MM.cesn.model import csv_write
from CLEAVER_MM import data
from CLEAVER_MM.perception_mm import ItemPerception

OUT = cfg.OUT / "final" / "multimodal" / "results"
FRAMES = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30, 45, 60, 90, 120, 150, 222]
PRED_FROM = 30  # prefix length used for cross-modal prediction


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(cfg.SEED)
    torch.set_float32_matmul_precision("high")
    rows = mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents.h5")
    tr, te = mm.split(rows, ["train", "validation"]), mm.split(rows, ["test"])
    info = mm.normalize(tr, [tr, te], device)
    sel = json.loads((OUT / "selection.json").read_text())["selected"]  # chosen on validation only
    m = mm.MMCESN(device, leak=sel["leak"], gain_p=sel["gain_p"], gain_v=sel["gain_v"])
    m.fit(tr)
    print("config (validation-selected):", sel, flush=True)
    pairs = set(cfg.TRAIN) | set(cfg.VALIDATION)
    perc = ItemPerception.fit(pairs)
    with h5py.File(cfg.RGB, "r") as f:
        res = [perc(f[k]["rgb"][cfg.REFERENCE_FRAME]) for k in te["keys"]]
    item_p = torch.as_tensor([r[0] for r in res], device=device)
    xy_p = np.stack([r[1] for r in res])
    xyn_p = torch.as_tensor(2 * (xy_p - info["lo"]) / (info["hi"] - info["lo"]) - 1, dtype=torch.float32, device=device)
    item_acc = float((item_p.cpu().numpy() == te["item"]).mean() * 100)
    xy_err = float(np.linalg.norm(xy_p - te["xy"], axis=1).mean() * 1000)
    print(f"fit on {len(tr['keys'])} | test {len(te['keys'])} | perception: item {item_acc:.0f}% XY {xy_err:.1f} mm", flush=True)
    cube = te["item"] == 1
    pain_true = te["label"]

    # ---------------- 1. history
    hist = []
    for mode in mm.MODES:
        for n in FRAMES:
            L = mm.speed_losses(m, te, item_p, xyn_p, n, mode)
            sp = L.argmin(1).cpu().numpy()
            pain = np.array([cfg.pain_rule(i, s) for i, s in zip(item_p.cpu().numpy(), sp)])
            hist.append(dict(mode=mode, frames=n, speed_acc=100 * float((sp == te["speed"]).mean()),
                             pain_acc=100 * float((pain == pain_true).mean()),
                             pain_acc_cube=100 * float((pain[cube] == pain_true[cube]).mean())))
        print(mode, " ".join(f"{h['frames']}:{h['speed_acc']:.0f}/{h['pain_acc_cube']:.0f}" for h in hist if h["mode"] == mode), flush=True)
    for mode, key in (("nn_vision", "zn"), ("nn_proprio", "qn")):  # reference: nearest training prefix
        for n in FRAMES:
            dist = torch.cdist(te[key][:, :n].reshape(len(te["keys"]), -1), tr[key][:, :n].reshape(len(tr["keys"]), -1))
            sp = tr["speed"][dist.argmin(1).cpu().numpy()]
            pain = np.array([cfg.pain_rule(i, s) for i, s in zip(item_p.cpu().numpy(), sp)])
            hist.append(dict(mode=mode, frames=n, speed_acc=100 * float((sp == te["speed"]).mean()),
                             pain_acc=100 * float((pain == pain_true).mean()),
                             pain_acc_cube=100 * float((pain[cube] == pain_true[cube]).mean())))
    csv_write(OUT / "history.csv", hist)

    # ---------------- 2. cross-modal prediction (DMBN-like)
    T = cfg.SEQ_LEN
    cross = []
    mean_z, mean_q = tr["zn"].mean(0), tr["qn"].mean(0)  # context-free reference
    with torch.no_grad():
        for mode, target in (("vision", "proprio"), ("proprio", "vision")):
            L = mm.speed_losses(m, te, item_p, xyn_p, PRED_FROM, mode)
            sp = L.argmin(1)
            c = m.context(item_p, sp, te["static_n"], xyn_p)
            zo = te["zn"][:, :PRED_FROM] if mode == "vision" else None
            qo = te["qn"][:, :PRED_FROM] if mode == "proprio" else None
            y = m.run(c, T, zo, qo, cfg.OBS_EVERY, 1)
            if target == "proprio":
                pred, true, ref = y[:, :, mm.NV:], te["qn"], mean_q
            else:
                pred, true, ref = y[:, :, :mm.NV], te["zn"], mean_z
            for name, s, e in (("observed window", 0, PRED_FROM), ("future", PRED_FROM, T), ("all", 0, T)):
                cross.append(dict(observed=mode, predicted=target, window=name,
                                  nrmse=float((pred[:, s:e] - true[:, s:e]).square().mean().sqrt()),
                                  context_free_mean_nrmse=float((ref[None, s:e] - true[:, s:e]).square().mean().sqrt())))
            if mode == "vision":
                q_pred = (pred.cpu().numpy() * info["q_scale"] + info["q_mean"])
            else:
                z_pred = pred
    csv_write(OUT / "crossmodal.csv", cross)
    for c_ in cross:
        print(f"CROSS {c_['observed']:8s}->{c_['predicted']:8s} {c_['window']:16s} NRMSE {c_['nrmse']:.3f} "
              f"(context-free mean {c_['context_free_mean_nrmse']:.3f})", flush=True)

    # ---------------- 3. online stop before contact (decide after each observation)
    online = []
    for mode in mm.MODES:
        step = cfg.OBS_EVERY if mode == "vision" else 1
        steps = list(range(step, 151, step))
        # PAIN score per decision: cleaver -> 1, foam -> -1, cube -> speed margin (fast vs slow)
        scores = []
        for n in steps:
            L = mm.speed_losses(m, te, item_p, xyn_p, n, mode)
            margin = ((L[:, 0] - L[:, 1]) / (L.sum(1) + 1e-12)).cpu().numpy()
            ip = item_p.cpu().numpy()
            scores.append(np.where(ip == 0, 1.0, np.where(ip == 2, -1.0, margin)))
        preds = (np.array(scores).T > cfg.DETECT_TAU).astype(int)  # [B, steps]; same frozen tau as before
        for i in range(len(te["keys"])):
            run, alarm = 0, None
            for n, p in zip(steps, preds[i]):
                run = run + 1 if p == 1 else 0
                if run >= cfg.DETECT_CONSECUTIVE:
                    alarm = n
                    break
            online.append(dict(mode=mode, trajectory=te["keys"][i], item=int(te["item"][i]), speed=int(te["speed"][i]),
                               pain=int(pain_true[i]), contact=int(te["contact"][i]), alarm=alarm,
                               stopped_before_contact=int(alarm is not None and alarm < te["contact"][i]),
                               lead=(int(te["contact"][i]) - alarm) if alarm is not None else None))
    csv_write(OUT / "online.csv", online)
    for mode in mm.MODES:
        rr = [r for r in online if r["mode"] == mode]
        p = [r for r in rr if r["pain"] == 1]
        s = [r for r in rr if r["pain"] == 0]
        pc = [r for r in p if r["item"] == 1]
        print(f"ONLINE {mode:15s} pain stopped before contact {100 * np.mean([r['stopped_before_contact'] for r in p]):5.1f}% "
              f"(cube fast {100 * np.mean([r['stopped_before_contact'] for r in pc]):5.1f}%) | false alarms "
              f"{100 * np.mean([r['alarm'] is not None for r in s]):5.1f}% | median lead cube "
              f"{np.median([r['lead'] for r in pc if r['lead'] is not None]) if pc else None}", flush=True)

    # ---------------- 4. example for figures: a fast-cube test episode
    i = int(np.flatnonzero((te["item"] == 1) & (te["speed"] == 1))[0])
    ae, _ = load_checkpoint(cfg.OUT / "autoencoder" / cfg.AE_RUN / "autoencoder.pt", device)
    frames = [10, 30, 45, 60, 90, 150]
    with h5py.File(cfg.RGB, "r") as f, torch.no_grad():
        rgb = f[te["keys"][i]]["rgb"]
        ref = data.to_tensor(rgb[cfg.REFERENCE_FRAME:cfg.REFERENCE_FRAME + 1], device).expand(len(frames), -1, -1, -1)
        real = rgb[[cfg.REFERENCE_FRAME + t for t in frames]]
        z_s = torch.as_tensor(te["static"][i:i + 1], device=device).expand(len(frames), -1)
        z_hat = z_pred[i, frames] * info["z_scale"] + torch.as_tensor(info["z_mean"], device=device, dtype=torch.float32)
        imagined, _ = ae.decode(ref, z_hat, z_s)
    np.savez_compressed(OUT / "examples.npz", key=te["keys"][i], frames=np.array(frames), real=real,
                        imagined=(imagined.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8),
                        q_true=te["q"][i], q_pred_from_vision=q_pred[i], pred_from=PRED_FROM, contact=int(te["contact"][i]))
    print("DONE", OUT, flush=True)


if __name__ == "__main__":
    main()
