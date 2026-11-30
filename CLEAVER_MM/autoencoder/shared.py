"""DMBN-style shared latent space for vision and proprioception (Seker et al., Neural Networks 2022).

   vision encoder   E_v(frame_t - I0)  -> z_v   (V6 dynamic encoder, initialised from v6_dense)
   joint encoder    E_p(q_t)           -> z_p   (MLP, 7 normalised arm joint angles)
   blending         z = a * z_v + (1 - a) * z_p, per sample: a = 1 (vision only), a = 0 (joints only) or
                    a ~ U(0, 1), each with probability 1/3
   decoders         image: V6 decoder (z, z_static) -> I0 + mask * delta  (the V6 objective, unchanged)
                    joints: MLP z -> q_t
The static encoder of v6_dense is frozen, so z_static (CESN context) is unchanged. Because both encoders
must reconstruct BOTH modalities from the same z, an image alone lands where its joint configuration
lands: image -> z_v -> joint decoder is the DMBN mirror pathway (no CESN involved).
Model selection on validation: image loss + joint loss, both with VISION-ONLY encoding (deployment).

    CLEAVER_MM_TASK=dense python -m CLEAVER_MM.autoencoder.shared train --run shared_dense
    CLEAVER_MM_TASK=dense python -m CLEAVER_MM.autoencoder.shared export --run shared_dense
    CLEAVER_MM_TASK=dense python -m CLEAVER_MM.autoencoder.shared joints --run shared_dense
"""
import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from CLEAVER_MM import config as cfg
from CLEAVER_MM import data
from CLEAVER_MM.autoencoder.losses import full_losses
from CLEAVER_MM.autoencoder.model import load_checkpoint

AE_DIR = cfg.OUT / "autoencoder"
MIRROR = cfg.ROOT / "datasets" / "mirror_panda"
NJ = 7
PROB = (1 / 3, 1 / 3)  # P(vision only), P(joints only); the rest: random blend


def mlp(i, o, w=256):
    return nn.Sequential(nn.Linear(i, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, o))


class SharedAE(nn.Module):
    def __init__(self, v6, nj_in=NJ):
        super().__init__()
        self.v6 = v6  # static branch frozen; dynamic encoder / decoder trained
        D = v6.dynamic_latent_dim
        self.joint_encoder = mlp(nj_in, D)  # nj_in = 7 angles, or 14 with --joint-vel (angles + per-step change)
        self.joint_decoder = mlp(D, NJ)

    def encode_v(self, ref, frame):
        return self.v6.encode_dynamic(frame - ref)

    def forward(self, ref, frame, qn, z_static, alpha):
        z_v = self.encode_v(ref, frame)
        z_p = self.joint_encoder(qn)
        a = alpha[:, None].to(z_v.dtype)
        z = a * z_v + (1 - a) * z_p
        out = self.v6(ref, frame, cached_z_static=z_static, cached_static_mse=torch.zeros(len(z), device=z.device), z_dynamic=z)
        out["joints"] = self.joint_decoder(z)
        out["z_v"], out["z_p"] = z_v, z_p
        return out


def load_joints(keys, path):
    with h5py.File(path, "r") as f:
        return np.stack([f[k]["qpos"][:, :NJ] for k in keys]).astype(np.float32)


def joint_input(qn, dq_std=None):
    """Encoder input from normalised angles [..., T, 7]: the angles, plus (when dq_std is given) the backward
    per-step change divided by dq_std, as the reported CESN's proprioception (angles + differences)."""
    if dq_std is None:
        return qn
    d = np.diff(qn, axis=-2, prepend=qn[..., :1, :]) if isinstance(qn, np.ndarray) else \
        torch.diff(qn, dim=-2, prepend=qn[..., :1, :])
    return np.concatenate([qn, d / dq_std], -1) if isinstance(qn, np.ndarray) else torch.cat([qn, d / dq_std], -1)


def gpu_rgb(keys, path):
    """uint8 [N, T, H, W, 3] straight to the GPU, one trajectory at a time (no host copy of the whole set)."""
    out = torch.empty((len(keys), cfg.NUM_FRAMES, cfg.IMAGE_SIZE, cfg.IMAGE_SIZE, 3), dtype=torch.uint8, device="cuda")
    with h5py.File(path, "r") as f:
        for i, k in enumerate(keys):
            out[i] = torch.from_numpy(f[k]["rgb"][()]).cuda()
    print(f"GPU cache {out.numel() / 2**30:.2f} GiB | {len(keys)} trajectories", flush=True)
    return out


@torch.no_grad()
def static_cache(model, rgb):
    z = torch.empty((len(rgb), model.v6.static_latent_dim), device="cuda", dtype=torch.float16)
    for i in range(0, len(rgb), 16):
        with torch.autocast("cuda", dtype=torch.float16):
            z[i:i + 16] = model.v6.encode_static(data.to_tensor(rgb[i:i + 16, cfg.REFERENCE_FRAME], "cuda"))
    return z


def batches(n_traj, frames, batch, rng=None):
    ix = np.arange(n_traj * len(frames))
    if rng is not None:
        rng.shuffle(ix)
    for i in range(0, len(ix), batch):
        a = ix[i:i + batch]
        yield torch.as_tensor(a // len(frames), device="cuda"), torch.as_tensor(frames[a % len(frames)], device="cuda")


def run_epoch(model, rgb, q, zs, frames, batch, w_joint, opt=None, scaler=None, rng=None, alpha_fixed=None, w_align=0.0, xin=None):
    training = opt is not None
    model.train(training)
    model.v6.static_encoder.eval()
    model.v6.static_aux_decoder.eval()
    sums, n = {}, 0
    for ix, t in batches(len(rgb), frames, batch, rng):
        ref = data.to_tensor(rgb[ix, cfg.REFERENCE_FRAME], "cuda")
        y = data.to_tensor(rgb[ix, t], "cuda")
        B = len(ix)
        if alpha_fixed is None:
            u = torch.rand(B, device="cuda")
            alpha = torch.where(u < PROB[0], 1.0, torch.where(u < PROB[0] + PROB[1], 0.0, torch.rand(B, device="cuda")))
        else:
            alpha = torch.full((B,), float(alpha_fixed), device="cuda")
        if training:
            opt.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.autocast("cuda", dtype=torch.float16):
            out = model(ref, y, (q if xin is None else xin)[ix, t], zs[ix], alpha)
            L = full_losses(out, ref, y)
            L["joint"] = F.mse_loss(out["joints"].float(), q[ix, t])
            # alignment: the two encodings of the same instant should be the SAME vector (scale-free, so it
            # cannot be met by shrinking the latent); w_align = 0 is the original DMBN-style objective
            zv, zp = out["z_v"].float(), out["z_p"].float()
            L["align"] = (zv - zp).square().mean() / zv.detach().var(0).mean().clamp(min=1e-6)
            L["total"] = L["total"] + w_joint * L["joint"] + w_align * L["align"]
        if training:
            scaler.scale(L["total"]).backward()
            scaler.step(opt)
            scaler.update()
        for k, v in L.items():
            sums[k] = sums.get(k, 0.0) + float(v.detach()) * B
        n += B
    return {k: v / n for k, v in sums.items()}


def train(a):
    out = AE_DIR / a.run
    out.mkdir(parents=True, exist_ok=True)
    if (out / "autoencoder.pt").exists():
        raise RuntimeError(f"{out} exists")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    keys = data.split_keys()
    base_run = a.base or cfg.AE_RUN
    v6, _ = load_checkpoint(AE_DIR / base_run / "autoencoder.pt", "cuda")
    for m in (v6.static_encoder, v6.static_aux_decoder):
        m.requires_grad_(False)
    model = SharedAE(v6, 2 * NJ if a.joint_vel else NJ).cuda().to(memory_format=torch.channels_last)
    q_tr, q_va = load_joints(keys["train"], cfg.RGB), load_joints(keys["validation"], cfg.RGB)
    qm, qs = q_tr.reshape(-1, NJ).mean(0), q_tr.reshape(-1, NJ).std(0) + 1e-6
    qn_tr, qn_va = (q_tr - qm) / qs, (q_va - qm) / qs
    dq_std = (np.diff(qn_tr, axis=1).reshape(-1, NJ).std(0) + 1e-6).astype(np.float32) if a.joint_vel else None
    x_tr = torch.as_tensor(joint_input(qn_tr, dq_std), device="cuda")
    x_va = torch.as_tensor(joint_input(qn_va, dq_std), device="cuda")
    q_tr, q_va = torch.as_tensor(qn_tr, device="cuda"), torch.as_tensor(qn_va, device="cuda")
    rgb_tr, rgb_va = gpu_rgb(keys["train"], cfg.RGB), gpu_rgb(keys["validation"], cfg.RGB)
    zs_tr, zs_va = static_cache(model, rgb_tr), static_cache(model, rgb_va)
    fr_tr, fr_va = data.frame_indices(a.stride), data.frame_indices(3)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=1e-5)
    scaler = torch.amp.GradScaler("cuda")
    rng = np.random.default_rng(a.seed)
    best, stale, hist, t0 = float("inf"), 0, [], time.perf_counter()
    for ep in range(1, a.epochs + 1):
        if stale >= a.patience:
            break
        s = time.perf_counter()
        tm = run_epoch(model, rgb_tr, q_tr, zs_tr, fr_tr, a.batch, a.w_joint, opt, scaler, rng, w_align=a.w_align, xin=x_tr)
        vv = run_epoch(model, rgb_va, q_va, zs_va, fr_va, a.batch, a.w_joint, alpha_fixed=1.0, w_align=a.w_align, rng=np.random.default_rng(0), xin=x_va)  # vision only (shuffled: align is normalised by the batch variance)
        vp = run_epoch(model, rgb_va, q_va, zs_va, fr_va, a.batch, a.w_joint, alpha_fixed=0.0, w_align=a.w_align, rng=np.random.default_rng(0), xin=x_va)  # joints only
        score = vv["total"]
        hist.append(dict(epoch=ep, train=tm, val_vision=vv, val_joints=vp, seconds=time.perf_counter() - s))
        if score < best - 1e-5:
            best, stale = score, 0
            torch.save(dict(model_state_dict=model.state_dict(), base=base_run, q_mean=qm, q_std=qs, dq_std=dq_std, epoch=ep,
                            args=vars(a)), out / "autoencoder.pt")
        else:
            stale += 1
        print(f"EPOCH {ep:02d} train {tm['total']:.4f} (joint {tm['joint']:.4f}) | val vision-only: total {vv['total']:.4f} "
              f"frame {vv['frame']:.5f} joint {vv['joint']:.4f} align {vv['align']:.3f} | val joints-only: frame {vp['frame']:.5f} joint {vp['joint']:.4f} "
              f"| {hist[-1]['seconds']:.0f}s patience {stale}/{a.patience}", flush=True)
    (out / "history.json").write_text(json.dumps(dict(history=hist, wall_seconds=time.perf_counter() - t0), indent=2))
    print("DONE", out, flush=True)


def load_shared(run):
    ck = torch.load(AE_DIR / run / "autoencoder.pt", map_location="cpu", weights_only=False)
    v6, _ = load_checkpoint(AE_DIR / ck["base"] / "autoencoder.pt", "cuda")
    model = SharedAE(v6, 2 * NJ if ck.get("dq_std") is not None else NJ).cuda()
    model.load_state_dict(ck["model_state_dict"])
    return model.eval(), ck


@torch.no_grad()
def export(a):
    """Same file format as extract_latents: z_dynamic = z_v (vision-only encoding)."""
    from CLEAVER_MM.autoencoder.extract_latents import PER_FRAME_FIELDS, STATIC_FIELDS
    model, _ = load_shared(a.run)
    jobs = {"latents.h5": cfg.RGB, "latents_interp.h5": cfg.TEST_RGB}
    for tag, folder in mirror_sets().items():
        jobs |= {f"latents_mirror{sfx(tag)}_{p}.h5": folder / f"{p}.h5" for p in ("dense", "interp")}
    s = cfg.REFERENCE_FRAME
    for name, src_path in jobs.items():
        dst = AE_DIR / a.run / name
        tmp = dst.with_suffix(".tmp")
        with h5py.File(src_path, "r") as src, h5py.File(tmp, "w") as out:
            out.attrs["reference_frame"] = s
            out.attrs["sequence_start"] = s
            for key in sorted(k for k in src if k.startswith("trajectory_")):
                g = src[key]
                rgb = g["rgb"][()]
                ref = data.to_tensor(rgb[s:s + 1], "cuda")
                fr = data.to_tensor(rgb[s:], "cuda")
                with torch.autocast("cuda", dtype=torch.float16):
                    zs = model.v6.encode_static(ref)[0].float()
                    zv = torch.cat([model.encode_v(ref.expand(len(c), -1, -1, -1), c).float() for c in fr.split(64)])
                grp = out.create_group(key)
                for n_, v in g.attrs.items():
                    grp.attrs[n_] = v
                grp.attrs["pain_label"] = int(g.attrs["label"])
                grp.create_dataset("z_static", data=zs.cpu().numpy())
                grp.create_dataset("z_dynamic", data=zv.cpu().numpy(), compression="gzip")
                for n_ in STATIC_FIELDS:
                    if n_ in g:
                        grp.create_dataset(n_, data=g[n_][()])
                for n_ in PER_FRAME_FIELDS:
                    if n_ in g:
                        grp.create_dataset(n_, data=g[n_][s:])
        tmp.replace(dst)
        print("exported", dst, flush=True)


def mirror_sets():
    """{tag: dataset folder} of the observed-agent sets of the current task (CLEAVER_MM_MIRROR_SETS=tag1,tag2
    overrides: folders datasets/ego/<tag>)."""
    import os
    if os.environ.get("CLEAVER_MM_MIRROR_SETS"):
        return {t: cfg.ROOT / "datasets" / "ego" / t for t in os.environ["CLEAVER_MM_MIRROR_SETS"].split(",")}
    if cfg.TASK == "dense_ego":
        sets = {t: cfg.ROOT / "datasets" / "ego" / t for t in ("opposite", "left")}
        return {t: f for t, f in sets.items() if (f / "dense.h5").exists() and (f / "interp.h5").exists()}  # rendered only
    return {"": MIRROR}


def sfx(tag):
    return f"_{tag}" if tag else ""


@torch.no_grad()
def mirror_success(pred, d_own):
    """DMBN-style "true mirror response", automated: the decoded own-joint trajectory of each observed episode
    is compared with the 6 own trajectories of the same scene (same layout and start: 3 targets x 2 speeds);
    success = the closest one is the true one (chance 1/6); target success = closest has the true target."""
    groups = {}
    for i, g in enumerate(zip(d_own["position"], d_own["start"])):
        groups.setdefault(g, []).append(i)
    q = torch.as_tensor(d_own["qn_angles"], device=pred.device)
    ok = ok_t = 0
    for i in range(len(pred)):
        cand = groups[(d_own["position"][i], d_own["start"][i])]
        dist = torch.stack([(pred[i] - q[j]).square().mean() for j in cand])
        j = cand[int(dist.argmin())]
        ok += int(j == i)
        ok_t += int(d_own["item"][j] == d_own["item"][i])
    return 100 * ok / len(pred), 100 * ok_t / len(pred)


@torch.no_grad()
def joint_eval(ae, qm, qs, decoder=None, label=None):
    """Per-frame image -> own joints (no CESN) for one AE: ridge readout fitted on the OWN train+validation
    latents, plus the shared AE's joint decoder when given. Own test and every observed-agent test set."""
    from CLEAVER_MM.cesn import multimodal as mm
    tests = {"own robot": "latents_interp.h5"} | {f"other robot{(' ' + t) if t else ''}": f"latents_mirror{sfx(t)}_interp.h5"
                                                   for t in mirror_sets()}
    fit = mm.split(mm.load(AE_DIR / ae / "latents.h5"), ["train", "validation"])
    own = mm.stack(mm.load(AE_DIR / ae / "latents_interp.h5"))
    own["qn_angles"] = (own["q"][..., :NJ] - qm) / qs
    Zf = torch.as_tensor(fit["z"], device="cuda").reshape(-1, fit["z"].shape[-1])
    Qf = torch.as_tensor((fit["q"][..., :NJ] - qm) / qs, device="cuda").reshape(-1, NJ)
    X = torch.cat([Zf, torch.ones_like(Zf[:, :1])], 1).double()
    W = torch.linalg.solve(X.T @ X + torch.eye(X.shape[1], device="cuda", dtype=torch.float64), X.T @ Qf.double()).float()
    rows = []
    for name, f in tests.items():
        d = mm.stack(mm.load(AE_DIR / ae / f))
        assert d["keys"] == own["keys"]
        Z = torch.as_tensor(d["z"], device="cuda")
        Q = torch.as_tensor(own["qn_angles"], device="cuda")
        r = dict(ae=label or ae, observed=name, constant_mean_nrmse=float((Qf.mean(0) - Q).square().mean().sqrt()))
        preds = {"linear_readout": torch.cat([Z, torch.ones_like(Z[..., :1])], -1) @ W}
        if decoder is not None:
            preds["joint_decoder"] = decoder(Z)
        for k, P in preds.items():
            r[f"{k}_nrmse"] = float((P - Q).square().mean().sqrt())
            r[f"{k}_mirror_success_pct"], r[f"{k}_target_success_pct"] = mirror_success(P, own)
        rows.append(r)
        print(r, flush=True)
    return rows


@torch.no_grad()
def joints(a):
    """DMBN mirror pathway, per frame and without the CESN: image -> z -> own joint angles, for the image-only
    base AE (ridge readout) and the shared AE (ridge readout and its joint decoder)."""
    if a.image_only:  # an image-only AE alone (no shared run): joint statistics from its own training split
        keys = data.split_keys()
        q = load_joints(keys["train"], cfg.RGB)
        qm, qs = q.reshape(-1, NJ).mean(0), q.reshape(-1, NJ).std(0) + 1e-6
        rows = joint_eval(a.run, qm, qs)
    else:
        model, ck = load_shared(a.run)
        rows = joint_eval(ck["base"], ck["q_mean"], ck["q_std"]) + joint_eval(a.run, ck["q_mean"], ck["q_std"], model.joint_decoder)
    path = cfg.OUT / "final" / "shared_latent" / f"{a.run}_joint_decoding.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2))
    print("saved", path, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "export", "joints"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--w-joint", type=float, default=1.0)
    ap.add_argument("--w-align", type=float, default=0.0, help="weight of the z_v = z_p alignment loss (0 = original)")
    ap.add_argument("--joint-vel", action="store_true", help="joint encoder input: angles + per-step change (14)")
    ap.add_argument("--base", default=None, help="image-only AE run to start from (default cfg.AE_RUN)")
    ap.add_argument("--image-only", action="store_true", help="joints: evaluate an image-only AE run alone")
    ap.add_argument("--seed", type=int, default=cfg.SEED, help="AE seed only (the CESN reservoir keeps cfg.SEED)")
    a = ap.parse_args()
    {"train": train, "export": export, "joints": joints}[a.cmd](a)


if __name__ == "__main__":
    main()
