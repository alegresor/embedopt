"""Simulated stand-in for a real particle stack, to test the real-data pipeline (moments.real_data) end to end.

    python -m moments.sim_real --star stars/12180_J72_stack.star --system 9C91 --n 50000 --snr 0.02 --out sims/12180
    python -m moments.real_data stack --star sims/12180/particles.star --root sims/12180 --system 9C91 --center origins

Images: projections of x*'s potential (moments.simulate.potential_volume; ASPIRE, uniform random poses, centred) on
an enlarged box L_sim (CTF delocalization leaks out of the box, as when real particles are extracted), multiplied by a
full 2D astigmatic CTF in RELION's convention, H = sin(chi(k, phi) + asin Q),
    chi = pi lam k^2 (df_mean + (dfU - dfV)/2 cos 2(phi - angle)) - pi/2 Cs lam^3 k^4,
with per-particle (dfU, dfV, angle) drawn from the real STAR file, cropped to the real box, plus white noise at the
given per-pixel SNR (signal variance / noise variance of the cropped images). The STAR file carries each particle's
CTF and zero origins, so moments.real_data reads it unchanged; its radial CTF h0 = sin(chi0) J0(A) is then the only
CTF approximation under test.
"""
import argparse, os, time
import numpy as np
import torch

from moments.simulate import load_xstar, potential_volume
from moments.real_data import read_particles, wavelength


def ctf2d(L, p, dfU, dfV, ang_deg, kv, cs_mm, Q, dev):
    """(B, L, L) 2D CTFs on the fft2 grid of an L x L image of pixel p."""
    k = torch.fft.fftfreq(L, d=p, dtype=torch.float64, device=dev)
    ky, kx = torch.meshgrid(k, k, indexing="ij")
    k2, phi = kx**2 + ky**2, torch.atan2(ky, kx)
    t = lambda v: torch.as_tensor(np.asarray(v, float), device=dev)[:, None, None]
    lam = wavelength(float(kv))
    df = (t(dfU) + t(dfV)) / 2 + (t(dfU) - t(dfV)) / 2 * torch.cos(2 * (phi[None] - torch.deg2rad(t(ang_deg))))
    chi = np.pi * lam * df * k2[None] - np.pi / 2 * cs_mm * 1e7 * lam**3 * k2[None] ** 2 + np.arcsin(Q)
    return torch.sin(chi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--star", required=True, help="real STAR file: CTF parameters, box and pixel size")
    ap.add_argument("--system", required=True)
    ap.add_argument("--n", type=int, default=50000)
    ap.add_argument("--snr", type=float, default=0.02, help="per-pixel variance SNR of the cropped images")
    ap.add_argument("--pad", type=float, default=1.4, help="simulation box / real box (CTF delocalization)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--poses-from-star", action="store_true",
                    help="each particle's Euler angles (rot, tilt, psi) from the real particle whose CTF it copies "
                         "(a realistic anisotropic density; the frame convention does not matter for this test)")
    ap.add_argument("--ensemble", type=float, default=0.0, metavar="SIGMA_DEG",
                    help="rigid-body flexibility: chains --move rotated about their centroid by N(0, SIGMA) degrees "
                         "about a random axis, one of --nconf conformers per particle")
    ap.add_argument("--move", nargs="+", default=["B"])
    ap.add_argument("--nconf", type=int, default=8)
    ap.add_argument("--shift", type=float, default=0.0, metavar="SIGMA_A",
                    help="residual centering error: Gaussian in-plane shifts of SIGMA A per axis, NOT written to the "
                         "STAR file (origins stay 0), so the estimator does not know them")
    a = ap.parse_args()
    import mrcfile
    from aspire.source import Simulation
    from aspire.volume import Volume

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    meta, _, _ = read_particles(a.star)
    L, p = meta["L"], meta["p"]
    Ls = int(np.ceil(a.pad * L / 2) * 2)
    rng = np.random.default_rng(a.seed)
    pick = rng.integers(0, len(meta["dfU"]), a.n)                       # each simulated particle copies a real CTF
    dfU, dfV, ang = meta["dfU"][pick], meta["dfV"][pick], meta["ang"][pick]
    kv, cs, Q = float(np.median(meta["kv"])), float(np.median(meta["cs"])), float(np.median(meta["Q"]))

    atoms = load_xstar(a.system)
    q = atoms.coord.astype(np.float64)
    q -= q.mean(0)
    t0 = time.time()
    # conformers: x* itself, or nconf rigid-body perturbations of the chains in --move
    confs = []
    if a.ensemble > 0:
        mv = np.isin(atoms.chain_id, a.move)
        c = q[mv].mean(0)
        crng = np.random.default_rng(a.seed + 31)
        for k in range(a.nconf):
            u = crng.standard_normal(3); u /= np.linalg.norm(u)
            th = np.deg2rad(crng.normal(0, a.ensemble))
            K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
            R = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
            qk = q.copy(); qk[mv] = (q[mv] - c) @ R.T + c
            confs.append((qk, np.degrees(th)))
        print(f"ensemble: chains {a.move} ({mv.sum()} atoms) rotated by "
              + ", ".join(f"{t:+.1f}" for _, t in confs) + " deg (one conformer per particle, uniformly)")
    else:
        confs = [(q, 0.0)]
    state = np.random.default_rng(a.seed + 53).integers(0, len(confs), a.n)
    angles = None
    if a.poses_from_star:
        import starfile

        pp = starfile.read(a.star)["particles"]
        angles = np.deg2rad(np.stack([pp[c].to_numpy(float) for c in ("rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi")],
                                     1))[pick]
        print("poses: Euler angles of the real particles (ZYZ, radians as given)")

    offsets = (np.random.default_rng(a.seed + 211).standard_normal((a.n, 2)) * a.shift / p).astype(np.float32)
    if a.shift:
        print(f"residual shifts: N(0, {a.shift} A) per axis (rms {np.sqrt((offsets ** 2).sum(1).mean()) * p:.2f} A "
              f"radial), unknown to the estimator")
    # one ASPIRE Simulation per conformer, over the particles assigned to it (images written in particle order)
    sims = []
    for k, (qk, th) in enumerate(confs):
        idx = np.flatnonzero(state == k)
        if not len(idx):
            continue
        vol = potential_volume(qk, atoms.element, Ls, p, dev=dev)
        kw = dict(L=Ls, n=len(idx), vols=Volume(vol, pixel_size=p), offsets=offsets[idx],
                  amplitudes=np.ones(len(idx), np.float32), seed=a.seed + 101 * k, pixel_size=p)
        if angles is not None:
            kw["angles"] = angles[idx].astype(np.float32)
        sims.append((idx, Simulation(**kw)))
    print(f"{a.system}: {len(q)} atoms, radius {np.linalg.norm(q, axis=1).max():.0f} A; volume {Ls}^3 x {p} A "
          f"(real box {L}), {len(sims)} conformer(s); {time.time() - t0:.0f} s", flush=True)
    order = np.concatenate([idx for idx, _ in sims])                     # particle index of each simulated image

    def clean(i, j):
        """Clean images of particles order[i:j] (contiguous within one conformer's block)."""
        out_, cur = [], i
        for s_, (idx, sim) in enumerate(sims):
            lo = sum(len(x) for x, _ in sims[:s_]); hi = lo + len(idx)
            if hi <= cur or lo >= j:
                continue
            a0, a1 = max(cur, lo) - lo, min(j, hi) - lo
            out_.append(sim.clean_images[a0:a1].asnumpy().copy())
        return np.concatenate(out_)

    path = os.path.join(a.out, "particles.mrcs")
    out = mrcfile.new_mmap(path, shape=(a.n, L, L), mrc_mode=2, overwrite=True)
    out.voxel_size = p
    c0 = Ls // 2 - L // 2
    noise_sd = None
    t0 = time.time()
    for i in range(0, a.n, a.batch):
        j = min(i + a.batch, a.n)
        img = torch.as_tensor(clean(i, j), dtype=torch.float64, device=dev)            # (b, Ls, Ls)
        o = order[i:j]
        H = ctf2d(Ls, p, dfU[o], dfV[o], ang[o], kv, cs, Q, dev)
        img = torch.fft.ifft2(torch.fft.fft2(img) * H).real[:, c0:c0 + L, c0:c0 + L]
        if noise_sd is None:                                            # fixed from the first batch
            noise_sd = float(img.std() / np.sqrt(a.snr))
        g = torch.Generator(device=dev).manual_seed(a.seed + 1 + i)
        img = img + noise_sd * torch.randn(img.shape, generator=g, device=dev, dtype=torch.float64)
        out.data[i:j] = img.float().cpu().numpy()
        if i == 0 or (j // a.batch) % 40 == 0 or j == a.n:
            el = time.time() - t0
            print(f"  {j}/{a.n} ({el / 60:.1f} min, ~{el * (a.n / j - 1) / 60:.0f} min left)", flush=True)
    out.close()

    import pandas as pd
    import starfile

    optics = pd.DataFrame(dict(rlnOpticsGroupName=["opticsGroup1"], rlnOpticsGroup=[1], rlnVoltage=[kv],
                               rlnSphericalAberration=[cs], rlnAmplitudeContrast=[Q], rlnImagePixelSize=[p],
                               rlnImageSize=[L], rlnImageDimensionality=[2]))
    parts = pd.DataFrame(dict(rlnImageName=[f"{k + 1:06d}@particles.mrcs" for k in range(a.n)],
                              rlnMicrographName="sim", rlnOpticsGroup=1, rlnDefocusU=dfU[order],
                              rlnDefocusV=dfV[order], rlnDefocusAngle=ang[order], rlnPhaseShift=0.0,
                              rlnCtfBfactor=0.0, rlnCtfScalefactor=1.0, rlnOriginXAngst=0.0, rlnOriginYAngst=0.0,
                              simConformer=state[order]))
    starfile.write({"optics": optics, "particles": parts}, os.path.join(a.out, "particles.star"), overwrite=True)
    print(f"wrote {path} and particles.star ({a.n} images, noise sd {noise_sd:.4g}, per-pixel SNR {a.snr}; "
          f"{(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()