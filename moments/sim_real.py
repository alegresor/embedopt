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
    vol = potential_volume(q, atoms.element, Ls, p, dev=dev)
    print(f"{a.system}: {len(q)} atoms, radius {np.linalg.norm(q, axis=1).max():.0f} A; volume {Ls}^3 x {p} A "
          f"(real box {L}); {time.time() - t0:.0f} s", flush=True)
    sim = Simulation(L=Ls, n=a.n, vols=Volume(vol, pixel_size=p), offsets=np.zeros((a.n, 2), np.float32),
                     amplitudes=np.ones(a.n, np.float32), seed=a.seed, pixel_size=p)

    path = os.path.join(a.out, "particles.mrcs")
    out = mrcfile.new_mmap(path, shape=(a.n, L, L), mrc_mode=2, overwrite=True)
    out.voxel_size = p
    c0 = Ls // 2 - L // 2
    noise_sd = None
    t0 = time.time()
    for i in range(0, a.n, a.batch):
        j = min(i + a.batch, a.n)
        img = torch.as_tensor(sim.clean_images[i:j].asnumpy(), dtype=torch.float64, device=dev)   # (b, Ls, Ls)
        H = ctf2d(Ls, p, dfU[i:j], dfV[i:j], ang[i:j], kv, cs, Q, dev)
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
                              rlnMicrographName="sim", rlnOpticsGroup=1, rlnDefocusU=dfU, rlnDefocusV=dfV,
                              rlnDefocusAngle=ang, rlnPhaseShift=0.0, rlnCtfBfactor=0.0, rlnCtfScalefactor=1.0,
                              rlnOriginXAngst=0.0, rlnOriginYAngst=0.0))
    starfile.write({"optics": optics, "particles": parts}, os.path.join(a.out, "particles.star"), overwrite=True)
    print(f"wrote {path} and particles.star ({a.n} images, noise sd {noise_sd:.4g}, per-pixel SNR {a.snr}; "
          f"{(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()