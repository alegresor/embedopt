"""Image moments (a, c2, c3) from a real RELION particle stack, and their comparison with a structure's moments.

Data model. I_j = s E(kappa) H_j(kappa) Vhat_j + N_j: unknown intensity scale and contrast sign s, resolution envelope
E(kappa) = exp(-dB kappa^2 / 4) (beam damage, detector, model B-factor mismatch), radial CTF H_j of each particle (its
own defocus; RELION convention up to a global sign, which s absorbs), stationary colored noise N with spectrum S.

Estimators. As moments.image_data, with every particle its own defocus group. With X~_j = H_j I_j,
    a(k)       = sum_j X~_j0(k) / sum_j H_j(k)^2
    c2_q(k1,k2) = [sum_j X~_jq(k1) conj X~_jq(k2) - Sigma_q(k1,k2) sum_j H_j(k1) H_j(k2)] / sum_j H_j(k1)^2 H_j(k2)^2
    c3_q1q2     = [sum_j X~_q1(a) X~_q2(b) X~_q3(c) - bias] / sum_j H_a^2 H_b^2 H_c^2,
    bias        = d_{q1,0} T(a;b,c) P_q2(b,c) + d_{q2,0} T(b;a,c) P_q1(a,c) + d_{q3,0} T(c;a,b) P_q1(a,b),
    T(a;b,c)    = sum_j X~_j0(a) H_j(b) H_j(c),
with Sigma, P the noise covariances of the polar coefficients for the corner-estimated spectrum (moments.ctf2d).
No binning of defocus. Exact for discrete groups too. Particles are split into two halves (even / odd rows):
the half-vs-half difference measures the sampling error.

Centering: none (picked coordinates as extracted; pose-free) or origins (rlnOriginX/YAngst from 3D refinement, which
carry pose information; for comparison only). The sign convention of the origins is determined from the data.

    python -m moments.real_data stack   --star S.star --root DIR --system 7N6N --center none    -> out/real/<tag>.npz
    python -m moments.real_data selftest [--system 7N6N]                                    (no data needed)
    python -m moments.real_data compare --data out/real/<tag>.npz --system 7N6N [--model pred.cif ...]
    python -m moments.real_data export  --data out/real/<tag>.npz --system 7N6N     -> <tag>_corr.npz (DATA= for M12/M3=corr)
"""
import argparse, os, re, time
import numpy as np
import torch

from moments.image_data import Accumulator, PolarGrid, model_moments, rel
from moments.image_moments import ImageLoss, ImageMoments
from moments.ctf2d import CornerPSD, noise_cov_psd
from moments.simulate import load_xstar


# ------------------------------------------------------------------------------------------------ CTF (RELION)
def wavelength(kv):
    V = kv * 1e3
    return 12.2643247 / np.sqrt(V * (1 + 0.978466e-6 * V))          # Angstrom


def bessel_j0(x, n=64):
    """J0(x) = mean over u of cos(x cos u) (trapezoid on the circle: exact to machine precision for |x| < ~20)."""
    u = 2 * np.pi * np.arange(n) / n
    return np.cos(np.asarray(x)[..., None] * np.cos(u)).mean(-1)


def radial_ctf(kappa, dfU, dfV, kv, cs_mm, Q, phase_deg=0.0, bfac=0.0, scale=1.0, astig_avg=True):
    """H_j(kappa), (B, NK): the in-plane average h_0 of the 2D CTF sin(chi_0 + A cos 2psi),
        h_0 = sin(chi_0) J0(A),  chi_0 = pi lam df k^2 - pi/2 Cs lam^3 k^4 + asin Q + phase,  A = pi lam (U - V)/2 k^2,
    (independent of the astigmatism angle), times scale exp(-bfac k^2 / 4). astig_avg=False: sin(chi_0) (mean defocus).
    RELION's CTF is -sin(...) of its argument; the global sign is absorbed in s."""
    col = lambda v: np.broadcast_to(np.asarray(v, float), np.shape(dfU))[:, None]          # per particle -> (B, 1)
    lam, k2 = wavelength(col(kv)), kappa[None] ** 2
    df = col((np.asarray(dfU) + np.asarray(dfV)) / 2)
    chi = np.pi * lam * df * k2 - np.pi / 2 * col(cs_mm) * 1e7 * lam**3 * k2**2 + np.arcsin(col(Q)) + np.deg2rad(col(phase_deg))
    H = np.sin(chi)
    if astig_avg:
        H = H * bessel_j0(np.pi * lam * col(np.asarray(dfU) - np.asarray(dfV)) / 2 * k2)
    return H * col(scale) * np.exp(-col(bfac) * k2 / 4)


# ------------------------------------------------------------------------------------------------ STAR / images
def read_particles(star):
    """RELION 3.1+ (optics + particles tables) or RELION <= 3.0 (one table, optics columns per particle). Pixel size
    from rlnImagePixelSize, or rlnDetectorPixelSize (um) / rlnMagnification; box size None if the STAR file lacks it
    (then read from the stack header)."""
    import starfile
    import pandas as pd

    d = starfile.read(star)
    if isinstance(d, pd.DataFrame):
        p, o = d, None
    else:
        p = d["particles"] if "particles" in d else list(d.values())[-1]
        o = d.get("optics")
    if o is not None and "rlnOpticsGroup" in p and "rlnOpticsGroup" in o:
        p = p.merge(o, on="rlnOpticsGroup", how="left", suffixes=("", "_optics"))
    col = lambda c, v: p[c].to_numpy(float) if c in p else np.full(len(p), v)
    if "rlnImagePixelSize" in p:
        px = float(p["rlnImagePixelSize"].iloc[0])
    elif "rlnDetectorPixelSize" in p and "rlnMagnification" in p:
        px = float(p["rlnDetectorPixelSize"].iloc[0]) * 1e4 / float(p["rlnMagnification"].iloc[0])
    else:
        raise SystemExit("no pixel size in the STAR file (rlnImagePixelSize or rlnDetectorPixelSize/rlnMagnification)")
    L = int(p["rlnImageSize"].iloc[0]) if "rlnImageSize" in p else None
    meta = dict(dfU=col("rlnDefocusU", 0), dfV=col("rlnDefocusV", 0), ang=col("rlnDefocusAngle", 0),
                kv=col("rlnVoltage", 300), cs=col("rlnSphericalAberration", 2.7), Q=col("rlnAmplitudeContrast", 0.1),
                phase=col("rlnPhaseShift", 0), bfac=col("rlnCtfBfactor", 0), scale=col("rlnCtfScalefactor", 1),
                ox=col("rlnOriginXAngst", 0) if "rlnOriginXAngst" in p else col("rlnOriginX", 0) * px,
                oy=col("rlnOriginYAngst", 0) if "rlnOriginYAngst" in p else col("rlnOriginY", 0) * px,
                p=px, L=L)
    idx, fn = zip(*(s.split("@") for s in p["rlnImageName"]))
    return meta, np.array(idx, int) - 1, np.array(fn)


def resolve(root, fn):
    """Strip leading path components of the STAR file names until they exist under root."""
    parts = fn.split("/")
    for k in range(len(parts)):
        if os.path.isfile(os.path.join(root, *parts[k:])):
            return k
    raise FileNotFoundError(f"{fn} not found under {root}")


def batches(root, idx, fn, rows, batch):
    """Yields (row indices, images (B, L, L) float64) in file order."""
    import mrcfile

    k = resolve(root, fn[rows[0]])
    order = rows[np.argsort(fn[rows], kind="stable")]
    uniq, start = np.unique(fn[order], return_index=True)
    buf_r, buf_x = [], []
    for f, rf in zip(uniq, np.split(order, start[1:])):
        rf = rf[np.argsort(idx[rf], kind="stable")]                # sequential reads within a file
        with mrcfile.mmap(os.path.join(root, *f.split("/")[k:]), mode="r", permissive=True) as m:
            data = m.data if m.data.ndim == 3 else m.data[None]
            for i in range(0, len(rf), batch):                     # one large stack: never load it whole
                r = rf[i:i + batch]
                buf_r.append(r); buf_x.append(np.asarray(data[idx[r]], np.float64))
                if sum(len(x) for x in buf_r) >= batch:
                    yield np.concatenate(buf_r), np.concatenate(buf_x); buf_r, buf_x = [], []
    if buf_r:
        yield np.concatenate(buf_r), np.concatenate(buf_x)


# ------------------------------------------------------------------------------------------------ mask
def soft_disk(L, p, r0, r1):
    """1 for r < r0, raised cosine to 0 at r1 (A), on the L x L pixel grid centred at L/2 ([y, x])."""
    n = (np.arange(L) - L / 2) * p
    r = np.hypot(n[:, None], n[None])
    return np.where(r < r0, 1.0, np.where(r < r1, 0.5 * (1 + np.cos(np.pi * (r - r0) / (r1 - r0))), 0.0))


def noise_cov_psd_masked(G, S, qmax2, Q3m, dev="cpu", mask=None):
    """moments.ctf2d.noise_cov_psd for noise multiplied by a real-space mask w before the polar transform: the
    coefficients of w N are those of N for the kernel Phi^w = IDFT(w * DFT(Phi)) (Phi_q(k) = sum_n a_q(n) e^{2 pi i k n/L}
    with a_q the pixel-space analysis function), so Sigma, P follow exactly from the same quadratic forms."""
    L, p, s, nphi = G.L_img, G.p, G.s, G.nphi
    phi = torch.as_tensor(2 * np.pi * np.arange(nphi) / nphi, dtype=torch.float64, device=dev)
    kk = torch.arange(L, dtype=torch.float64, device=dev)
    n = torch.arange(L, dtype=torch.float64, device=dev)
    W = None if mask is None else torch.as_tensor(mask, dtype=torch.float64, device=dev)

    def g(u):
        th = 2 * np.pi * (kk[None, :, None] * n[None, None, :] / L - u[:, None, None] * (n[None, None, :] - L / 2) * p)
        return torch.exp(1j * th).sum(-1)

    qs = np.arange(-qmax2, qmax2 + 1)
    St = torch.as_tensor(S, dtype=torch.float64, device=dev).reshape(-1)
    gxy = [(g(kap * torch.cos(phi)), g(kap * torch.sin(phi))) for kap in G.kappa]
    neg = ((-torch.arange(L, device=dev)) % L)
    negflat = (neg[:, None] * L + neg[None, :]).reshape(-1)
    c = s**2 / L**2
    NK = len(G.kappa)
    Sig = torch.zeros(len(qs), NK, NK, dtype=torch.complex128, device=dev)
    q3 = np.arange(-Q3m, Q3m + 1)
    P = torch.zeros(len(q3), len(G.shells3), len(G.shells3), dtype=torch.complex128, device=dev)
    shells3 = list(G.shells3)

    def phis(qv):
        E = torch.exp(-1j * torch.as_tensor(qv, dtype=torch.float64, device=dev)[:, None] * phi[None]) / nphi
        F = torch.stack([torch.einsum("qp,py,px->qyx", E, gy, gx) for gx, gy in gxy])          # (NK, q, L, L)
        if W is not None:
            F = torch.fft.ifft2(W * torch.fft.fft2(F))
        return F.reshape(NK, len(qv), -1)

    for i0 in range(0, len(qs), 16):
        qv = qs[i0:i0 + 16]
        F = phis(qv)
        Sig[i0:i0 + len(qv)] = c * torch.einsum("iqk,jqk->qij", F * St, F.conj())
    for i0 in range(0, len(q3), 16):
        qv = q3[i0:i0 + 16]
        Fs = phis(qv)[shells3]
        Fm = phis(-qv)[shells3][:, :, negflat]
        P[i0:i0 + len(qv)] = c * torch.einsum("iqk,jqk->qij", Fs * St, Fm)
    return Sig.cpu().numpy(), P.cpu().numpy()


# ------------------------------------------------------------------------------------------------ accumulation
class Extra:
    """CTF sums per half: sum H^2, sum H^2 H^2, sum H H (noise bias of c2), sum H^2 H^2 H^2 and T on third shells."""

    def __init__(self, G, dev):
        NK, S, z = len(G.kappa), G.nb3, lambda *s: torch.zeros(s, dtype=torch.float64, device=dev)
        self.d1, self.d2, self.w2, self.d3 = z(2, NK), z(2, NK, NK), z(2, NK, NK), z(2, S, S, S)
        self.T = torch.zeros(2, S, S, S, dtype=torch.complex128, device=dev)
        self.sh, self.dev = torch.as_tensor(G.shells3, device=dev), dev

    def add(self, H, X0, half):
        H, X0 = torch.as_tensor(H, device=self.dev), torch.as_tensor(X0, device=self.dev)   # (b, NK), X~_0 (b, NK)
        for h in (0, 1):
            m = torch.as_tensor(half == h, device=self.dev)
            Hh, Hs, Xs = H[m], H[m][:, self.sh], X0[m][:, self.sh]
            self.d1[h] += (Hh**2).sum(0)
            self.d2[h] += torch.einsum("ba,bc->ac", Hh**2, Hh**2)
            self.w2[h] += torch.einsum("ba,bc->ac", Hh, Hh)
            self.d3[h] += torch.einsum("ba,bd,bc->adc", Hs**2, Hs**2, Hs**2)
            Hc = Hs.to(Xs.dtype)                                                     # einsum needs one dtype
            self.T[h] += torch.einsum("ba,bd,bc->adc", Xs, Hc, Hc)


def estimate(acc, ex, G, Sig, P, halves=(0, 1), alpha=None, B2x=None):
    """Moments from the sums of the given halves (Sig: (L+1, NK, NK) q = 0..L; P: (2 Q3 + 1, S, S) q = -Q3..Q3).
    alpha (NK,): per-shell noise calibration, Sig(k1,k2) and P(b,c) scaled by sqrt(alpha alpha)."""
    h = list(halves)
    dev = ex.dev
    s1, s2, s3 = (x[h].sum(0) for x in (acc.s1, acc.s2, acc.s3))
    d1, d2, w2, d3, T = (x[h].sum(0) for x in (ex.d1, ex.d2, ex.w2, ex.d3, ex.T))
    if alpha is not None:
        r = np.sqrt(np.outer(alpha, alpha))
        Sig, P = Sig * r[None], P * r[np.ix_(G.shells3, G.shells3)][None]
    Sig, P = torch.as_tensor(Sig, device=dev), torch.as_tensor(P, device=dev)
    a = s1 / d1
    c2 = (s2 - Sig * w2[None] - (0 if B2x is None else torch.as_tensor(B2x, device=dev)[None])) / d2[None]
    Q3, qs = G.Q3, np.arange(-G.Q3, G.Q3 + 1)
    bias = torch.zeros_like(s3)
    bias[Q3] += torch.einsum("abc,qbc->qabc", T, P)                       # q1 = 0: T(a;b,c) P_q2(b,c)
    bias[:, Q3] += torch.einsum("bac,qac->qabc", T, P)                    # q2 = 0: T(b;a,c) P_q1(a,c)
    for k, q1 in enumerate(qs):                                           # q3 = 0: q2 = -q1, T(c;a,b) P_q1(a,b)
        bias[k, int(np.flatnonzero(qs == -q1)[0])] += torch.einsum("cab,ab->abc", T, P[k])
    c3 = (s3 - bias) / d3[None, None]
    return {k: v.cpu().numpy() for k, v in dict(a=a, c2=c2, c3=c3).items()}


class Detrend:
    """Least-squares plane mu + bx x + by y on the corner pixels (outside the inscribed circle), subtracted from the
    whole image: removes background offsets and ice gradients, which otherwise leak into the corner spectrum through
    the mask's transform and into the moments through the finite box."""

    def __init__(self, L):
        n = np.arange(L) - L / 2
        y, x = np.meshgrid(n, n, indexing="ij")
        self.m = ((x**2 + y**2) > (L / 2) ** 2).ravel()
        self.A = np.stack([np.ones(L * L), x.ravel() / L, y.ravel() / L], 1)           # (L^2, 3)
        self.pinv = np.linalg.pinv(self.A[self.m])                                    # (3, n_corner)
        self.stats = np.zeros(3)                                                      # sum mu^2, sum |b|^2, n

    def __call__(self, x):
        B, L, _ = x.shape
        f = x.reshape(B, -1)
        c = f[:, self.m] @ self.pinv.T                                                # (B, 3)
        self.stats += [(c[:, 0] ** 2).sum(), (c[:, 1:] ** 2).sum(), B]
        return (f - c @ self.A.T).reshape(B, L, L)


def origin_sign(G, meta, root, idx, fn, rows, n=3000):
    """Sign of the origins that best centres the particles: |sum_j H_j I_j0| on the shells, mid-weighted."""
    sel = rows[:n]
    score = {}
    for sgn in (0.0, 1.0, -1.0):
        num = 0
        for r, x in batches(root, idx, fn, sel, 1024):
            ok = np.isfinite(x).all((1, 2)) & (np.abs(x).max((1, 2)) < 1e3 * np.median(np.abs(x).std((1, 2))))
            r, x = r[ok], x[ok]
            x = Detrend(x.shape[-1])(x)
            H = ctf_of(meta, r, G.kappa)
            sh = None if sgn == 0 else sgn * np.stack([meta["ox"][r], meta["oy"][r]], 1)
            num = num + (H * G.coeffs(x, sh)[:, :, 0]).sum(0)
        score[sgn] = float((np.abs(num) * G.kappa**2).sum())
    return score


def ctf_of(meta, r, kappa):
    return radial_ctf(kappa, meta["dfU"][r], meta["dfV"][r], meta["kv"][r], meta["cs"][r], meta["Q"][r],
                      meta["phase"][r], meta["bfac"][r], meta["scale"][r], meta.get("astig_avg", True))


def cmd_stack(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    meta, idx, fn = read_particles(a.star)
    if meta["L"] is None:                                     # RELION <= 3.0: box size from the first stack's header
        import mrcfile
        k = resolve(a.root, fn[0])
        with mrcfile.open(os.path.join(a.root, *fn[0].split("/")[k:]), header_only=True, permissive=True) as m:
            meta["L"] = int(m.header.nx)
    atoms = load_xstar(a.system)
    G = PolarGrid(atoms, meta["L"], meta["p"], nb3=a.nb3, Q3=a.q3, stride3=a.s3stride)
    rows = np.arange(len(idx))
    if a.n and a.n < len(rows):
        rows = np.sort(np.random.default_rng(a.seed).choice(rows, a.n, replace=False))
    half = (rows % 2).astype(int)
    lam, k = wavelength(meta["kv"][0]), G.kappa[-1]
    dphi = np.pi * lam * np.abs(meta["dfU"] - meta["dfV"])[rows] / 2 * k**2
    print(f"{len(rows)} particles, box {meta['L']} px x {meta['p']} A, r_max {G.r_max:.1f} A, L {G.L}, nphi {G.nphi}")
    print(f"defocus {np.percentile((meta['dfU'] + meta['dfV'])[rows] / 2, [1, 50, 99]).round(0)} A; astigmatic phase "
          f"error at {k:.3f} 1/A (radial CTF): median {np.median(dphi):.2f}, 99% {np.percentile(dphi, 99):.2f} rad")
    meta["astig_avg"] = a.ctf == "avg"
    A99 = np.percentile(np.abs(meta["dfU"] - meta["dfV"])[rows], 99) * np.pi * lam / 2 * G.kappa**2
    print(f"CTF: {'in-plane average sin(chi0) J0(A)' if meta['astig_avg'] else 'mean defocus sin(chi0)'}; "
          f"99% astigmatic amplitude A < 0.3 rad up to shell {int((A99 < 0.3).sum())} of {len(G.kappa)} "
          f"(1/{1 / G.kappa[max(int((A99 < 0.3).sum()) - 1, 0)]:.1f} A); third-order shells end at shell {G.shells3[-1] + 1}")
    sgn = 0.0
    if a.center == "origins":
        sc = origin_sign(G, meta, a.root, idx, fn, rows)
        sgn = max((1.0, -1.0), key=sc.get)
        print(f"centering score (none / +origins / -origins): {sc[0.0]:.4g} / {sc[1.0]:.4g} / {sc[-1.0]:.4g}; using {sgn:+.0f}")
    acc, ex, psd, det = Accumulator(G, 2, dev), Extra(G, dev), CornerPSD(meta["L"], meta["p"]), Detrend(meta["L"])
    wmask = soft_disk(meta["L"], meta["p"], *a.mask) if a.mask else None
    if wmask is not None:
        print(f"soft circular mask: 1 for r < {a.mask[0]} A, raised cosine to 0 at {a.mask[1]} A")
    t0, seen, ref_std, bad, nrej = time.time(), 0, None, [], {}
    for r, x in batches(a.root, idx, fn, rows, a.batch):
        # screen: non-finite pixels, or corner std off by > a.screen x the median of the first batch
        f = x.reshape(len(x), -1)
        fin = np.isfinite(f).all(1)
        f = np.where(fin[:, None], f, 0.0)
        cstd, fstd, fmax = f[:, det.m].std(1), f.std(1), np.abs(f).max(1)
        if ref_std is None:
            ref_std = float(np.median(cstd[fin]))
        crit = dict(nonfinite=~fin,
                    corner_std=(cstd > a.screen * ref_std) | (cstd < ref_std / a.screen),
                    full_std=(fstd > a.screen * ref_std) | (fstd < ref_std / a.screen),
                    max_abs=fmax > a.max_sigma * ref_std)
        for k, v in crit.items():
            nrej[k] = nrej.get(k, 0) + int(v.sum())
        ok = ~np.any(list(crit.values()), 0)
        bad += [(fn[j], int(idx[j]) + 1, float(c), float(m)) for j, c, m in zip(r[~ok], fstd[~ok], fmax[~ok])]
        r, x = r[ok], x[ok]
        seen += int((~ok).sum())
        if not len(r):
            continue
        if a.detrend:
            x = det(x)
        psd.add(x)                                                           # corners: before the mask
        if wmask is not None:
            x = x * wmask
        H = ctf_of(meta, r, G.kappa)
        sh = None if sgn == 0 else sgn * np.stack([meta["ox"][r], meta["oy"][r]], 1)
        X = G.coeffs(x, sh) * H[:, :, None]                                   # X~ = H I
        hr = (r % 2).astype(int)
        acc.add(X, hr); ex.add(H, X[:, :, 0], hr)
        seen += len(r)
        if seen // a.log_every != (seen - len(r)) // a.log_every:
            el = time.time() - t0
            print(f"  {seen}/{len(rows)} ({el / 60:.1f} min, ~{el * (len(rows) / seen - 1) / 60:.0f} min left)", flush=True)
    S = psd.spectrum()
    rej = a.out.replace(".npz", "_rejected.txt")
    with open(rej, "w") as f:
        f.write("file\timage\tstd\tmax_abs\n")
        f.writelines(f"{n}\t{i}\t{c:.4g}\t{m:.4g}\n" for n, i, c, m in bad)
    nbf = len({b[0] for b in bad})
    print(f"screening: reference corner std {ref_std:.3f}; rejected {len(bad)} of {len(rows)} images in {nbf} files "
          f"(by criterion, overlapping: {nrej}) -> {rej}")
    if a.detrend:
        mu2, b2, nn = det.stats
        print(f"removed background: rms offset {np.sqrt(mu2 / nn):.3f}, rms gradient {np.sqrt(b2 / nn / 2):.3f} per box; "
              f"corner noise variance after detrending {S.mean():.3f}")
    SigF, P = noise_cov_psd_masked(G, S, G.L, G.Q3, dev, wmask)
    Sig = SigF[G.L:]                                                          # q = 0..L
    full, h0, h1 = estimate(acc, ex, G, Sig, P), estimate(acc, ex, G, Sig, P, (0,)), estimate(acc, ex, G, Sig, P, (1,))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez(a.out, **full, kappa=G.kappa, nb3=G.nb3, Q3=G.Q3, L=G.L, shells3=G.shells3, n_images=len(rows) - len(bad), n_rejected=len(bad), mask_r0=a.mask[0] if a.mask else 0.0,
             mask_r1=a.mask[1] if a.mask else 0.0, ctf=a.ctf, detrend=a.detrend, psd_profile=S[0, : meta["L"] // 2],
             r_max=G.r_max, L_img=meta["L"], pixel=meta["p"], center=a.center, origin_sign=sgn, system=a.system,
             noise_var=float(S.mean()), **{f"h0_{k}": v for k, v in h0.items()}, **{f"h1_{k}": v for k, v in h1.items()},
             Sig=Sig, P=P, **{f"sum_{k}": getattr(acc, k).cpu().numpy() for k in ("s1", "s2", "s3")},
             **{f"sum_{k}": getattr(ex, k).cpu().numpy() for k in ("d1", "d2", "w2", "d3", "T")})
    print(f"wrote {a.out} ({(time.time() - t0) / 60:.1f} min; corner noise variance {S.mean():.3f})")


# ------------------------------------------------------------------------------------------------ comparison
class _Sums:
    def __init__(self, D, keys, dev):
        for k in keys:
            setattr(self, k, torch.as_tensor(D[f"sum_{k}"], device=dev))
        self.dev = dev


def recalibrate(D, G, atoms, dev, margin, alpha_from=None, emp=False):
    """Per-shell noise scale alpha_k from in-plane orders beyond the particle's bandlimit, q > 2 pi k r_p + margin,
    where the raw sums S2_q(k,k) are noise only; then re-estimate with Sig, P scaled by sqrt(alpha alpha)."""
    X = np.asarray(atoms.coord, float)
    rp = np.linalg.norm(X - X.mean(0), axis=1).max()
    if float(D.get("mask_r1", 0)) > 0:                       # masked: anything inside the mask may carry signal
        rp = float(D["mask_r1"])
    acc, ex = _Sums(D, ("s1", "s2", "s3"), dev), _Sums(D, ("d1", "d2", "w2", "d3", "T"), dev)
    if alpha_from is not None:                     # masked data: noise is band-limited in q too; reuse alpha
        alpha = alpha_from
        print("   noise calibration: alpha taken from the unmasked data: " + " ".join(f"{v:.3f}" for v in alpha))
        est = lambda h: estimate(acc, ex, G, D["Sig"], D["P"], h, alpha)
        return est((0, 1)), [est((0,)), est((1,))]
    if float(D.get("mask_r1", 0)) > 0:
        raise SystemExit("masked data: pass --alpha-from <unmasked .npz of the same particles> (or --no-calib)")
    S2 = D["sum_s2"].sum(0)                                                    # (L+1, NK, NK), both halves
    B2 = D["Sig"] * D["sum_w2"].sum(0)[None]
    qv, K = np.arange(S2.shape[0]), G.kappa
    alpha, snr = np.full(len(K), np.nan), np.full(len(K), np.nan)
    print(f"   noise calibration from signal-free orders (r_p = {rp:.1f} A, margin {margin}):")
    print("   shell  q_s  #q   alpha    signal/noise power (calibrated)")
    for k in range(len(K)):
        qs = int(np.ceil(2 * np.pi * K[k] * rp)) + margin
        free = qv > qs
        if free.sum() >= 3:
            alpha[k] = S2[free, k, k].real.sum() / B2[free, k, k].real.sum()
        sig = (S2[:, k, k].real - alpha[k] * B2[:, k, k].real).sum()
        snr[k] = sig / (alpha[k] * B2[:, k, k].real.sum())
        print(f"   {k + 1:>5}  {qs:>3}  {int(free.sum()):>3}  {alpha[k]:.4f}   {snr[k]:+.2e}")
    if np.isnan(alpha).any():                                                  # shells without free orders: neighbour
        good = ~np.isnan(alpha)
        alpha = np.interp(np.arange(len(K)), np.flatnonzero(good), alpha[good])
    if not emp:
        est = lambda h: estimate(acc, ex, G, D["Sig"], D["P"], h, alpha)
        return est((0, 1)), [est((0,)), est((1,))]
    # empirical correction of the whole c2 noise term: delta_ij = mean over q beyond both shells' band limits of
    # (raw sum - calibrated model bias), per half
    qsk = np.array([int(np.ceil(2 * np.pi * K[k] * rp)) + margin for k in range(len(K))])
    r = np.sqrt(np.outer(alpha, alpha))

    def delta(h):
        S2h = D["sum_s2"][list(h)].sum(0)
        B2h = D["Sig"] * r[None] * D["sum_w2"][list(h)].sum(0)[None]
        dl = np.zeros(S2h.shape[1:], complex)
        for i in range(len(K)):
            for j in range(len(K)):
                free = qv > max(qsk[i], qsk[j])
                if free.sum() >= 3:
                    dl[i, j] = (S2h[free, i, j] - B2h[free, i, j]).mean()
        return dl, B2h

    dl, B2f = delta((0, 1))
    diag = np.sqrt(np.abs(np.einsum("qkk->k", B2f) / B2f.shape[0]))
    rel = np.abs(dl) / np.outer(diag, diag)
    NK = len(K)
    print("   empirical c2 noise correction |delta| / noise, mean over pairs at separation d = 1..4: "
          + ", ".join(f"{np.mean([rel[i, i + d] for i in range(NK - d)]):.1e}" for d in range(1, 5)))
    est = lambda h: estimate(acc, ex, G, D["Sig"], D["P"], h, alpha, delta(h)[0])
    return est((0, 1)), [est((0,)), est((1,))]


def alpha_of(path, G, atoms, dev, margin):
    """alpha_k of an unmasked stack (for masked stacks of the same particles)."""
    D = dict(np.load(path))
    X = np.asarray(atoms.coord, float)
    rp = np.linalg.norm(X - X.mean(0), axis=1).max()
    S2, B2 = D["sum_s2"].sum(0), D["Sig"] * D["sum_w2"].sum(0)[None]
    qv, K = np.arange(S2.shape[0]), G.kappa
    al = np.full(len(K), np.nan)
    for k in range(len(K)):
        free = qv > int(np.ceil(2 * np.pi * K[k] * rp)) + margin
        if free.sum() >= 3:
            al[k] = S2[free, k, k].real.sum() / B2[free, k, k].real.sum()
    good = ~np.isnan(al)
    return np.interp(np.arange(len(K)), np.flatnonzero(good), al[good])


def fit_scale(a_d, a_m, kappa, sl):
    """(s, dB) minimizing sum_k |a_d - s exp(-dB k^2 / 4) a_m|^2 over shells sl: dB on a grid, s in closed form."""
    best = None
    for dB in np.linspace(-300, 1500, 1801):
        u = np.exp(-dB * kappa[sl] ** 2 / 4) * a_m[sl]
        s = np.real(np.vdot(u, a_d[sl])) / np.vdot(u, u).real
        r = np.linalg.norm(a_d[sl] - s * u) ** 2
        if best is None or r < best[2]:
            best = (s, dB, r)
    return best[0], best[1]


def shell_envelope(d, m, sign):
    """Free per-shell envelope from the power: e_k^2 = sum_q c2d_q(k,k) / sum_q c2m_q(k,k) (Wilson-plot scaling);
    sign from the first moment's lowest shell. Returns signed e (NK,) with e = s E(kappa)."""
    pd = np.einsum("qkk->k", d["c2"]).real
    pm = np.einsum("qkk->k", m["c2"]).real
    if (pd <= 0).any():
        print(f"   WARNING: non-positive data power in shells {list(np.flatnonzero(pd <= 0) + 1)} (noise over-subtracted); "
              f"envelope set to NaN there")
    return sign * np.sqrt(np.where(pd > 0, pd, np.nan) / pm)


def normalize(m, s, dB, kappa, sh3, e=None):
    """Divide out s E(kappa): E = exp(-dB k^2 / 4) with scale s, or a given signed per-shell e (then s, dB unused)."""
    e = s * np.exp(-dB * kappa**2 / 4) if e is None else e
    es = e[sh3]
    return dict(a=m["a"] / e, c2=m["c2"] / (e[:, None] * e[None]),
                c3=m["c3"] / (es[:, None, None] * es[None, :, None] * es[None, None]))


# ------------------------------------------------------------------------------------------------ bias-free comparison
def biasfree_masks(G, dmin):
    """c2: shell pairs |k1 - k2| >= dmin (noise correlated only through the box kernel); c3: blocks with q1, q2, q3 != 0
    (the bias T P lives only in blocks with a zero index). Both free of noise bias for any stationary noise."""
    NK, qs = len(G.kappa), np.arange(-G.Q3, G.Q3 + 1)
    k = np.arange(NK)
    M2 = np.broadcast_to(np.abs(k[:, None] - k[None]) >= dmin, (G.L + 1, NK, NK))
    q3 = -(qs[:, None] + qs[None])
    M3 = ((qs[:, None] != 0) & (qs[None] != 0) & (q3 != 0))[:, :, None, None, None]
    return M2, np.broadcast_to(M3, (len(qs), len(qs)) + (G.nb3,) * 3)


def offdiag_envelope(d2, m2, M2, sign, iters=200):
    """Per-shell e minimizing sum_{M2} |c2d(k1,k2) - e1 e2 c2m(k1,k2)|^2 (alternating least squares), signed."""
    W = M2[0].astype(float)
    num = np.einsum("qij,qij->ij", np.conj(m2), d2).real * W                    # <c2m, c2d> per pair
    den = np.einsum("qij,qij->ij", np.conj(m2), m2).real * W
    e = np.sqrt(np.maximum(np.abs(num).sum(1) / den.sum(1), 1e-300))
    for _ in range(iters):     # simultaneous update maps c e -> e / c (period-2 cycle); the geometric mean removes it
        e = np.sqrt(e * np.maximum((num @ e) / (den @ e**2), 1e-12))
    return sign * e


def mrel(d, m, M):
    return float(np.linalg.norm((d - m)[M]) / np.linalg.norm(m[M]))


def pair_corr(x, y, axes):
    """Normalized correlation Re<x, y> / (|x| |y|) over `axes`, per remaining index (scale-invariant per block)."""
    num = np.sum(np.conj(x) * y, axis=axes).real
    return num / np.sqrt(np.sum(np.abs(x) ** 2, axis=axes) * np.sum(np.abs(y) ** 2, axis=axes) + 1e-300)


def correlations(data, halves, m, G, dmin):
    """rho2[i,j] over q for c2 shell pairs |i-j| >= dmin; rho3[a,b,c] over nonzero-q blocks for c3 shell triples.
    Also the half-vs-half correlations (reproducibility of each entry in the data)."""
    M2, M3 = biasfree_masks(G, dmin)
    pairs = M2[0]
    r2 = pair_corr(m["c2"], data["c2"], 0)
    h2 = pair_corr(halves[0]["c2"], halves[1]["c2"], 0)
    keep = M3[:, :, 0, 0, 0]
    c3m, c3d = m["c3"][keep], data["c3"][keep]                              # (nblocks, S, S, S)
    r3 = pair_corr(c3m, c3d, 0)
    h3 = pair_corr(halves[0]["c3"][keep], halves[1]["c3"][keep], 0)
    return r2, h2, pairs, r3, h3


_BASIS = {}                                                  # basis moments per (structure coefficients, P)


def sh_density(P, odd=False):
    """moments.pose_moments.SHDensity (even degrees 2..P), or with all degrees 1..P (odd=True): the odd part of nu
    (nu(n) != nu(-n)) weights Im c3 (images from -n are mirror images of those from n; c2 cannot see it)."""
    from moments.pose_moments import SHDensity

    d = SHDensity(P)
    if odd:
        d.terms = []
        for p in range(1, P + 1):
            d.terms.append((p, 0, 0))
            for u in range(1, p + 1):
                d.terms += [(p, u, 1), (p, u, 2)]
        d.K = len(d.terms)
    return d


def fit_pose_corr(A, im, G, data, rel2, rel3, keep3, P, dev, sign3=1.0, mix=None, odd=False):
    """Viewing density nu_theta (real even SH up to P, moments.pose_moments) maximizing the mean c2 + c3 correlation
    with the data over the reproduced entries; nu >= 0 at 400 directions. Moments are affine in t = (1, theta), so
    each entry's correlation is (n.t) / sqrt(t'Gt |d|^2) with n, G precomputed: exact objective and gradient."""
    from scipy.optimize import minimize
    from moments.pose_moments import PoseMoments, SHDensity, collocation

    pm = PoseMoments(int(im.L), int(im.LB), int(im.nphi), len(G.kappa), np.asarray(G.shells3), int(G.Q3), P=P, dtype=np.complex64,
                     backend="torch", device=dev)
    dens = sh_density(P, odd)
    np_ = lambda x: x.detach().cpu().numpy().astype(np.complex128) if torch.is_tensor(x) else np.asarray(x, np.complex128)
    c2, c3 = 0, 0
    for Ai, wi in (mix or [(A, 1.0)]):                  # mixture: moments are linear in the particle fractions
        key = (np.shape(Ai), complex(np.asarray(Ai).sum()), float(np.abs(np.asarray(Ai)).sum()), P, odd)   # content
        if key not in _BASIS:
            basis = pm.basis_moments(torch.as_tensor(Ai, dtype=torch.complex64, device=dev), dens, third=True)
            _BASIS[key] = (np.stack([np_(b["c2"]) for b in basis])[:, :, rel2],
                           np.stack([np_(b["c3"]) for b in basis])[:, keep3][..., rel3])
        b2, b3 = _BASIS[key]
        c2, c3 = c2 + wi * b2, c3 + wi * b3                                        # (K+1, q, E2), (K+1, blocks, E3)
        if odd and wi == (mix or [(A, 1.0)])[0][1]:
            io = [k + 1 for k, t in enumerate(dens.terms) if t[0] % 2 == 1]
            r = lambda b: float(np.linalg.norm(b[io]) / np.linalg.norm(b[0]) / np.sqrt(len(io)))
            print(f"      odd-degree basis moments, rms relative to uniform: c2 {r(b2):.1e}, c3 {r(b3):.1e}")
    d2, d3 = data["c2"][:, rel2], data["c3"][keep3][..., rel3]
    terms = []
    for c, d, sg in ((c2, d2, 1.0), (c3, d3, sign3)):
        n = sg * np.einsum("kqe,qe->ke", np.conj(c), d).real                     # (K+1, E)
        Gm = np.einsum("kqe,lqe->kle", np.conj(c), c).real                       # (K+1, K+1, E)
        nd = np.sqrt((np.abs(d) ** 2).sum(0))
        terms.append((n, Gm, nd))

    def f(th):
        t = np.concatenate([[1.0], th])
        val, grad = 0.0, np.zeros_like(t)
        for n, Gm, nd in terms:
            a = t @ n                                                              # (E,)
            Gt = np.einsum("kle,l->ke", Gm, t)
            b = np.maximum(t @ Gt, 1e-300)
            rho = a / (np.sqrt(b) * nd)
            val += rho.mean()
            grad += ((n / (np.sqrt(b) * nd) - Gt * a / (b**1.5 * nd)).mean(1))
        return -val, -grad[1:]

    Phi = dens.basis_values(collocation(400)).T                                    # (400, K)
    cons = dict(type="ineq", fun=lambda th: 1 + Phi @ th, jac=lambda th: Phi)
    r = minimize(f, np.zeros(dens.K), jac=True, constraints=[cons], method="SLSQP", options=dict(maxiter=300))
    t = np.concatenate([[1.0], r.x])
    rho = [(t @ n) / (np.sqrt(np.einsum("k,kle,l->e", t, Gm, t)) * nd) for n, Gm, nd in terms]
    nu = 1 + Phi @ r.x
    return dict(c2=float(rho[0].mean()), c3=float(rho[1].mean()), nu_max=float(nu.max()), nu_min=float(nu.min()),
                uniform=(-f(np.zeros(dens.K))[0]), ok=bool(r.success), msg=str(r.message), theta=r.x, dens=dens)


def mixture_scan(a, G, atoms, data, halves, dev, rel2, rel3):
    """Correlation of (1-w) m(x*) + w m(other) with the data over particle fractions w (uniform viewing density, and
    with a fitted density if --pose-fit)."""
    other = structure_atoms(a.mix_with)
    m0, im, A0 = model_moments(G, atoms, dev)
    m1, _, A1 = model_moments(G, other, dev)
    m0, m1 = ({k: v.detach().cpu().numpy() for k, v in m.items() if k in ("a", "c2", "c3")} for m in (m0, m1))
    keep3 = biasfree_masks(G, a.dmin)[1][:, :, 0, 0, 0]
    print(f"\n   mixture of x* and {os.path.basename(a.mix_with)} (particle fraction w of the latter; reproduced entries)")
    print("        w    c2 corr   c3 corr" + ("    c2 / c3 with fitted density" if a.pose_fit else ""))
    for w in a.mix_w:
        mw = {k: (1 - w) * m0[k] + w * m1[k] for k in ("a", "c2", "c3")}
        r2, _, _, r3, _ = correlations(data, halves, mw, G, a.dmin)
        line = f"    {w:5.2f}    {r2[rel2].mean():+.3f}    {r3[rel3].mean():+.3f}"
        if a.pose_fit:
            pf = fit_pose_corr(A0, im, G, data, rel2, rel3, keep3, a.pose_fit, dev, mix=[(A0, 1 - w), (A1, w)])
            line += f"         {pf['c2']:+.3f} / {pf['c3']:+.3f}"
        print(line, flush=True)


def model_moments_B(G, atoms, B, dev, offset=None):
    """moments.image_data.model_moments with per-atom isotropic B-factors B (N,) instead of a uniform 50 A^2, and
    optionally about the point (centre of mass - offset) instead of the centre of mass (particles centred on a
    refinement box whose centre is not the complex's centre of mass; offset = map centre of mass - box centre)."""
    from moments import image_checks as ic
    from moments.invariants import form_factors
    from moments.image_moments import ImageMoments

    x = atoms.coord.astype(np.float64)
    x = x - x.mean(0) + (0 if offset is None else np.asarray(offset, float))
    rho = form_factors(atoms.element, G.kappa, 0.0) * np.exp(-np.asarray(B, float)[:, None] * G.kappa[None] ** 2 / 4)
    omega, WYc = ic.s2_quadrature64(G.L)
    A = ic.coefficients64(x, rho, G.kappa, omega, WYc)
    im = ImageMoments(G.kappa, G.r_max, L=G.L, nb3=G.nb3, Q3=G.Q3, dev=dev, dtype=torch.float64)
    m = im.moments(torch.as_tensor(A, dtype=torch.complex128, device=dev))
    return {k: v.detach().cpu().numpy() for k, v in m.items() if k in ("a", "c2", "c3")}, im, A


def deposited_B(atoms, cif):
    """Per-atom B of x* from the deposited mmCIF, matched by (chain, residue, atom name); missing -> median."""
    import biotite.structure.io.pdbx as pdbx

    st = pdbx.get_structure(pdbx.CIFFile.read(cif), model=1, extra_fields=["b_factor"])
    lut = {(c, int(r), n): float(b) for c, r, n, b in zip(st.chain_id, st.res_id, st.atom_name, st.b_factor)}
    B = np.array([lut.get((c, int(r), n), np.nan) for c, r, n in zip(atoms.chain_id, atoms.res_id, atoms.atom_name)])
    miss = np.isnan(B)
    B[miss] = np.nanmedian(B)
    return B, int(miss.sum())


def bfactor_scan(a, G, atoms, data, halves, dev, rel2, rel3):
    """Correlation of x* with per-atom B = mean + gamma (B_dep - mean) (gamma = 0: uniform; 1: deposited)."""
    B, nmiss = deposited_B(atoms, a.bfactor_cif)
    mu = B.mean()
    keep3 = biasfree_masks(G, a.dmin)[1][:, :, 0, 0, 0]
    print(f"\n   x* with deposited per-atom B-factors ({a.bfactor_cif}; {nmiss} of {len(B)} atoms unmatched -> median): "
          f"mean {mu:.0f}, 5/50/95% {np.percentile(B, [5, 50, 95]).round(0)} A^2")
    print("    gamma    c2 corr   c3 corr" + ("    c2 / c3 with fitted density" if a.pose_fit else ""))
    for g in a.bgamma:
        Bg = np.maximum(mu + g * (B - mu), 0.0)
        m, im, A = model_moments_B(G, atoms, Bg, dev)
        r2, _, _, r3, _ = correlations(data, halves, m, G, a.dmin)
        line = f"    {g:5.2f}    {r2[rel2].mean():+.3f}    {r3[rel3].mean():+.3f}"
        if a.pose_fit:
            pf = fit_pose_corr(A, im, G, data, rel2, rel3, keep3, a.pose_fit, dev)
            line += f"         {pf['c2']:+.3f} / {pf['c3']:+.3f}"
        print(line, flush=True)


def star_directions(star):
    """Candidate viewing directions of the deposited poses in the map frame, for the two readings of RELION's
    A(rot, tilt, psi) = R_z(psi) R_y(tilt) R_z(rot): third row d = (cos rot sin tilt, sin rot sin tilt, cos tilt)
    (our pose g = A^T) or third column d' = (-cos psi sin tilt, sin psi sin tilt, cos tilt) (g = A), each with +/-."""
    import starfile

    p = starfile.read(star)["particles"]
    rot, tilt, psi = (np.deg2rad(p[c].to_numpy(float)) for c in ("rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi"))
    row = np.stack([np.cos(rot) * np.sin(tilt), np.sin(rot) * np.sin(tilt), np.cos(tilt)], 1)
    col = np.stack([-np.cos(psi) * np.sin(tilt), np.sin(psi) * np.sin(tilt), np.cos(tilt)], 1)
    return {"+row": row, "-row": -row, "+col": col, "-col": -col}


def vmf_kde(d, kappa):
    """nu(n) = 4 pi mean_j vMF(n; d_j, kappa) (mean 1 over S^2); evaluated in chunks."""
    c = kappa / (4 * np.pi * np.sinh(kappa)) if kappa < 300 else None

    def fn(n):
        n = np.asarray(n, float)
        flat = n.reshape(-1, 3)
        out = np.empty(len(flat))
        for i in range(0, len(flat), 4096):
            dots = flat[i:i + 4096] @ d.T                                   # (b, N)
            if c is not None:
                out[i:i + 4096] = 4 * np.pi * c * np.exp(kappa * dots).mean(1)
            else:                                                        # large kappa: stable form
                out[i:i + 4096] = 2 * kappa * np.exp(kappa * (dots - 1)).mean(1)
        return out.reshape(n.shape[:-1])
    return fn


def oracle_pose(a, G, models, data, halves, dev, rel2, rel3, fitted):
    """Moments of each structure under the depositors' viewing-direction density (vMF-smoothed, not band-limited at
    the c3 nodes; c2 alpha-Fourier truncated at U = P), for d and -d (convention check)."""
    from moments.pose_moments import PoseMoments, collocation

    V = star_directions(a.pose_star)
    rng = np.random.default_rng(0)
    sub = rng.choice(len(V["+row"]), min(a.pose_sub, len(V["+row"])), replace=False)
    P = a.pose_P
    print(f"\n   depositors' viewing density ({a.pose_star}; {len(sub)} directions, vMF kappa {a.pose_kappa:g} "
          f"(~{np.degrees(1 / np.sqrt(a.pose_kappa)):.0f} deg), c2 alpha-band U = {P})")
    col = collocation(400)
    ref = [(n, pf) for n, pf in fitted if "8EY2" in n] or fitted[:1]
    scores = {}
    for key, d in V.items():
        nu_c = vmf_kde(d[sub], a.pose_kappa)(col)
        cc = [np.corrcoef(1 + pf["dens"].basis_values(col).T @ pf["theta"], nu_c)[0, 1] for _, pf in fitted]
        scores[key] = cc[[n for n, _ in fitted].index(ref[0][0])] if ref else 0.0
        print(f"   n = {key}: nu in [{nu_c.min():.2f}, {nu_c.max():.2f}]; corr with the fitted densities: "
              + ", ".join(f"{n[:12]} {c:+.2f}" for (n, _), c in zip(fitted, cc)))
    best = max(scores, key=scores.get)
    print(f"   using n = {best} (best match to {ref[0][0] if ref else 'the first'} fitted density, {scores[best]:+.2f})")
    fn = vmf_kde(V[best][sub], a.pose_kappa)
    for name, at in models:
        m0, im, A = model_moments(G, at, dev)
        pm = PoseMoments(int(im.L), int(im.LB), int(im.nphi), len(G.kappa), np.asarray(G.shells3), int(G.Q3),
                         P=P, dtype=np.complex64, backend="torch", device=dev)
        nf, nn = pm.of_function(fn)
        m = pm.moments(torch.as_tensor(A, dtype=torch.complex64, device=dev), nf, nn, third=True)
        m = {k: (v.detach().cpu().numpy().astype(np.complex128) if torch.is_tensor(v) else v) for k, v in m.items()}
        r2, _, _, r3, _ = correlations(data, halves, m, G, a.dmin)
        print(f"      {name[:32]:<32} c2 {r2[rel2].mean():+.3f}   c3 {r3[rel3].mean():+.3f}", flush=True)


_SM_CACHE = {}


class ShiftedMoments:
    """Image moments of a fixed structure about the point (centre of mass + delta), on the lowest n shells of G, and
    their mean per-entry correlation with the data over the reproduced entries (c2 pairs rel2, c3 triples rel3 in the
    nonzero-index blocks keep3). A shift only multiplies Vhat on the S^2 nodes by exp(2 pi i kappa omega . delta), so
    Vhat is computed once. n < NK gives a coarser level: bandlimit of shell n, lowest min(n, nb3) third-order shells,
    data sliced to match (in-plane orders q <= L_n of c2). Calls are batched over delta (vmap) without gradients."""

    def __init__(self, G, atoms, data, rel2, rel3, keep3, n, dev, dtype=torch.float64):
        from moments import image_checks as ic
        from moments.invariants import form_factors

        NK = len(G.kappa)
        n, s3 = min(n, NK), min(G.nb3, n)
        if not np.array_equal(G.shells3[:s3], np.arange(s3)):
            raise ValueError("coarse levels need the lowest third-order shells (S3STRIDE=0)")
        key = (id(G), n, dtype, str(dev))          # the grid's quadrature (O(L^4.5) to build) is shared by all structures
        if key not in _SM_CACHE:
            im = ImageMoments(G.kappa[:n], G.r_max, L=G.L if n == NK else None, nb3=s3, Q3=G.Q3, dev=dev, dtype=dtype)
            _SM_CACHE[key] = (im, *ic.s2_quadrature64(im.L))
        self.im, om, WYc = _SM_CACHE[key]
        im = self.im
        x = torch.as_tensor(atoms.coord - atoms.coord.mean(0), dtype=torch.float64, device=dev)
        rho = torch.as_tensor(form_factors(atoms.element, G.kappa[:n], 50.0), dtype=torch.float64, device=dev)
        self.om = torch.as_tensor(om, dtype=torch.float64, device=dev)
        self.K = torch.as_tensor(G.kappa[:n], dtype=torch.float64, device=dev)
        V = torch.zeros(n, len(om), dtype=torch.complex128, device=dev)
        for k in range(n):                                 # Vhat(kappa omega) = sum_n rho_n e^{-2 pi i kappa omega . x_n}
            for i in range(0, len(x), 2048):
                V[k] += rho[i:i + 2048, k].to(V.dtype) @ torch.exp(-2j * np.pi * self.K[k] * (x[i:i + 2048] @ self.om.T))
        self.V, self.WYc = V.to(im.cdt), torch.as_tensor(WYc, dtype=im.cdt, device=dev)
        T = lambda a: torch.as_tensor(np.array(a), device=dev)
        self.m2, self.m3, self.k3 = T(rel2[:n, :n]), T(rel3[:s3, :s3, :s3]), T(keep3)
        self.d2 = T(data["c2"][: im.L + 1, :n, :n])[:, self.m2].to(torch.complex128)            # (q, E2)
        self.d3 = T(data["c3"][..., :s3, :s3, :s3])[self.k3][..., self.m3].to(torch.complex128)  # (blocks, E3)
        self.n, self.e2, self.e3 = n, int(self.m2.sum()), int(self.m3.sum())

    @staticmethod
    def _rho(x, d):
        x = x.to(torch.complex128)
        return ((x.conj() * d).real.sum(0) / (x.abs().pow(2).sum(0) * d.abs().pow(2).sum(0)).sqrt().clamp_min(1e-300)).mean()

    def _corr(self, A):
        m = self.im.moments(A, third=self.e3 > 0)
        nan = torch.full((), float("nan"), dtype=torch.float64, device=A.device)
        r2 = self._rho(m["c2"][:, self.m2], self.d2) if self.e2 else nan
        r3 = self._rho(m["c3"][self.k3][..., self.m3], self.d3) if self.e3 else nan
        return torch.stack([r2, r3])

    def __call__(self, delta, chunk=16):
        """delta (B, 3) in A -> (B, 2): mean c2 and c3 correlation (nan where a level has no reproduced entries)."""
        ph = 2 * np.pi * self.K[None, :, None] * (delta.to(torch.float64) @ self.om.T)[:, None, :]   # (B, n, nodes)
        A = lambda sl: (self.V[None] * torch.polar(torch.ones_like(ph[sl]), ph[sl]).to(self.V.dtype)) @ self.WYc
        if torch.is_grad_enabled():
            return torch.stack([self._corr(A(slice(b, b + 1))[0]) for b in range(len(delta))])
        return torch.cat([torch.func.vmap(self._corr)(A(slice(b, b + chunk))) for b in range(0, len(delta), chunk)])


def offset_score(r, mode="sum"):
    """Objective of the centre fit from (.., 2) correlations [c2, c3]: their sum (missing terms count 0) or c3 alone."""
    r = torch.nan_to_num(r, nan=0.0)
    return r[..., 1] if mode == "c3" else r.sum(-1)


def fit_offset(G, atoms, data, rel2, rel3, keep3, dev, radius=30.0, step=2.5, n0=5, n1=8, top=6, iters=30, mode="sum",
               starts=None):
    """Particle centre relative to the structure's centre of mass, fitted from the data: delta maximizing the c2 + c3
    correlation (mode sum) or the c3 correlation (mode c3). Coarse to fine: (1) exhaustive grid of spacing `step` over
    the ball |delta| <= radius on the lowest n0 shells (bandlimit ~ 1 / kappa_n0, c3 included), (2) the `top` local
    maxima of the grid plus delta = 0, each refined by L-BFGS on the lowest n1 shells and then on the full grid,
    (3) distinct optima ranked by the full-grid score. Returns (candidates sorted best first: dicts delta, c2, c3,
    score), (c2, c3) at delta = 0. starts (list of (3,) arrays): skip (1), refine only from these (local fit)."""
    if starts is not None:           # local: full grid only, single precision, few steps (starts are near optima)
        lv = [ShiftedMoments(G, atoms, data, rel2, rel3, keep3, len(G.kappa), dev, torch.float32)]
        starts = [torch.as_tensor(np.asarray(d, float), dtype=torch.float64, device=dev) for d in starts]
        S = D = torch.zeros(1, dtype=torch.float64, device=dev)
        return _refine_offset(lv, starts, S, D, min(iters, 8), mode, dev, local=True)
    lv = [ShiftedMoments(G, atoms, data, rel2, rel3, keep3, n, dev) for n in (n1, len(G.kappa))]
    L0 = ShiftedMoments(G, atoms, data, rel2, rel3, keep3, n0, dev, torch.float32)
    g = torch.arange(-radius, radius + 1e-9, step, dtype=torch.float64, device=dev)
    D = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    inside = D.norm(dim=1) <= radius + 1e-9
    S = torch.full((len(D),), -float("inf"), dtype=torch.float64, device=dev)
    with torch.no_grad():
        S[inside] = offset_score(L0(D[inside], chunk=64), mode)
        C = S.reshape(1, 1, *(len(g),) * 3)
        peak = (C == torch.nn.functional.max_pool3d(C, 3, 1, 1)).flatten() & inside
    idx = torch.nonzero(peak).flatten()
    starts = [D[i] for i in idx[S[idx].argsort(descending=True)][:top]] + [torch.zeros(3, dtype=torch.float64, device=dev)]
    return _refine_offset(lv, starts, S, D, iters, mode, dev)


def _refine_offset(lv, starts, S, D, iters, mode, dev, local=False):
    out = []
    for d0 in starts:
        d = d0.clone().requires_grad_(True)
        for f in lv:
            opt = torch.optim.LBFGS([d], lr=1, max_iter=iters, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                loss = -offset_score(f(d[None])[0], mode)
                loss.backward()
                return loss

            opt.step(closure)
        with torch.no_grad():
            r = lv[-1](d[None].detach())[0]
        c = dict(delta=d.detach().cpu().numpy(), c2=float(r[0]), c3=float(r[1]), score=float(offset_score(r, mode)),
                 start=d0.cpu().numpy(), coarse=float("nan") if local else float(S[(D - d0).norm(dim=1).argmin()]))
        if all(np.linalg.norm(c["delta"] - o["delta"]) > 1.0 for o in out):
            out.append(c)
    with torch.no_grad():
        r0 = lv[-1](torch.zeros(1, 3, dtype=torch.float64, device=dev))[0]
    return sorted(out, key=lambda c: -c["score"]), (float(r0[0]), float(r0[1]))


def box_offset(map_path, system, atoms):
    """Box centre of a deposited map relative to x*'s centre of mass (A, x*'s axes): the particle centre of
    origin-centred data (RELION centres particles on the refinement box). x* (pdb_clean) is the deposited model
    translated, so the deposited targets/<ID>/<ID>.cif gives the translation (median over matched atoms)."""
    import biotite.structure.io as bio
    import mrcfile

    with mrcfile.open(map_path, permissive=True, header_only=True) as m:
        h = m.header
        p = np.array([m.voxel_size.x, m.voxel_size.y, m.voxel_size.z], float)
        if (int(h.mapc), int(h.mapr), int(h.maps)) != (1, 2, 3):
            print(f"   WARNING: map axis order {(int(h.mapc), int(h.mapr), int(h.maps))} != (1, 2, 3); box centre may be off")
        N = np.array([h.nx, h.ny, h.nz], float)
        o = np.array([h.origin.x, h.origin.y, h.origin.z], float)
        o = o if o.any() else np.array([h.nxstart, h.nystart, h.nzstart], float) * p
    dep = bio.load_structure(f"targets/{system}/{system}.cif")
    dep = dep[0] if hasattr(dep, "stack_depth") else dep
    lut = {(c, int(r), n): x for c, r, n, x in zip(dep.chain_id, dep.res_id, dep.atom_name, dep.coord)}
    t = np.array([x - lut[k] for k, x in zip(zip(atoms.chain_id, atoms.res_id.astype(int), atoms.atom_name), atoms.coord)
                  if k in lut])
    if len(t) < 0.5 * len(atoms):
        raise SystemExit(f"only {len(t)} of {len(atoms)} x* atoms found in targets/{system}/{system}.cif")
    shift = np.median(t, 0)
    return o + (N // 2) * p - (atoms.coord.mean(0) - shift), float(np.abs(t - shift).max())


def offset_scan(a, G, models, data, halves, dev, rel2, rel3):
    import json

    keep3 = biasfree_masks(G, a.dmin)[1][:, :, 0, 0, 0]
    print(f"\n   fitted particle centre: delta from each structure's centre of mass (grid {a.offset_step:g} A over "
          f"|delta| <= {a.offset_radius:g} A on shells 1-5, {a.offset_top} optima refined; score {a.offset_score}). "
          f"(--center-offset = -delta)")
    print(f"   {'structure':<32} {'delta (A)':>24}  |delta|   c2 / c3 at delta   (at the centre of mass)   runner-up")
    res, tab = {}, (json.load(open(a.offset_init)) if a.offset_init else None)
    for name, at in models:
        if isinstance(at, str) or (tab is not None and name == "x*"):
            continue
        t0, starts = time.time(), None
        if tab is not None:          # local: delta of the seed's reference structure, carried by a CA Kabsch rotation
            import re
            import biotite.structure.io as bio
            ref = a.offset_ref.format(seed=re.search(r"_s(\d+)\.cif$", name).group(1))
            rs = bio.load_structure(ref)
            rs = rs[0] if hasattr(rs, "stack_depth") else rs
            ca = lambda z: z.coord[(z.atom_name == "CA") & (z.element == "C")].astype(float)
            P, Q = ca(at), ca(rs)
            P, Q = P - P.mean(0), Q - Q.mean(0)
            U, _, Vt = np.linalg.svd(P.T @ Q)
            R = (U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt).T      # P R^T ~ Q
            starts = [R.T @ np.asarray(tab[os.path.basename(ref)], float)]
            if a.offset_pool:        # also every other reference's delta, carried the same way (consensus starts)
                for k, v in tab.items():
                    m = re.search(r"_s(\d+)\.cif$", k)
                    if not m or k == os.path.basename(ref):
                        continue
                    r2 = bio.load_structure(a.offset_ref.format(seed=m.group(1)))
                    r2 = r2[0] if hasattr(r2, "stack_depth") else r2
                    Q2 = ca(r2); Q2 = Q2 - Q2.mean(0)
                    U, _, Vt = np.linalg.svd(P.T @ Q2)
                    R2 = (U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt).T
                    starts.append(R2.T @ np.asarray(v, float))
        cand, (r20, r30) = fit_offset(G, at, data, rel2, rel3, keep3, dev, a.offset_radius, a.offset_step,
                                      top=a.offset_top, mode=a.offset_score, starts=starts)
        b = cand[0]
        ru = (f"{np.linalg.norm(cand[1]['delta']):.1f} A: {cand[1]['c2']:+.3f} / {cand[1]['c3']:+.3f}"
              if len(cand) > 1 else "-")
        print(f"   {name[:32]:<32} {np.array2string(np.round(b['delta'], 1)):>24}  {np.linalg.norm(b['delta']):5.1f}   "
              f"{b['c2']:+.3f} / {b['c3']:+.3f}   ({r20:+.3f} / {r30:+.3f})   {ru}   {time.time() - t0:.0f} s", flush=True)
        if name == "x*":
            for c in cand:
                print(f"      optimum {np.array2string(np.round(c['delta'], 1)):>22}: c2 {c['c2']:+.3f} c3 {c['c3']:+.3f} "
                      f"(from grid point {np.round(c['start'], 1)}, coarse score {c['coarse']:+.3f})")
        res[name] = [float(v) for v in b["delta"]]
    if a.offset_map:
        d, err = box_offset(a.offset_map, a.system, models[0][1])
        f = ShiftedMoments(G, models[0][1], data, rel2, rel3, keep3, len(G.kappa), dev)
        with torch.no_grad():
            r = f(torch.as_tensor(d[None], device=dev))[0]
        print(f"   box centre of {os.path.basename(a.offset_map)} rel. to x*'s centre of mass (true centre for origin-centred "
              f"data): {np.round(d, 1)} |{np.linalg.norm(d):.1f}| A, c2 / c3 there {float(r[0]):+.3f} / {float(r[1]):+.3f}; "
              f"|fit - box| = {np.linalg.norm(np.asarray(res.get('x*', d)) - d):.1f} A (x* vs deposited: max dev {err:.1e} A)")
    if a.offset_json:
        json.dump(res, open(a.offset_json, "w"), indent=1)
        print(f"   deltas -> {a.offset_json}")


def compare_biasfree(name, data, halves, m, G, dmin, rows):
    M2, M3 = biasfree_masks(G, dmin)
    sign = np.sign((data["a"][0] / m["a"][0]).real) or 1.0
    e = offdiag_envelope(data["c2"], m["c2"], M2, sign)
    dn = normalize(data, 0, 0, G.kappa, G.shells3, e)
    hn = [normalize(h, 0, 0, G.kappa, G.shells3, e) for h in halves]
    L2, L3 = mrel(dn["c2"], m["c2"], M2) ** 2, mrel(dn["c3"], m["c3"], M3) ** 2
    F2 = mrel(m["c2"] + hn[0]["c2"] - hn[1]["c2"], m["c2"], M2) ** 2 / 4
    F3 = mrel(m["c3"] + hn[0]["c3"] - hn[1]["c3"], m["c3"], M3) ** 2 / 4
    rows.append((name, L2, F2, L3, F3))
    print(f"\n== {name} (bias-free entries: c2 |k1-k2| >= {dmin}, c3 blocks q1,q2,q3 != 0)")
    print("   envelope e(k)/e(k1): " + " ".join(f"{v:.2f}" for v in np.abs(e / e[0])))
    K = G.kappa
    Bk = -2 * np.log(np.abs(e[1:] / e[0])) / (K[1:] ** 2 - K[0] ** 2)
    print("   implied B (A^2):     " + " ".join(f"{v:.0f}" for v in Bk))
    print("   shell  1/kappa(A)  c2 row rel err (half-split)   c3 diag-block rel err (half-split)")
    for i in range(len(K)):
        Mi = np.zeros_like(M2); Mi[:, i, :] = M2[:, i, :]
        e2 = mrel(dn["c2"], m["c2"], Mi)
        n2 = mrel(m["c2"] + hn[0]["c2"] - hn[1]["c2"], m["c2"], Mi) / 2
        line = f"   {i + 1:>5}  {1 / K[i]:>10.1f}  {e2:>10.3f} ({n2:.3f})"
        if i in G.shells3:
            j = int(np.flatnonzero(G.shells3 == i)[0])
            Mj = np.zeros_like(M3); Mj[..., j, j, j] = M3[..., j, j, j]
            e3 = mrel(dn["c3"], m["c3"], Mj)
            n3 = mrel(m["c3"] + hn[0]["c3"] - hn[1]["c3"], m["c3"], Mj) / 2
            line += f"          {e3:>10.3f} ({n3:.3f})"
        print(line)
    return dn, e


def losses(ref, test, dev):
    """Default image-space losses of the reward (m12 plain, m3 block) of `test` against `ref` (here the model, whose
    norms and nonzero c3 blocks define the normalization; noisy data would also keep its noise-only blocks)."""
    T = lambda d: {k: torch.as_tensor(np.asarray(d[k]), dtype=torch.complex128, device=dev) for k in ("a", "c2", "c3")}
    lo, t = ImageLoss(T(ref)), T(test)
    return dict(m12=float(lo.m12(t, "plain")), m3=float(lo.m3(t, "block")))


def is_map(path):
    return str(path).lower().endswith((".map", ".mrc", ".map.gz", ".mrc.gz"))


def map_moments(G, path, dev, mask_r=None, soft=10.0, center="com"):
    """Model moments of a 3D map instead of atoms: F(kappa omega) at the S^2 nodes of each shell by a type-2 NUFFT
    of the map (re-centred on its centre of mass, inside a soft spherical mask), then the same SH projection as
    image_checks.coefficients64. A per-shell scale (sharpening, B-factor) does not matter for the correlations."""
    import finufft, mrcfile
    from moments import image_checks as ic
    from moments.image_moments import ImageMoments

    m = mrcfile.open(path, permissive=True)                                      # reads .gz transparently
    p = float(m.voxel_size.x)
    V = np.asarray(m.data, np.float64).transpose(2, 1, 0).copy()                 # [z,y,x] -> [x,y,z]
    N = np.array(V.shape)
    grids = [np.arange(n) - n // 2 for n in N]
    X = np.stack(np.meshgrid(*grids, indexing="ij"), -1) * p                       # voxel coordinates (A)
    pos = np.clip(V, 0, None)
    thr = np.percentile(V[V > 0], 90) if (V > 0).any() else 0
    wcom = np.where(V > thr, V, 0)
    com = (X * wcom[..., None]).sum((0, 1, 2)) / wcom.sum()
    off = com.copy()                                   # centre of mass relative to the box centre (A)
    if center == "box":                                # as the particles are centred by the refined origins
        com = np.zeros(3)
    r = np.linalg.norm(X - com, axis=-1)
    R = mask_r or 1.1 * G.r_max / 1.2 + 10
    w = np.where(r < R, 1.0, np.where(r < R + soft, 0.5 * (1 + np.cos(np.pi * (r - R) / soft)), 0.0))
    Vm = (V * w).astype(np.complex128)
    omega, WYc = ic.s2_quadrature64(G.L)
    F = []
    for k in G.kappa:
        xi = k * omega                                                             # (nodes, 3), 1/A
        pts = [2 * np.pi * xi[:, i] * p for i in range(3)]                         # radians per voxel
        Fk = finufft.nufft3d2(*pts, Vm, isign=-1, modeord=0)                       # sum_n V_n e^{-i pts.n}, n centred
        F.append(Fk * np.exp(2j * np.pi * xi @ com))                               # re-centre on the centre of mass
    A = np.stack(F) @ WYc
    im = ImageMoments(G.kappa, G.r_max, L=G.L, nb3=G.nb3, Q3=G.Q3, dev=dev, dtype=torch.float64)
    mm = im.moments(torch.as_tensor(A, dtype=torch.complex128, device=dev))
    print(f"   map {os.path.basename(path)}: {tuple(N)} x {p:.3f} A, centre of mass offset from the box centre "
          f"{np.round(off, 1).tolist()} A ({np.linalg.norm(off):.1f} A), moments about the {center}, "
          f"mask radius {R:.0f} A (+{soft:.0f} soft)")
    return {k: v.detach().cpu().numpy() for k, v in mm.items() if k in ("a", "c2", "c3")}, im, A


def structure_atoms(path):
    import biotite.structure.io as bio

    st = bio.load_structure(path)
    st = st[0] if hasattr(st, "stack_depth") else st
    return st[st.element != "H"]


def cmd_compare(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    D = dict(np.load(a.data))
    atoms = load_xstar(a.system)
    G = PolarGrid(atoms, int(D["L_img"]), float(D["pixel"]), nb3=int(D["nb3"]), Q3=int(D["Q3"]))
    if G.L != int(D["L"]) or not np.allclose(G.kappa, D["kappa"]) or not np.array_equal(G.shells3, D["shells3"]):
        raise SystemExit("data grid differs from the grid of this system")
    sh3, K = G.shells3, G.kappa
    sl = slice(a.fit_from, None)
    data = {k: D[k] for k in ("a", "c2", "c3")}
    halves = [{k: D[f"h{i}_{k}"] for k in ("a", "c2", "c3")} for i in (0, 1)]
    if "sum_s2" in D and not a.no_calib:
        af = alpha_of(a.alpha_from, G, atoms, dev, a.rp_margin) if a.alpha_from else None
        data, halves = recalibrate(D, G, atoms, dev, a.rp_margin, af, a.emp_noise)
    if a.eval_half is not None:
        data = halves[a.eval_half]
        print(f"   evaluating against half {a.eval_half} only ({int(D['n_images']) // 2} particles)")
    models = [("x*", atoms)] + [(os.path.basename(p), p if is_map(p) else structure_atoms(p)) for p in a.model]
    if "Sig" in D:
        Sg = np.abs(D["Sig"]).max(0)
        cor = Sg / np.sqrt(np.outer(np.diag(Sg), np.diag(Sg)))
        print("   max |noise correlation| between shells at separation d = 1, 2, 3: "
              + ", ".join(f"{max(cor[i, i + d] for i in range(len(cor) - d)):.1e}" for d in (1, 2, 3)))
    if a.biasfree:
        rows, cors, pose_rows = [], [], []
        for name, at in models:
            if isinstance(at, str):
                m, im, A_ = map_moments(G, at, dev, center=a.map_center)
            elif a.center_offset is not None:              # x* and structures in its frame: about COM - offset
                m, im, A_ = model_moments_B(G, at, np.full(len(at), 50.0), dev, offset=a.center_offset)
            else:
                m, im, A_ = model_moments(G, at, dev)
            m = {k: (v.detach().cpu().numpy() if torch.is_tensor(v) else v) for k, v in m.items() if k in ("a", "c2", "c3")}
            if name == "x*":
                dn, e = compare_biasfree(name, data, halves, m, G, a.dmin, rows)
                out = a.data.replace(".npz", f"_norm_{a.system}_biasfree.npz")
                np.savez(out, **{**D, **dn}, fit_e=e, dmin=a.dmin)
                print(f"   normalized data (envelope from x*) -> {out}")
            cors.append((name,) + correlations(data, halves, m, G, a.dmin))
            if a.pose_fit:
                _, _, h2_, pairs_, _, h3_ = cors[0]
                rel2_, rel3_ = pairs_ & (h2_ > a.min_repro), h3_ > a.min_repro
                keep3_ = biasfree_masks(G, a.dmin)[1][:, :, 0, 0, 0]
                t0 = time.time()
                pf = fit_pose_corr(A_, im, G, data, rel2_, rel3_, keep3_, a.pose_fit, dev, odd=a.pose_odd)
                pose_rows.append((name, pf))
                print(f"   [{name}] fitted viewing density (P={a.pose_fit}): c2 {pf['c2']:+.3f}, c3 {pf['c3']:+.3f} "
                      f"(nu in [{pf['nu_min']:.2f}, {pf['nu_max']:.2f}]; {time.time() - t0:.0f} s; {pf['msg']})")
        # envelope-free comparison: correlation per bias-free entry, on entries the data reproduce
        _, _, h2, pairs, _, h3 = cors[0]
        rel2 = pairs & (h2 > a.min_repro)
        rel3 = h3 > a.min_repro
        NK = len(G.kappa)
        print(f"\n   envelope-free correlation with the data (c2 pairs |k1-k2| >= {a.dmin}, c3 triples, nonzero-q blocks)")
        print(f"   entries reproduced by the data (half-vs-half corr > {a.min_repro}): c2 {int(rel2.sum())} of "
              f"{int(pairs.sum())} pairs, c3 {int(rel3.sum())} of {rel3.size} triples; "
              f"median half-vs-half corr c2 {np.median(h2[pairs]):.3f}, c3 {np.median(h3):.3f}")
        ceil = lambda h: np.sqrt(np.clip(2 * h / (1 + h), 0, 1))          # Spearman-Brown: full-data reliability
        print(f"   noise ceiling of the correlation (mean sqrt(2h/(1+h)) over the reproduced entries): "
              f"c2 {ceil(h2[rel2]).mean():.3f}, c3 {ceil(h3[rel3]).mean():.3f}")
        print("   structure                        c2 mean corr (reproduced / all)   c3 mean corr (reproduced / all)")
        for name, r2, _, _, r3, _ in cors:
            print(f"   {name[:32]:<32} {r2[rel2].mean() if rel2.any() else np.nan:>+8.3f} / {r2[pairs].mean():+.3f}"
                  f"               {r3[rel3].mean() if rel3.any() else np.nan:>+8.3f} / {r3.mean():+.3f}")
        print("   per shell (c2 row mean corr over reproduced pairs): structure: " + " ".join(f"{i + 1:>5}" for i in range(NK)))
        for name, r2, _, _, _, _ in cors:
            row = [r2[i][rel2[i]].mean() if rel2[i].any() else np.nan for i in range(NK)]
            print(f"   {name[:24]:<24} " + " ".join(f"{v:+.2f}" for v in row))
        hrow = [h2[i][pairs[i]].mean() for i in range(NK)]
        print(f"   {'(half vs half)':<24} " + " ".join(f"{v:+.2f}" for v in hrow))
        if a.fit_offset:
            offset_scan(a, G, models, data, halves, dev, rel2, rel3)
        if a.mix_with:
            mixture_scan(a, G, atoms, data, halves, dev, rel2, rel3)
        if a.bfactor_cif:
            bfactor_scan(a, G, atoms, data, halves, dev, rel2, rel3)
        if a.pose_star:
            oracle_pose(a, G, models, data, halves, dev, rel2, rel3, pose_rows)
        if pose_rows:
            print(f"\n   with a fitted viewing density (P = {a.pose_fit}; reproduced entries): structure: c2 uniform -> fitted, "
                  f"c3 uniform -> fitted")
            for (name, pf), (_, r2, _, _, r3, _) in zip(pose_rows, cors):
                print(f"   {name[:32]:<32} {r2[rel2].mean():+.3f} -> {pf['c2']:+.3f}    {r3[rel3].mean():+.3f} -> {pf['c3']:+.3f}"
                      f"    nu in [{pf['nu_min']:.2f}, {pf['nu_max']:.2f}]")
        return
    print(f"{a.data}: {int(D['n_images'])} images, center={D['center']}; fit (s, dB) on shells {a.fit_from + 1}..{len(K)}")
    for name, at in models:
        m, im, _ = model_moments(G, at, dev)
        m = {k: v.detach().cpu().numpy() for k, v in m.items() if k in ("a", "c2", "c3")}  # x* or --model
        s, dB = fit_scale(data["a"], m["a"], K, sl)
        e = None
        if a.envelope == "shell":
            e = shell_envelope(data, m, np.sign((data["a"][0] / m["a"][0]).real) or 1.0)
            s = e[0]
            Bk = -2 * np.log(np.abs(e[1:] / e[0])) / (K[1:] ** 2 - K[0] ** 2)             # implied B per shell
            print(f"   per-shell envelope e(k) / e(k1): " + " ".join(f"{v:.2f}" for v in np.abs(e / e[0])))
            print(f"   implied B (A^2) from shell 1 to k: " + " ".join(f"{v:.0f}" for v in Bk))
        dn, hn = normalize(data, s, dB, K, sh3, e), [normalize(h, s, dB, K, sh3, e) for h in halves]
        L_dm = losses(m, dn, dev)
        L_hh = losses(m, {k: m[k] + hn[0][k] - hn[1][k] for k in m}, dev)      # |h0 - h1|^2 / |model|^2
        print(f"\n== {name}: " + (f"s = {s:+.4g}, dB = {dB:.0f} A^2" if e is None else "per-shell (Wilson) envelope"))
        print("   losses data vs model: " + "  ".join(f"{k} {v:.3e}" for k, v in L_dm.items()))
        print("   half vs half / 4 (sampling floor of the full data): "
              + "  ".join(f"{k} {v / 4:.3e}" for k, v in L_hh.items()))
        if name != "x*":
            continue
        print("   shell  1/kappa(A)  a_data/a_model   c2 diag: rel err (half-split)   c3 diag: rel err (half-split)")
        for i in range(len(K)):
            r_a = (dn["a"][i] / m["a"][i]).real
            e2, n2 = rel(dn["c2"][:, i, i], m["c2"][:, i, i]), rel(hn[0]["c2"][:, i, i], hn[1]["c2"][:, i, i]) / 2
            line = f"   {i + 1:>5}  {1 / K[i]:>10.1f}  {r_a:>14.3f}   {e2:>10.3f} ({n2:.3f})"
            if i in sh3:
                j = int(np.flatnonzero(sh3 == i)[0])
                e3 = rel(dn["c3"][..., j, j, j], m["c3"][..., j, j, j])
                n3 = rel(hn[0]["c3"][..., j, j, j], hn[1]["c3"][..., j, j, j]) / 2
                line += f"          {e3:>10.3f} ({n3:.3f})"
            print(line)
        out = a.data.replace(".npz", f"_norm_{a.system}_{a.envelope}.npz")
        np.savez(out, **{**D, **dn}, fit_s=s, fit_dB=dB, envelope=a.envelope, **({} if e is None else dict(fit_e=e)))
        print(f"   normalized data (with x*'s s, dB; usable as DATA=) -> {out}")


# ------------------------------------------------------------------------------------------------ export for the reward
def cmd_export(a):
    """Data file for MOMENT_M12=corr / MOMENT_M3=corr: noise-calibrated moments plus the masks of the entries used
    (c2 pairs |k1-k2| >= dmin and c3 triples, each reproduced by the two halves above min_repro) and sign3.
    Uses no structure except x*'s radius (grid, as the reward itself, and the calibration's bandlimit)."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    D = dict(np.load(a.data))
    atoms = load_xstar(a.system)
    G = PolarGrid(atoms, int(D["L_img"]), float(D["pixel"]), nb3=int(D["nb3"]), Q3=int(D["Q3"]))
    af = alpha_of(a.alpha_from, G, atoms, dev, a.rp_margin) if a.alpha_from else None
    data, halves = recalibrate(D, G, atoms, dev, a.rp_margin, af, a.emp_noise)
    if a.use_half is not None:
        data = halves[a.use_half]
    M2b, _ = biasfree_masks(G, a.dmin)
    keep3 = biasfree_masks(G, a.dmin)[1][:, :, 0, 0, 0]
    h2 = pair_corr(halves[0]["c2"], halves[1]["c2"], 0)
    h3 = pair_corr(halves[0]["c3"][keep3], halves[1]["c3"][keep3], 0)
    M2, M3t = M2b[0] & (h2 > a.min_repro), h3 > a.min_repro
    out = a.out or a.data.replace(".npz", "_corr.npz" if a.use_half is None else f"_corr_h{a.use_half}.npz")
    np.savez(out, **data, kappa=D["kappa"], nb3=D["nb3"], Q3=D["Q3"], L=D["L"], shells3=D["shells3"],
             M2=M2, M3t=M3t, sign3=float(a.sign3), dmin=a.dmin, min_repro=a.min_repro, n_images=D["n_images"],
             source=a.data)
    print(f"wrote {out}: {int(M2.sum())} c2 pairs, {int(M3t.sum())} of {M3t.size} c3 triples, sign3 {a.sign3:+.0f}"
          + ("" if a.use_half is None else f", half {a.use_half} only"))


# ------------------------------------------------------------------------------------------------ self-test
def cmd_selftest(a):
    """1. Per-particle estimator == defocus-group estimator (moments.image_data.Accumulator) for discrete defoci, on
    the same images (random; an algebraic identity, so ~1e-12). 2. Pure white noise: the bias-corrected moments
    are ~0 (sampling level), the uncorrected ones are not."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)
    G = PolarGrid(load_xstar(a.system), a.box, a.pixel, nb3=8, Q3=16)
    n, dfs = a.n, np.array([8000.0, 12000.0, 16000.0, 20000.0])
    g = rng.integers(0, len(dfs), n)
    one = np.ones(n)
    meta = dict(dfU=dfs[g], dfV=dfs[g], kv=300 * one, cs=2.7 * one, Q=0.1 * one, phase=0 * one, bfac=0 * one, scale=one)
    imgs = rng.standard_normal((n, a.box, a.box))
    S = np.full((a.box, a.box), 1.0)                                         # white, unit variance
    SigF, P = noise_cov_psd(G, S, G.L, G.Q3, dev)
    Sig = SigF[G.L:]
    acc, ex, accg = Accumulator(G, 2, dev), Extra(G, dev), Accumulator(G, len(dfs), dev)
    for i in range(0, n, 256):
        r = np.arange(i, min(i + 256, n))
        H = ctf_of(meta, r, G.kappa)
        I = G.coeffs(imgs[r])
        X = I * H[:, :, None]
        acc.add(X, r % 2); ex.add(H, X[:, :, 0], r % 2); accg.add(I, g[r])
    mine = estimate(acc, ex, G, Sig, P)
    Hg = ctf_of(dict(dfU=dfs, dfV=dfs, kv=300 * np.ones(4), cs=2.7 * np.ones(4), Q=0.1 * np.ones(4), phase=np.zeros(4),
                     bfac=np.zeros(4), scale=np.ones(4)), np.arange(4), G.kappa)
    ref = accg.estimate(Hg, 1.0, Sig, P)
    print("1. per-particle vs group estimator, rel diff: "
          + "  ".join(f"{k} {rel(mine[k], ref[k]):.1e}" for k in ("a", "c2", "c3")), "(expect ~1e-12)")
    raw = estimate(acc, ex, G, 0 * Sig, 0 * P)
    print(f"2. pure noise, |corrected c2| / |uncorrected c2|: {np.linalg.norm(mine['c2']) / np.linalg.norm(raw['c2']):.2e}"
          f" (expect << 1, ~ n^-1/2 = {n ** -0.5:.1e})")

    # 3. c3 noise bias needs a signal (bias = signal x noise x noise): fixed centred blob + noise; the same estimator
    #    on the noiseless images is the reference (the blob is not CTF-modulated, but that is common to both)
    x = (np.arange(a.box) - a.box / 2) * a.pixel
    blob = np.exp(-(x[:, None] ** 2 + x[None] ** 2) / (2 * 8.0**2))
    blob *= 3.0 / blob.std()
    out = {}
    for name, noisy in (("clean", False), ("noisy", True)):
        acc3, ex3 = Accumulator(G, 2, dev), Extra(G, dev)
        for i in range(0, n, 256):
            r = np.arange(i, min(i + 256, n))
            H = ctf_of(meta, r, G.kappa)
            I = G.coeffs(np.broadcast_to(blob, (len(r), a.box, a.box)) + (imgs[r] if noisy else 0))
            X = I * H[:, :, None]
            acc3.add(X, r % 2); ex3.add(H, X[:, :, 0], r % 2)
        out[name] = (estimate(acc3, ex3, G, Sig, P), estimate(acc3, ex3, G, 0 * Sig, 0 * P))
    truth = out["clean"][1]
    cor, unc = out["noisy"]
    print("3. blob + noise, rel err vs noiseless (corrected / uncorrected): "
          + "  ".join(f"{k} {rel(cor[k], truth[k]):.2e} / {rel(unc[k], truth[k]):.2e}" for k in ("a", "c2", "c3")),
          "(expect corrected << uncorrected for c2, c3; a has no bias)")

    # 4. masked noise covariance: identical to ctf2d.noise_cov_psd without a mask; with a mask, removes the bias of
    #    masked white noise
    S0, P0 = noise_cov_psd_masked(G, S, G.L, G.Q3, dev, None)
    print(f"4. noise_cov_psd_masked(mask=None) vs ctf2d.noise_cov_psd: rel diff Sigma {rel(S0, SigF):.1e}, P {rel(P0, P):.1e}"
          " (expect ~1e-15)")
    w = soft_disk(a.box, a.pixel, 0.35 * a.box * a.pixel, 0.48 * a.box * a.pixel)
    SwF, Pw = noise_cov_psd_masked(G, S, G.L, G.Q3, dev, w)
    accm, exm = Accumulator(G, 2, dev), Extra(G, dev)
    for i in range(0, n, 256):
        r = np.arange(i, min(i + 256, n))
        H = ctf_of(meta, r, G.kappa)
        X = G.coeffs(imgs[r] * w) * H[:, :, None]
        accm.add(X, r % 2); exm.add(H, X[:, :, 0], r % 2)
    corm, uncm = estimate(accm, exm, G, SwF[G.L:], Pw), estimate(accm, exm, G, 0 * SwF[G.L:], 0 * Pw)
    wrong = estimate(accm, exm, G, Sig, P)
    print(f"5. masked white noise, |c2|: masked covariance / none / unmasked covariance = "
          f"{np.linalg.norm(corm['c2']) / np.linalg.norm(uncm['c2']):.2e} / 1 / "
          f"{np.linalg.norm(wrong['c2']) / np.linalg.norm(uncm['c2']):.2e} (expect ~n^-1/2 / 1 / much larger)")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("stack")
    s.add_argument("--star", required=True); s.add_argument("--root", required=True); s.add_argument("--system", required=True)
    s.add_argument("--center", choices=("none", "origins"), default="none")
    s.add_argument("--ctf", choices=("avg", "mean"), default="avg", help="radial CTF: in-plane average (default) or mean defocus")
    s.add_argument("--no-detrend", dest="detrend", action="store_false", help="keep the per-image background plane")
    s.add_argument("--screen", type=float, default=10.0, help="reject images whose corner or full std is off by this factor")
    s.add_argument("--max-sigma", type=float, default=30.0, help="reject images with a pixel beyond this many reference stds")
    s.add_argument("--mask", type=float, nargs=2, default=None, metavar=("R0", "R1"),
                   help="soft circular mask (A): 1 inside R0, raised cosine to 0 at R1")
    s.add_argument("--n", type=int, default=0, help="random subset of particles (0 = all)")
    s.add_argument("--seed", type=int, default=0); s.add_argument("--batch", type=int, default=512)
    s.add_argument("--nb3", type=int, default=8); s.add_argument("--q3", type=int, default=16)
    s.add_argument("--s3stride", type=int, default=0); s.add_argument("--log-every", type=int, default=10000)
    s.add_argument("--out", default=None)
    c = sp.add_parser("compare")
    c.add_argument("--data", required=True); c.add_argument("--system", required=True)
    c.add_argument("--model", nargs="*", default=[]); c.add_argument("--fit-from", type=int, default=0,
                                                                     help="first shell index used in the (s, dB) fit")
    c.add_argument("--no-calib", action="store_true", help="use the corner noise estimate as is")
    c.add_argument("--emp-noise", action="store_true",
                   help="correct the whole c2 noise term (all shell pairs) from the signal-free orders (unmasked data)")
    c.add_argument("--diag", dest="biasfree", action="store_false", help="old comparison incl. noise-biased entries")
    c.add_argument("--dmin", type=int, default=2, help="minimum shell separation of the c2 entries used")
    c.add_argument("--min-repro", type=float, default=0.5, help="half-vs-half correlation for an entry to count as reproduced")
    c.add_argument("--pose-fit", type=int, default=0, help="also fit a viewing density (even SH degree P, e.g. 4) per structure")
    c.add_argument("--pose-odd", action="store_true", help="viewing density with odd degrees too (nu(n) != nu(-n))")
    c.add_argument("--pose-star", default=None, help="diagnostic: the depositors' viewing density from this STAR file")
    c.add_argument("--pose-kappa", type=float, default=50.0, help="vMF smoothing concentration (50 ~ 8 deg)")
    c.add_argument("--pose-sub", type=int, default=20000, help="directions subsampled for the density")
    c.add_argument("--pose-P", type=int, default=16, help="alpha-Fourier band of nu for c2 (c3 uses nu at its nodes)")
    c.add_argument("--alpha-from", default=None, help="unmasked .npz of the same particles (needed for masked data)")
    c.add_argument("--eval-half", type=int, choices=(0, 1), default=None, help="score against one half only")
    c.add_argument("--mix-with", default=None, help="structure mixed with x* (e.g. the monomer decoy)")
    c.add_argument("--center-offset", type=float, nargs=3, default=None, metavar=("DX", "DY", "DZ"),
                   help="moments of x* and --model structures about (centre of mass - offset) [A], offset = the map's "
                        "centre of mass minus its box centre (printed by --map-center); structures must be in x*'s frame")
    c.add_argument("--fit-offset", action="store_true",
                   help="fit each structure's particle centre (3D offset from its centre of mass) to the data")
    c.add_argument("--offset-radius", type=float, default=30.0, help="centre fit: search ball radius (A)")
    c.add_argument("--offset-step", type=float, default=2.5, help="centre fit: coarse grid spacing (A)")
    c.add_argument("--offset-top", type=int, default=6, help="centre fit: grid optima refined")
    c.add_argument("--offset-score", choices=("sum", "c3"), default="sum", help="centre fit objective: c2 + c3 or c3")
    c.add_argument("--offset-json", default=None, help="write the fitted deltas {structure file name: delta}")
    c.add_argument("--offset-init", default=None, help="local centre fit: json of reference deltas (--offset-json); "
                   "each model <..>_s<seed>.cif starts from its reference's delta (no grid search, x* skipped)")
    c.add_argument("--offset-pool", action="store_true", help="--offset-init: start from every reference's delta (consensus)")
    c.add_argument("--offset-ref", default=None, help="reference structure template for --offset-init, e.g. out/sel/13FO_s{seed}.cif")
    c.add_argument("--offset-map", default=None, help="deposited map: compare x*'s fitted centre with the box centre")
    c.add_argument("--map-center", choices=("com", "box"), default="com",
                   help="moments of a --model map about its centre of mass or its box centre")
    c.add_argument("--mix-w", type=float, nargs="+", default=[0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0])
    c.add_argument("--bfactor-cif", default=None, help="deposited mmCIF of x*: scan per-atom B-factors")
    c.add_argument("--bgamma", type=float, nargs="+", default=[0, 0.5, 1, 1.5, 2, 3])
    c.add_argument("--rp-margin", type=int, default=6, help="orders beyond 2 pi k r_p treated as signal")
    c.add_argument("--envelope", choices=("gauss", "shell"), default="shell",
                   help="shell: free per-shell envelope from the c2 power (default); gauss: s exp(-dB k^2/4) fitted to a")
    x = sp.add_parser("export")
    x.add_argument("--data", required=True); x.add_argument("--system", required=True)
    x.add_argument("--dmin", type=int, default=2); x.add_argument("--min-repro", type=float, default=0.5)
    x.add_argument("--rp-margin", type=int, default=6); x.add_argument("--sign3", type=float, default=1.0)
    x.add_argument("--emp-noise", action="store_true", help="empirical c2 noise correction (unmasked data)")
    x.add_argument("--out", default=None)
    x.add_argument("--alpha-from", default=None, help="unmasked .npz of the same particles (needed for masked data)")
    x.add_argument("--use-half", type=int, choices=(0, 1), default=None, help="moments of one half only (cross-validation)")
    t = sp.add_parser("selftest")
    t.add_argument("--system", default="7N6N"); t.add_argument("--n", type=int, default=4000)
    t.add_argument("--box", type=int, default=128); t.add_argument("--pixel", type=float, default=1.2)
    a = ap.parse_args()
    if a.cmd == "selftest":
        cmd_selftest(a)
    elif a.cmd == "stack":
        mtag = f"_mask{a.mask[0]:g}-{a.mask[1]:g}" if a.mask else ""
        a.out = a.out or f"out/real/{os.path.basename(a.star).split('.')[0]}_{a.center}{mtag}{'_n%d' % a.n if a.n else ''}.npz"
        cmd_stack(a)
    elif a.cmd == "export":
        cmd_export(a)
    elif a.cmd == "compare":
        cmd_compare(a)


if __name__ == "__main__":
    main()
