"""Rotation-invariant moment features of an atomic structure, computed in Fourier space.

For a structure x with atoms q_n, Vhat[x](eta) = sum_n rho_n(|eta|) exp(-2 pi i eta . q_n). On each radial shell
|eta| = kappa, expand Vhat in spherical harmonics: Vhat(kappa w) = sum_lm A_lm(kappa) Y_l^m(w).

  Second order (power spectrum):  a0 = A_00(kappa),  C_l(k1,k2) = sum_m A_lm(k1) conj(A_lm(k2)).
      Under uniform pose density these carry exactly the information of the first two image moments.
  Third order (bispectrum):  G_{l1 l2 l3}(ka,kb,kc) = int_{S^2} f_l1(ka,w) f_l2(kb,w) f_l3(kc,w) dw,
      f_l(kappa,w) = sum_m A_lm(kappa) Y_l^m(w) (degree-l band of the shell). By the Gaunt formula this is the
      3j-contracted bispectrum up to a nonzero constant for even l1+l2+l3 (odd sums vanish, consistent with the
      handedness ambiguity of projections). It couples different degrees, so it is NOT invariant under independent
      per-degree rotations (Kam's ambiguity), unlike C_l.

Both are exactly invariant to rotations and reflections of x. Quadratures on S^2 are product Gauss-Legendre x
trapezoid rules, exact for degree <= 2L+1.
"""

import contextlib
import functools

import biotite.structure as bs
import gemmi
import numpy as np
import torch
from numpy.polynomial.legendre import leggauss
from torch.utils.checkpoint import checkpoint


def sph_harm(l, m, theta, phi):  # theta polar, phi azimuth; handles old/new scipy APIs
    import scipy.special as sp

    return sp.sph_harm_y(l, m, theta, phi) if hasattr(sp, "sph_harm_y") else sp.sph_harm(m, l, phi, theta)


@contextlib.contextmanager
def full_precision():
    """Exact float32 matmuls: no TF32 (Protenix enables it globally) and no autocast. The bispectrum blocks are sums
    with heavy cancellation, and per-block normalization amplifies TF32's ~1e-3 relative error into O(1e-2) losses."""
    flags = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.autocast("cuda", enabled=False):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = flags


@functools.lru_cache(maxsize=4)
def s2_quadrature(L, dev):
    """Nodes omega (Nq, 3), weights w (Nq,), Y_lm at the nodes (Nq, (L+1)^2); exact for degree <= 2L+1."""
    ct, wt = leggauss(L + 1)
    ph = 2 * np.pi * np.arange(2 * L + 2) / (2 * L + 2)
    TH, PH = np.meshgrid(np.arccos(ct), ph, indexing="ij")
    TH, PH = TH.ravel(), PH.ravel()
    w = (wt[:, None] * np.full(len(ph), 2 * np.pi / len(ph))[None]).ravel()
    omega = np.stack([np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)], 1)
    ls = np.concatenate([np.full(2 * l + 1, l) for l in range(L + 1)])
    ms = np.concatenate([np.arange(-l, l + 1) for l in range(L + 1)])
    Y = sph_harm(ls[None], ms[None], TH[:, None], PH[:, None]).astype(np.complex64)
    return (torch.as_tensor(omega, dtype=torch.float32, device=dev), torch.as_tensor(w, dtype=torch.float32, device=dev),
            torch.as_tensor(Y, device=dev))


CODE = {**{n: c for n, c in zip("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split(),
                                "ARNDCQEGHILKMFPSTWYV")},
        **{n: n[-1] for n in ("DA", "DC", "DG", "DT", "DU")}, **{n: n for n in "ACGU"}}


def seq_align(s1, s2):
    """Indices (i in s1, j in s2) of the residues matched by a global alignment (identities only; match 1, gap -0.5)."""
    n, m = len(s1), len(s2)
    D = np.zeros((n + 1, m + 1)); B = np.zeros((n + 1, m + 1), np.int8)
    D[0, 1:] = -0.5 * np.arange(1, m + 1); D[1:, 0] = -0.5 * np.arange(1, n + 1); B[0, 1:], B[1:, 0] = 2, 1
    eq = np.array(list(s1))[:, None] == np.array(list(s2))[None, :] if n and m else np.zeros((n, m), bool)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            v = (D[i - 1, j - 1] + eq[i - 1, j - 1], D[i - 1, j] - 0.5, D[i, j - 1] - 0.5)
            B[i, j] = int(np.argmax(v)); D[i, j] = v[B[i, j]]
    out, i, j = [], n, m
    while i > 0 and j > 0:
        b = B[i, j]
        if b == 0:
            i, j = i - 1, j - 1
            if eq[i, j]:
                out.append((i, j))
        elif b == 1:
            i -= 1
        else:
            j -= 1
    return out[::-1]


def atom_keys(a, resmap=None):
    """Polymer atoms 'p<chain ordinal>:<res_id - first res_id>:<atom name>' (robust to unmodeled loops), ligand atoms
    'l<res name>#<instance>:<atom name>'. resmap {(chain ordinal, res_id): res_id in the other structure} renumbers the
    polymer residues, which is how match_atoms carries a per-chain sequence alignment into the keys."""
    poly = bs.filter_amino_acids(a) | bs.filter_nucleotides(a)
    keys = [None] * len(a)
    for ci, c in enumerate(dict.fromkeys(a.chain_id[poly])):
        m = np.flatnonzero(poly & (a.chain_id == c))
        r0 = a.res_id[m].min()
        for i in m:
            if resmap is None:
                keys[i] = f"p{ci}:{a.res_id[i] - r0}:{a.atom_name[i]}"
            elif (ci, int(a.res_id[i])) in resmap:
                keys[i] = f"p{ci}:{resmap[ci, int(a.res_id[i])]}:{a.atom_name[i]}"
    count, seen = {}, {}
    for i in np.flatnonzero(~poly):
        rk = (a.chain_id[i], a.res_id[i], a.res_name[i])
        if rk not in seen:
            count[a.res_name[i]] = count.get(a.res_name[i], -1) + 1
            seen[rk] = count[a.res_name[i]]
        keys[i] = f"l{a.res_name[i]}#{seen[rk]}:{a.atom_name[i]}"
    return keys


def _chain_residues(a):
    """[(chain ordinal, [res_id, ...], sequence)] over the polymer chains, in chain order, residues sorted by res_id."""
    poly = bs.filter_amino_acids(a) | bs.filter_nucleotides(a)
    out = []
    for ci, c in enumerate(dict.fromkeys(a.chain_id[poly])):
        m = np.flatnonzero(poly & (a.chain_id == c))
        r = sorted({int(x) for x in a.res_id[m]})
        name = {int(a.res_id[i]): a.res_name[i] for i in m}
        out.append((ci, r, "".join(CODE.get(name[x], "X") for x in r)))
    return out


def match_atoms(ref, pred, verbose=True):
    """Boolean mask over pred atoms kept, and the matching indices into ref (same order). Hydrogens dropped.

    Polymer residues are paired chain by chain (in chain order) by a sequence alignment, so a reference with
    unmodeled residues inside a chain still matches the right atoms. Numbering residues from each chain's first
    modeled one, as before, shifts every atom of a chain whose reference is missing its first residues: on 8A93,
    whose deposited RecR copies are modeled over 13 to 90 of 164 residues, that mismatched three chains entirely.
    For chains with identical sequences the two agree."""
    R, P = _chain_residues(ref), _chain_residues(pred)
    rmap, pmap, aligned = {}, {}, False
    for (ci, rr, rs), (_, pr, ps) in zip(R, P):
        if rs == ps:
            rmap.update({(ci, r): k for k, r in enumerate(rr)}); pmap.update({(ci, r): k for k, r in enumerate(pr)})
            continue
        aligned = True
        for i, j in seq_align(rs, ps):
            rmap[ci, rr[i]] = i; pmap[ci, pr[j]] = i
    ref_keys, keys = atom_keys(ref, rmap), atom_keys(pred, pmap)
    ref_idx = {k: i for i, k in enumerate(ref_keys) if k is not None and ref.element[i] != "H"}
    keep = np.array([k in ref_idx and e != "H" for k, e in zip(keys, pred.element)])
    if verbose:
        print(f"[match_atoms] {int(keep.sum())} of {len(pred)} predicted atoms matched to {len(ref_idx)} reference "
              f"atoms" + (" (per-chain sequence alignment)" if aligned else ""), flush=True)
    return keep, np.array([ref_idx[k] for k, m in zip(keys, keep) if m])


def form_factors(elements, kappa, B):
    """rho_n(kappa) = f_e(kappa) exp(-B kappa^2 / 4), f_e the 5-Gaussian electron factor (gemmi c4322, as SFC_Torch)."""
    k2 = kappa**2
    table = {e: np.array([gemmi.Element(e).c4322.calculate_sf(s / 4) for s in k2]) for e in set(elements)}
    return np.stack([table[e] for e in elements]) * np.exp(-B * k2 / 4)


class Invariants:
    """Power-spectrum and bispectrum invariants on N_kappa shells up to kappa_max = 1 / resolution.

    L      : SH bandlimit for A_lm, from the radius r_max of the reference structure (2 pi kappa_max r_max + pad)
    LB     : bandlimit of the bispectrum (degrees l <= LB enter G)
    shells : indices of the shells used in the bispectrum (subset of the N_kappa shells)
    """

    def __init__(self, r_max, resolution=5.0, n_kappa=16, l_pad=8, LB=24, bispec_shell_stride=2, dev="cpu"):
        self.dev = dev
        self.kappa = torch.arange(1, n_kappa + 1, dtype=torch.float32, device=dev) / (n_kappa * resolution)
        self.L = int(np.ceil(2 * np.pi * self.kappa[-1].item() * r_max)) + l_pad
        self.omega, w, Y = s2_quadrature(self.L, str(dev))
        self.WYc = w[:, None] * Y.conj()  # analysis: A_lm = sum_q w_q Vhat(kappa w_q) conj(Y_lm(w_q))
        self.LB = LB = min(LB, self.L)
        self.shells = torch.arange(bispec_shell_stride - 1, n_kappa, bispec_shell_stride, device=dev)
        # Synthesis grid for the bispectrum: integrand degree <= 3 LB  =>  L_q = ceil((3 LB - 1) / 2)
        self.omega2, self.w2, Y2 = s2_quadrature(int(np.ceil((3 * LB - 1) / 2)), str(dev))
        self.Y2 = Y2[:, : (LB + 1) ** 2]
        # (-i)^l makes f_l real for a real density (f_l(-w) = conj f_l(w) and f_l(-w) = (-1)^l f_l(w))
        self.phase = torch.as_tensor(np.concatenate([np.full(2 * l + 1, (-1j) ** l) for l in range(LB + 1)]),
                                     dtype=torch.complex64, device=dev)

    def coefficients(self, x, rho):
        """x: (N, 3) centered, rho: (N, N_kappa). Returns A: (N_kappa, (L+1)^2)."""
        with full_precision():
            return self._coefficients(x.float(), rho)

    def _coefficients(self, x, rho):
        return self._node_values(x, rho) @ self.WYc

    def node_values(self, x, rho):
        """Vhat(kappa omega) at the S^2 nodes of every shell: (N_kappa, Nq); coefficients = node_values @ WYc."""
        with full_precision():
            return self._node_values(x.float(), rho)

    def _node_values(self, x, rho):
        # One shell at a time, checkpointed: the (N, Nq) phase arrays are recomputed in the backward pass instead of
        # stored for all shells (memory ~ 1 shell instead of N_kappa shells, ~30% more time)
        return torch.stack([checkpoint(_shell, x, self.omega, rho[:, i], k, use_reentrant=False)
                            for i, k in enumerate(self.kappa)])

    def power(self, A):
        """a0 (N_kappa,), [C_l (N_kappa, N_kappa) for l = 0..L]."""
        with full_precision():
            return A[:, 0], [A[:, l * l:(l + 1) ** 2] @ A[:, l * l:(l + 1) ** 2].conj().T for l in range(self.L + 1)]

    def bispectrum(self, A, chunk=512):
        """G as a real tensor of shape (LB+1, LB+1, LB+1, S, S, S) over (l1, l2, l3, shell a, shell b, shell c)."""
        with full_precision():
            return self._bispectrum(A, chunk)

    def _bispectrum(self, A, chunk):
        LB, S = self.LB, len(self.shells)
        A = A[self.shells, : (LB + 1) ** 2] * self.phase  # (S, (LB+1)^2)
        F = torch.stack([(A[:, l * l:(l + 1) ** 2] @ self.Y2[:, l * l:(l + 1) ** 2].T).real for l in range(LB + 1)])
        F = F.reshape((LB + 1) * S, -1)  # (X, Nq2) with X = (l, shell)
        G = sum(checkpoint(_triple, F[:, i:i + chunk], self.w2[i:i + chunk], use_reentrant=False)
                for i in range(0, F.shape[1], chunk))
        return G.reshape(LB + 1, S, LB + 1, S, LB + 1, S).permute(0, 2, 4, 1, 3, 5)


def _shell(x, omega, r, k):
    """Vhat on the nodes of one shell: sum_n r_n exp(-2 pi i k omega . q_n), via real cos/sin (complex exp is
    JIT-compiled through NVRTC in torch)."""
    with full_precision():  # also applies when the checkpoint recomputes this in the backward pass
        phase = (2 * np.pi * k) * (x @ omega.T)
        return torch.complex(r @ torch.cos(phase), -(r @ torch.sin(phase)))


def _triple(F, w):
    with full_precision():
        return torch.einsum("xq,yq,zq->xyz", F * w, F, F)