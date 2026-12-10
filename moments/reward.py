"""Oracle moment reward for EmbedOpt (uniform pose density, exact invariants of the ground truth x*).

    order 2:  loss = m12 = |a0 - a0*|^2 / |a0*|^2 + sum_l |C_l - C_l*|_F^2 / sum_l |C_l*|_F^2   (first two moments)
    order 3:  loss = m12 * m3^LAMBDA3,  m3 = mean over degree triples of |G_b - G_b*|_F^2 / |G_b*|_F^2

Each bispectrum block b = (l1, l2, l3) is normalized separately, so all degrees count (an unnormalized norm is dominated
by l = 0 and barely sees Kam scrambling). Under EmbedOpt's RMS gradient normalization, loss = m12 * m3^lambda gives the
same updates as log m12 + lambda log m3, i.e. each term is weighted by its relative change. Reward = -loss.

Debye-Waller weighting (MOMENT_DW=1). The reward is evaluated on the posterior mean xhat0 = E[x0 | x_t]. Under the
Gaussian model behind AF3's EDM preconditioning, the posterior per-coordinate variance is
    s_t^2 = t^2 sigma_data^2 / (t^2 + sigma_data^2)        (t = current noise level, sigma_data = 16 A),
and isotropic positional uncertainty s_t damps the density by w_t(kappa) = exp(-2 pi^2 s_t^2 kappa^2) per shell. The
numerators of m12 and m3 are weighted by w_t on every shell index (w(k1) w(k2) on C_l, w(ka) w(kb) w(kc) on G), with
the denominators fixed at their unweighted values, so the reward's resolution follows the denoiser's own uncertainty:
low shells only at high noise, the unweighted reward as t -> 0. No tunable parameters. The noise level is read from a
hook on Protenix's DiffusionModule.forward (installed by the entry point below).

Image space (MOMENT_SPACE=image). The same structure is compared to data in image space instead of through the
invariants: a, c2_q (in-plane Fourier coefficients of the second moment) and c3_q1q2 on the lowest MOMENT_NB3 shells
(moments.image_moments); m12 and m3 are then the image-space losses, combined in the same way. MOMENT_DATA is "exact"
(moments of x* through the same maps; zero floor) or an .npz written by `make imagechecks` (N rendered images).
Debye-Waller weighting is not available in image space.

Configuration (environment variables, set by the Makefile): MOMENT_ORDER (2|3), MOMENT_DW (0|1), MOMENT_LB (bispectrum
bandlimit), MOMENT_LAMBDA3, MOMENT_M12_EPS, MOMENT_NKAPPA, MOMENT_SPACE (invariant|image), MOMENT_DATA (exact|<npz>), MOMENT_NB3,
MOMENT_Q3, MOMENT_S3STRIDE (0: lowest NB3 shells; k: every k-th shell), MOMENT_C3_CHUNK, MOMENT_M12 (plain|white),
MOMENT_M3 (block|perq|white|wblock), MOMENT_M12_DROP, MOMENT_M3_RCOND, MOMENT_M3B_RCOND (see moments.image_moments.ImageLoss). The resolution comes from the reward params of the JSON config.
Per-step traces (t, s_t, m12, m3 as optimized, CA RMSD, wall time per diffusion step, peak GPU memory) are written to <trajectory dir>/moment_trace.json.

Usage: python -m moments.reward <embedopt.inference CLI>, with a config whose reward is
{"type": "map", "params": {"ref_pdb_path": <x* pdb>, "resolution": 5.0}} (ref_map_path is ignored).
"""

import json
import os
import re
import time

import numpy as np
import torch
from biotite.structure.io.pdb import PDBFile
from protenix.utils.logger import get_logger
from scipy.spatial.transform import Rotation

from embedopt.reward.base import Reward
from moments.image_moments import ImageLoss, ImageMoments, load_data
from moments.invariants import Invariants, form_factors, full_precision, match_atoms

logger = get_logger(__name__)

NOISE = {"t": None, "sigma_data": None}  # set by the DiffusionModule hook at every denoiser call
CURRENT = {"seed": None}  # seed of the trajectory being sampled (parsed from the runner's output dir)
R_SAFETY = 1.2  # r_max = R_SAFETY * radius of x* (x0 may be less compact early on)
B_FACTOR = 50.0


def env(name, default, cast):
    return cast(os.environ.get(name, default))


def install_noise_hook():
    """Record the noise level of every denoiser call (the reward itself only receives xhat0)."""
    import protenix.model.modules.diffusion as diffusion

    forward = diffusion.DiffusionModule.forward

    def hooked(self, *args, **kwargs):
        t = kwargs.get("t_hat_noise_level", args[1] if len(args) > 1 else None)
        NOISE.update(t=None if t is None else float(t.reshape(-1)[0]), sigma_data=float(self.sigma_data))
        return forward(self, *args, **kwargs)

    diffusion.DiffusionModule.forward = hooked


def kabsch_rmsd(P, Q):  # min RMSD of Q onto P over O(3); returns (rmsd_proper, rmsd_mirror)
    P, Q = P - P.mean(0), Q - Q.mean(0)
    U, _, Vt = np.linalg.svd(Q.T @ P)
    d = np.sign(np.linalg.det(U @ Vt))
    return tuple(np.sqrt(np.mean(np.sum((Q @ U @ np.diag([1.0, 1.0, s]) @ Vt - P) ** 2, -1))) for s in (d, -d))


def kabsch_rotation(P, Q):
    """Proper rotation R (float64, no gradient) with (P - mean P) R^T ~ Q - mean Q; P, Q (N, 3) torch."""
    with torch.no_grad():
        P, Q = P.double() - P.double().mean(0), Q.double() - Q.double().mean(0)
        U, _, Vt = torch.linalg.svd(P.T @ Q)
        d = torch.sign(torch.linalg.det(U @ Vt))
        return (U @ torch.diag(torch.stack([torch.ones_like(d), torch.ones_like(d), d])) @ Vt).T


def _suffix(dt, mem):
    parts = ([] if dt is None else [f"step {dt:.2f}s"]) + ([] if mem is None else [f"peak {mem:.1f}GB"])
    return f" ({', '.join(parts)})" if parts else ""


class OracleMomentReward(Reward):
    def __init__(self, ref_pdb_path, pred_atom_array, resolution=5.0, agg="mean", device=None, order=None, dw=None,
                 output_dir=None, space=None, data=None, img_variants=False, **unused):
        super().__init__(name="OracleMoment", agg=agg)
        self.order = order or env("MOMENT_ORDER", 2, int)
        self.dw = bool(env("MOMENT_DW", 0, int)) if dw is None else dw
        self.space = space or env("MOMENT_SPACE", "invariant", str)
        if self.space not in ("invariant", "image"):
            raise ValueError(f"MOMENT_SPACE must be invariant or image, got {self.space}")
        if self.space == "image" and self.dw:
            raise ValueError("Debye-Waller weighting (MOMENT_DW=1) is not implemented in image space")
        # image-space scoring is set up when optimizing in image space, or when data are given explicitly (moments.check)
        data = data if data is not None else (env("MOMENT_DATA", "exact", str) if self.space == "image" else None)
        self.trace_path = os.path.join(output_dir, "moment_trace.json") if output_dir else None
        seed = re.search(r"seed_(\d+)", output_dir or "")
        CURRENT["seed"] = int(seed.group(1)) if seed else None
        self.trace = []
        self.lam3 = env("MOMENT_LAMBDA3", 1.0, float)
        # loss = (m12 + eps) * m3^lambda: eps > 0 caps the relative weight of m12 once it is small (MOMENT_M12_EPS)
        self.m12_eps = env("MOMENT_M12_EPS", 0.0, float)
        self.dev = dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ref = PDBFile.read(ref_pdb_path).get_structure(model=1)

        # Same atom set on both sides (else extra/missing atoms such as OXT bias the moments and R(x*) != 0)
        keep, order_idx = match_atoms(ref, pred_atom_array)
        self.keep = torch.as_tensor(keep, device=dev)
        x_ref = torch.as_tensor(ref.coord[order_idx], dtype=torch.float32, device=dev)
        x_ref = x_ref - x_ref.mean(0)
        self.ca_pred = pred_atom_array.atom_name[keep] == "CA"  # logging only
        self.ca_ref = ref.coord[order_idx][self.ca_pred]

        r_max = R_SAFETY * x_ref.norm(dim=1).max().item()
        self.inv = Invariants(r_max, resolution=resolution,
                              n_kappa=env("MOMENT_NKAPPA", 16, int), LB=env("MOMENT_LB", 24, int), dev=dev)
        self.rho = torch.as_tensor(form_factors(pred_atom_array.element[keep], self.inv.kappa.cpu().numpy(), B_FACTOR),
                                   dtype=torch.float32, device=dev)

        with torch.no_grad():
            A_ref = self.inv.coefficients(x_ref, self.rho)
            self.a0_ref, self.C_ref = self.inv.power(A_ref)
            G = self.inv.bispectrum(A_ref)
            n = G.pow(2).sum(dim=(3, 4, 5))
            self.blocks = n > 1e-12 * n.max()  # nonzero degree triples (triangle rule, even l1+l2+l3)
            self.G_ref, self.G_ref_norm = G, n
            # Checks: invariance to a rotation and to the reflection; Kam scramble (odd degrees from a rotated copy)
            # leaves m12 unchanged but should change m3
            Q = torch.as_tensor(Rotation.random(random_state=0).as_matrix(), dtype=torch.float32, device=dev)
            A_rot = self.inv.coefficients(x_ref @ Q.T, self.rho)
            A_scr = A_ref.clone()
            for l in range(1, self.inv.L + 1, 2):
                A_scr[:, l * l:(l + 1) ** 2] = A_rot[:, l * l:(l + 1) ** 2]
            chk = {"rotation": A_rot, "reflection": self.inv.coefficients(-x_ref, self.rho), "Kam scramble": A_scr}
            chk_img = chk
            chk = ", ".join(f"{k} m12={self.m12(A):.1e} m3={self.m3(A):.1e}" for k, A in chk.items())
            self.img = None
            if data is not None:
                n_kappa = len(self.inv.kappa)
                self.img = ImageMoments(np.arange(1, n_kappa + 1) / (n_kappa * resolution), r_max, L=self.inv.L,
                                        nb3=env("MOMENT_NB3", 8, int), Q3=env("MOMENT_Q3", 16, int),
                                        stride3=env("MOMENT_S3STRIDE", 0, int),
                                        chunk=env("MOMENT_C3_CHUNK", 256, int), dev=dev)
                self.img_data = data
                self.img_loss = ImageLoss(load_data(data, self.img, A_ref), self.img, m12=env("MOMENT_M12", "plain", str),
                                          m3=env("MOMENT_M3", "block", str), drop=env("MOMENT_M12_DROP", 2, int),
                                          rcond=env("MOMENT_M3_RCOND", 1e-6, float),
                                          rcond_b=env("MOMENT_M3B_RCOND", 1e-9, float), all_variants=img_variants)
                # Random in-plane shifts: exact Gaussian envelope on the model moments (moments.shift_env), with
                # sigma fixed (MOMENT_SHIFT_SIGMA=<A>) or fitted at every evaluation (MOMENT_SHIFT_SIGMA=fit)
                self.shift_env, self.shift_mode, self.shift_sigma = None, env("MOMENT_SHIFT_SIGMA", "", str), None
                if self.shift_mode:
                    from moments.shift_env import ShiftEnvelope

                    self.img_wide = ImageMoments(np.arange(1, n_kappa + 1) / (n_kappa * resolution), r_max,
                                                 L=self.inv.L, nb3=self.img.nb3, Q3=self.img.Q3 + 12,
                                                 stride3=self.img.stride3, chunk=self.img.chunk, dev=dev)
                    self.shift_env = ShiftEnvelope(self.img, self.img_wide)
                    logger.info(f"[OracleMoment] shift envelope on the model moments: sigma {self.shift_mode}")
                # Non-uniform viewing density (moments.pose_moments): MOMENT_POSE = uniform (default) | oracle (the
                # test density of moments.poses, MOMENT_POSE_P = 12) | fit (even real spherical harmonics up to
                # MOMENT_POSE_P = 4, theta set by the exact QP every MOMENT_POSE_EVERY reward calls, nu >= 0 enforced
                # at collocation points; the embedding gradient is taken at fixed theta)
                self.pose_mode, self.pose, self.pose_ref_ca = env("MOMENT_POSE", "uniform", str), None, None
                if self.pose_mode != "uniform":
                    from moments.image_moments import tables
                    from moments.pose_moments import PoseMoments, SHDensity, collocation
                    from moments.poses import VMFMixture

                    Pd = env("MOMENT_POSE_P", 12 if self.pose_mode == "oracle" else 4, int)
                    self.pose = PoseMoments(self.img.L, self.img.LB, self.img.nphi, n_kappa, self.img.shells3,
                                            self.img.Q3, P=Pd, dtype=np.complex64, backend="torch", device=dev)
                    beta, *_ = tables(self.img.L, self.img.LB, self.img.nphi, self.img.Q3)
                    self.pose_Binv = torch.as_tensor(np.linalg.inv(beta.T / (4 * np.pi)), dtype=torch.complex64,
                                                     device=dev)
                    # The density is expressed in a frame of the molecule: x0hat is rotated (no gradient through the
                    # rotation) into that frame before its coefficients are computed. oracle: x*'s frame; fixed: the
                    # frame of the structure theta was fitted from (MOMENT_POSE_REF); fit: the previous fit's frame.
                    self.ca_pred_t = torch.as_tensor(self.ca_pred, device=dev)
                    if self.pose_mode == "oracle":
                        self.pose_nu = self.pose.of_function(VMFMixture.default())
                        self.pose_ref_ca = torch.as_tensor(self.ca_ref, dtype=torch.float64, device=dev)
                    elif self.pose_mode == "fixed":  # theta from a json file (MOMENT_POSE_THETA), e.g. fitted in pass 1
                        import json as _json

                        self.pose_dens = SHDensity(Pd)
                        self.pose_theta = np.asarray(_json.load(open(env("MOMENT_POSE_THETA", "", str))), float)
                        self.pose_nu = self.pose.of_theta(self.pose_dens, self.pose_theta)
                        import biotite.structure.io as _bio

                        _st = _bio.load_structure(env("MOMENT_POSE_REF", "", str))
                        _ca = _st.coord[_st.atom_name == "CA"]
                        if len(_ca) != int(self.ca_pred.sum()):
                            raise ValueError(f"MOMENT_POSE_REF has {len(_ca)} CA atoms, the model {int(self.ca_pred.sum())}")
                        self.pose_ref_ca = torch.as_tensor(_ca, dtype=torch.float64, device=dev)
                    elif self.pose_mode == "fit":
                        self.pose_dens = SHDensity(Pd)
                        self.pose_theta = np.zeros(self.pose_dens.K)
                        self.pose_nu = self.pose.uniform()
                        self.pose_every = env("MOMENT_POSE_EVERY", 10, int)
                        self.pose_colloc = collocation(400)
                        self.pose_calls, self.pose_info = 0, {}
                    else:
                        raise ValueError(f"MOMENT_POSE must be uniform, oracle, fit or fixed, not {self.pose_mode}")
                    logger.info(f"[OracleMoment] viewing density: {self.pose_mode}, degree {Pd}"
                                + (f", {self.pose_dens.K} parameters, QP every {self.pose_every} calls"
                                   if self.pose_mode == "fit" else ""))
                self.delta = None
                if env("MOMENT_DELTA", "", str) or env("MOMENT_DELTA_FIT", 0, int):
                    self._init_delta(pred_atom_array)
                extra = ""
                if hasattr(self.img_loss, "Ct"):  # per-degree error of the data's C_l (from c2) vs x*'s
                    C0 = self.img.moments(A_ref, third=False)["C"][: self.img_loss.lw]
                    e = ((C0 - self.img_loss.Ct).abs().pow(2).sum(dim=(1, 2)) / C0.abs().pow(2).sum(dim=(1, 2))).sqrt()
                    extra = f"data C_l rel err: max {e.max():.1e} (l = {int(e.argmax())}), at l = {len(e) - 1}: {e[-1]:.1e}; "
                logger.info(f"[OracleMoment] image losses: m12 {self.img_loss.mode12}, m3 {self.img_loss.mode3}; "
                            f"{self.img_loss.info}{extra}")
                chk_img = {"x* vs data": A_ref, **chk_img}
                chk_img = ", ".join(f"{k} m12={a:.1e} m3={b:.1e}" for k, (a, b) in
                                    ((k, self.img_losses(A, True)) for k, A in chk_img.items()))
                logger.info(f"[OracleMoment] {self.img.describe()}; data {data}; image-space checks: {chk_img}")
        logger.info(f"[OracleMoment] order {self.order}, space {self.space}, DW weighting {self.dw}, {len(order_idx)} matched atoms (dropped {(~keep).sum()} model, "
                    f"{len(ref) - len(order_idx)} ref incl. H), L={self.inv.L}, {len(self.inv.omega)} S^2 nodes, "
                    f"{len(self.inv.kappa)} shells; bispectrum LB={self.inv.LB}, {len(self.inv.shells)} shells, "
                    f"{int(self.blocks.sum())} blocks, {len(self.inv.w2)} nodes; checks: {chk} "
                    f"(global TF32 matmul flag outside the reward: {torch.backends.cuda.matmul.allow_tf32})")

    def shell_weights(self, s):
        """Debye-Waller weights w(kappa) = exp(-2 pi^2 s^2 kappa^2) for positional uncertainty s (A); s = 0 -> ones."""
        return torch.exp(-2 * np.pi**2 * s**2 * self.inv.kappa**2)

    def posterior_std(self):
        t, sd = NOISE["t"], NOISE["sigma_data"]
        return 0.0 if (not self.dw or t is None) else float(np.sqrt(t**2 * sd**2 / (t**2 + sd**2)))

    def m12(self, A, s=0.0):
        w = self.shell_weights(s)
        a0, C = self.inv.power(A)
        W = w[:, None] * w[None, :]
        return ((w * (a0 - self.a0_ref)).abs().pow(2).sum() / self.a0_ref.abs().pow(2).sum()
                + sum((W * (c - cr)).abs().pow(2).sum() for c, cr in zip(C, self.C_ref))
                / sum(cr.abs().pow(2).sum() for cr in self.C_ref))

    def m3(self, A, s=0.0):
        w = self.shell_weights(s)[self.inv.shells]
        W = w[:, None, None] * w[None, :, None] * w[None, None, :]
        d = (W * (self.inv.bispectrum(A) - self.G_ref)).pow(2).sum(dim=(3, 4, 5))
        return (d[self.blocks] / self.G_ref_norm[self.blocks]).mean()

    def img_variants(self, x):
        """All image-space loss variants of a structure x (model atom order), as floats (needs img_variants=True)."""
        x = x[self.keep]
        A = self.inv.coefficients(x - x.mean(0), self.rho)
        return {k: float(v) for k, v in self.img_loss.variants(self.img.moments(A, True)).items()}

    def img_losses(self, A, third=None):
        """Image-space (m12, m3 or None) of coefficients A against the image data."""
        third = self.order >= 3 if third is None else third
        if getattr(self, "pose", None) is not None:
            return self.img_loss(self.pose_moments(A, third))
        if self.shift_env is None:
            return self.img_loss(self.img.moments(A, third))
        m = self.img.moments(A, third=False)
        if self.shift_mode == "fit":
            s = self.shift_env.fit_sigma(m["a"].detach(), m["c2"].detach(),
                                         lambda a_, c2_, C_: self.img_loss.m12(dict(a=a_, c2=c2_, C=C_)))
        else:
            s = float(self.shift_mode)
        self.shift_sigma = s
        a2, c22, C2 = self.shift_env.apply12(m["a"], m["c2"], s)
        c3 = self.shift_env.apply3(self.img_wide.c3(A), s) if third else None
        return self.img_loss(dict(a=a2, c2=c22, C=C2, c3=c3))

    def _pose_frame(self, x):
        """Rotate x into the frame of the viewing density (Kabsch on CA atoms, rotation not differentiated)."""
        ref = self.pose_ref_ca
        if ref is not None:
            with torch.no_grad():
                P = x[self.ca_pred_t].detach().double()
                Pc, Qc = P - P.mean(0), ref - ref.mean(0)
                U, _, Vt = torch.linalg.svd(Pc.T @ Qc)
                d = torch.sign(torch.linalg.det(Vt.T @ U.T))
                R = Vt.T @ torch.diag(torch.stack([torch.ones_like(d), torch.ones_like(d), d])) @ U.T
            x = (x - x.mean(0)) @ R.T.to(x.dtype)
        if self.pose_mode == "fit" and self.pose_calls % self.pose_every == 0:
            self.pose_ref_ca = x[self.ca_pred_t].detach().double()   # the frame of the fit about to happen
        return x

    def pose_moments(self, A, third):
        """Model moments under the current viewing density; in fit mode, theta is refitted by the exact QP every
        pose_every calls (moments are affine in theta and the loss is a quadratic form: writeup, Unknown pose density)."""
        from moments.pose_moments import combine, fit_theta

        A = A.to(torch.complex64)
        withC = lambda m: dict(m, C=(self.pose_Binv @ m["c2"].reshape(m["c2"].shape[0], -1)).reshape(m["c2"].shape))
        if self.pose_mode == "fit" and getattr(self, "_pose_live", False):   # only for guided structures
            if self.pose_calls % self.pose_every == 0:
                with torch.no_grad():
                    basis = self.pose.basis_moments(A.detach(), self.pose_dens, third=third)
                    m0 = withC(combine(basis, self.pose_theta))
                    n12 = float(self.img_loss.m12(m0))
                    n3 = float(self.img_loss.m3(m0)) if third else 1.0
                    J = lambda m: float(self.img_loss.m12(withC(m))) / n12 + (
                        float(self.img_loss.m3(m)) / n3 if third else 0.0)
                    self.pose_theta, self.pose_info = fit_theta(basis, J, self.pose_dens, self.pose_colloc,
                                                                theta0=self.pose_theta)
                self.pose_nu = self.pose.of_theta(self.pose_dens, self.pose_theta)
            self.pose_calls += 1
        return withC(self.pose.moments(A, *self.pose_nu, third=third))

    def _init_delta(self, pred):
        """Particle centre off the centre of mass (image space). The data's particles are centred at c = (heavy-atom
        centre of mass of the model) + delta, delta in the frame of MOMENT_DELTA_REF (a structure with the model's
        atoms, e.g. the one delta was fitted for by `real_data compare --fit-offset`; may contain {seed} and
        wildcards). MOMENT_DELTA = "dx,dy,dz" or a json {file name of the reference: delta} (--offset-json). At every
        call delta is carried into x0hat's frame by a Kabsch rotation on CA atoms (not differentiated), and the
        moments are taken about c. MOMENT_DELTA_FIT = k > 0: every k calls with t <= MOMENT_DELTA_TMAX, delta is
        refined at fixed x by MOMENT_DELTA_STEPS L-BFGS steps on the reward's own loss (phase trick: Vhat on the
        nodes once), the move capped at MOMENT_DELTA_MAXSTEP A; without a reference, delta starts at 0 in the frame
        of the first x0hat."""
        import glob
        import biotite.structure.io as bio

        if getattr(self, "pose", None) is not None:
            raise ValueError("MOMENT_DELTA with a non-uniform viewing density is not implemented")
        spec, ref = env("MOMENT_DELTA", "", str), env("MOMENT_DELTA_REF", "", str).replace("{seed}", str(CURRENT["seed"]))
        paths = sorted(glob.glob(ref)) if ref else []
        if ref and len(paths) != 1:
            raise ValueError(f"MOMENT_DELTA_REF={ref!r} matches {len(paths)} files")
        if spec and not paths:
            raise ValueError("MOMENT_DELTA needs MOMENT_DELTA_REF (the structure whose frame delta is given in)")
        d = np.zeros(3)
        if spec.endswith(".json"):
            d = np.asarray(json.load(open(spec))[os.path.basename(paths[0])], float)
        elif spec:
            d = np.asarray([float(v) for v in spec.split(",")], float)
        is_ca = lambda a: (np.asarray(a.atom_name) == "CA") & (np.asarray(a.element) == "C")
        self.delta_ca_m = torch.as_tensor(is_ca(pred), device=self.dev)
        self.delta_heavy = torch.as_tensor(np.asarray(pred.element) != "H", device=self.dev)
        self.delta_ref = None
        if paths:
            st = bio.load_structure(paths[0])
            st = st[0] if hasattr(st, "stack_depth") else st
            self.delta_ref = torch.as_tensor(st.coord[is_ca(st)], dtype=torch.float64, device=self.dev)
            if len(self.delta_ref) != int(self.delta_ca_m.sum()):
                raise ValueError(f"MOMENT_DELTA_REF has {len(self.delta_ref)} CA atoms, the model {int(self.delta_ca_m.sum())}")
        self.delta = torch.as_tensor(d, dtype=torch.float64, device=self.dev)
        self.delta_every, self.delta_steps = env("MOMENT_DELTA_FIT", 0, int), env("MOMENT_DELTA_STEPS", 10, int)
        self.delta_tmax, self.delta_cap = env("MOMENT_DELTA_TMAX", 30.0, float), env("MOMENT_DELTA_MAXSTEP", 2.0, float)
        self.delta_calls, self.delta_info = 0, {}
        logger.info(f"[OracleMoment] particle centre: delta {np.round(d, 2).tolist()} A in the frame of "
                    f"{paths[0] if paths else 'the first x0hat'}" + (f"; refit every {self.delta_every} calls "
                    f"({self.delta_steps} L-BFGS steps, t <= {self.delta_tmax:g}, cap {self.delta_cap:g} A)"
                    if self.delta_every else ""))

    def _centre(self, xf):
        """Particle centre in x0hat's frame (gradient only through the centre of mass), refitting delta if due."""
        ca = xf[self.delta_ca_m].detach()
        if self.delta_ref is None:
            self.delta_ref = ca.double().clone()
        R = kabsch_rotation(ca, self.delta_ref)                          # x0hat frame -> reference frame
        d = R.T @ self.delta
        t = NOISE["t"]
        if self.delta_every and self.delta_calls % self.delta_every == 0 and (t is None or t <= self.delta_tmax):
            d = self._fit_delta(xf.detach(), d)
            self.delta = R @ d
        self.delta_calls += 1
        return xf[self.delta_heavy].mean(0) + d.to(xf.dtype)

    def _fit_delta(self, xf, d0):
        """delta (x0hat frame) minimizing log(m12 + eps) + lambda log m3 at fixed x, from d0; move capped."""
        third = self.order >= 3
        cm = xf[self.delta_heavy].mean(0)
        with torch.no_grad():
            V = self.inv.node_values(xf[self.keep] - cm, self.rho)              # moments about cm + d: V e^{2 pi i k w.d}
        om, K = self.inv.omega.double(), self.inv.kappa.double()

        def f(d):
            ph = 2 * np.pi * K[:, None] * (om @ d)[None]
            with full_precision():
                A = (V * torch.polar(torch.ones_like(ph), ph).to(V.dtype)) @ self.inv.WYc
            m12, m3 = self.img_losses(A, third)
            return torch.log(m12 + self.m12_eps) + (self.lam3 * torch.log(m3) if m3 is not None else 0.0)

        d = d0.clone().requires_grad_(True)
        opt = torch.optim.LBFGS([d], lr=1, max_iter=self.delta_steps, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            v = f(d)
            v.backward()
            return v

        with torch.enable_grad():
            f0 = float(f(d0))
            opt.step(closure)
        with torch.no_grad():
            step = d.detach() - d0
            d1 = d0 + step * min(1.0, self.delta_cap / max(float(step.norm()), 1e-12))
            f1 = float(f(d1))
        if not f1 < f0:
            d1, f1 = d0, f0
        self.delta_info = dict(t=NOISE["t"], before=f0, after=f1, move=float((d1 - d0).norm()))
        return d1

    def losses(self, x, s=0.0, space=None, third=None):
        """x: (N_model_atoms, 3) in model order; s: DW positional uncertainty (A); space: invariant | image (default:
        the reward's own). Returns (m12, m3 or None)."""
        space, third = space or self.space, (self.order >= 3 if third is None else third)
        c = self._centre(x) if getattr(self, "delta", None) is not None and space == "image" else None
        x = x[self.keep]
        live = getattr(self, "pose", None) is not None and space == "image"
        if live:
            x = self._pose_frame(x)
        A = self.inv.coefficients(x - (x.mean(0) if c is None else c), self.rho)
        if space == "image":
            self._pose_live = live
            try:
                return self.img_losses(A, third)
            finally:
                self._pose_live = False
        return self.m12(A, s), (self.m3(A, s) if third else None)

    def compute(self, sample, pdb_save_path=None):
        s = self.posterior_std()
        now, rewards = time.time(), []
        step_dt, self._last = (None if getattr(self, "_last", None) is None else now - self._last), now
        for i in range(sample.shape[-3]):
            x = sample[..., i, :, :]
            m12, m3 = self.losses(x, s)
            loss = m12 if m3 is None else (m12 + self.m12_eps) * m3.pow(self.lam3)
            rewards.append(-loss)
            xc = x[self.keep].detach().cpu().numpy()
            rp, rm = kabsch_rmsd(self.ca_ref, xc[self.ca_pred])
            rec = dict(step=len(self.trace), t=NOISE["t"], s=s, m12=m12.item(), m3=None if m3 is None else m3.item(),
                       rmsd=float(rp), rmsd_mirror=float(rm), space=self.space, dt=step_dt, shift_sigma=getattr(self, "shift_sigma", None),
                       delta=(None if getattr(self, "delta", None) is None else self.delta.tolist()),
                       delta_fit=(dict(self.delta_info) if getattr(self, "delta", None) is not None else None),
                       pose_theta=(self.pose_theta.tolist() if getattr(self, "pose_mode", "") == "fit" else None),
                       pose_fit=(dict(self.pose_info) if getattr(self, "pose_mode", "") == "fit" else None),
                       mem=torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None)
            self.trace.append(rec)
            logger.info(f"[OracleMoment] t {rec['t'] or float('nan'):.3g}, s {s:.2f}A, m12 {rec['m12']:.4e}"
                        + ("" if m3 is None else f", m3 {rec['m3']:.4e}")
                        + ("" if rec["delta"] is None else f", delta {np.round(rec['delta'], 1).tolist()}") + f", CA RMSD to x*: proper {rp:.2f}A, mirror {rm:.2f}A"
                        + _suffix(step_dt, rec["mem"]))
        if self.trace_path:
            with open(self.trace_path, "w") as f:
                json.dump(self.trace, f)
        r = torch.stack(rewards)
        return r.mean() if self.agg == "mean" else r.sum() if self.agg == "sum" else r


if __name__ == "__main__":
    # Use the objects of the importable module `moments.reward`, not this `__main__` copy: otherwise the module is
    # loaded twice and state shared with other modules (NOISE, CURRENT) would live in two separate dictionaries.
    import embedopt.reward.map as _map
    import moments.reward as mr
    from moments.partial import install_partial_diffusion

    _map.MapReward = mr.OracleMomentReward  # inference.py builds MapReward for reward type "map"
    mr.install_noise_hook()
    install_partial_diffusion()  # no-op unless PARTIAL_INIT is set
    from embedopt.inference.inference import main

    main()