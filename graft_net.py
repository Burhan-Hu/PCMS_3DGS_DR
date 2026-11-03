#
# Grafted structured pose operator (Operator A) for 3DGS-DR.
#
# The deferred-reflection color of 3DGS-DR is a single environment-map query
# conditioned on the reflected ray direction only. This graft replaces that
# single query with a camera-agnostic mode basis of M queries and generates the
# mixing coefficients from the camera pose:
#
#     log pi_m(x) = beta_m(x) + theta_m(P) + rho^{-1/2} q(P)^T kappa_m(x)
#
# where x is a per-pixel shading statistic, P = [R|t] is the camera pose,
# beta is a learned content prior, theta is a zero-initialized camera mode
# preference, q is a zero-initialized camera query and kappa is a small-random
# content key (a zero kappa would saddle the bilinear term dead). At step
# zero, theta = 0 and q = 0, so pi = softmax(beta): the
# mixture is camera-agnostic. Together with the replicated-mode envmap
# initialization (see GaussianModel.create_from_pcd), every mode returns the
# same color at initialization, hence the mixture returns exactly the
# unconditioned function of the host method at step zero.
#
import math
import torch
from torch import nn


class PoseEmbedder(nn.Module):
    """Camera pose P = [R|t] -> Fourier features -> shallow MLP -> embedding e(P).

    Mirrors the pose embedding of the operator design: all 12 pose components
    (9 rotation + 3 translation) receive order-L Fourier features (sin/cos),
    and a shallow MLP compresses them into a low-dimensional embedding whose
    output is scaled by a small factor to keep its initial magnitude bounded.
    Translation components are normalized by the training-camera bounding
    statistics (fit once, stored as buffers).
    """

    def __init__(self, embed_dim=8, fourier_L=4, hidden_dim=32, out_scale=0.1):
        super().__init__()
        self.fourier_L = fourier_L
        self.out_scale = out_scale
        f_dim = 12 * 2 * fourier_L
        self.mlp = nn.Sequential(
            nn.Linear(f_dim, hidden_dim), nn.ReLU(True),
            nn.Linear(hidden_dim, embed_dim))
        self.register_buffer('t_center', torch.zeros(3))
        self.register_buffer('t_scale', torch.ones(1))

    @torch.no_grad()
    def fit_translation_normalization(self, translations):
        """translations: (N,3) world-space camera centers of the training set."""
        center = translations.mean(dim=0)
        scale = (translations - center).abs().max().clamp_min(1e-6)
        self.t_center.copy_(center.to(self.t_center.device))
        self.t_scale.copy_(scale.reshape(1).to(self.t_scale.device))

    def forward(self, R, t):
        # R: (3,3), t: (3,) — the world-to-camera rotation and translation
        # (same convention as the host renderer's ray sampling).
        t = (t.reshape(3) - self.t_center) / self.t_scale
        p12 = torch.cat([R.reshape(-1).float(), t.reshape(-1).float()])  # 12
        freqs = (2.0 ** torch.arange(self.fourier_L, device=p12.device,
                                     dtype=p12.dtype)) * math.pi
        angles = p12[:, None] * freqs[None, :]                           # 12 x L
        feats = torch.cat([torch.sin(angles), torch.cos(angles)],
                          dim=-1).reshape(-1)                            # 12*2L
        return self.mlp(feats) * self.out_scale


class GraftAppearanceMixer(nn.Module):
    """Pose-conditioned mode-mixture for the deferred-reflection colors.

    content: (..., content_dim) per-pixel shading statistics
             [base_color(3), refl_strength(1), normal(3), reflected_dir(3)].
    Returns mixing weights pi: (..., n_modes), softmax over modes.
    """

    def __init__(self, content_dim=10, embed_dim=8, n_modes=3, rho=4):
        super().__init__()
        self.n_modes = n_modes
        self.rho = rho
        self.pose_embedder = PoseEmbedder(embed_dim=embed_dim)
        # content prior: learned, not zero-initialized
        self.beta = nn.Linear(content_dim, n_modes)
        # camera mode preference / camera query: zero-initialized
        self.theta = nn.Linear(embed_dim, n_modes)
        self.query = nn.Linear(embed_dim, rho)
        nn.init.zeros_(self.theta.weight); nn.init.zeros_(self.theta.bias)
        nn.init.zeros_(self.query.weight); nn.init.zeros_(self.query.bias)
        # content keys: NONZERO init, matching the reference implementation
        # (GroupedLinear uniform(-in^-0.5, in^-0.5)). Only q is zero-init, so
        # the bilinear interaction q^T kappa vanishes at step zero (function
        # preservation) while dL/dq ~ kappa != 0 lets q leave zero and the
        # term becomes trainable. Zero-initializing BOTH factors would be an
        # exact saddle (dL/dq ~ kappa = 0, dL/dkappa ~ q = 0).
        self.key = nn.Linear(content_dim, n_modes * rho)
        _b = content_dim ** -0.5
        torch.nn.init.uniform_(self.key.weight, -_b, _b)
        torch.nn.init.zeros_(self.key.bias)

    @torch.no_grad()
    def fit_pose_normalization(self, camera_centers):
        self.pose_embedder.fit_translation_normalization(camera_centers)

    def forward(self, content, R, t):
        e = self.pose_embedder(R, t)                                     # (embed_dim,)
        beta = self.beta(content)                                        # (..., M)
        theta = self.theta(e)                                            # (M,)
        q = self.query(e)                                                # (rho,)
        kappa = self.key(content).reshape(*content.shape[:-1],
                                           self.n_modes, self.rho)       # (..., M, rho)
        interact = (kappa @ q) / math.sqrt(self.rho)                     # (..., M)
        return torch.softmax(beta + theta + interact, dim=-1)


class GraftFullStack(nn.Module):
    """Full structural graft: K subspaces, each holding M modes with an
    elevated C-dimensional feature space, fused by a pose-modulated gate.

    Two operator structures are transplanted at once:

    (1) Per-space pose-conditioned mode mixture (Operator A inside every
        subspace). For subspace k and pixel content x,

            log pi_{k,m}(x) = beta_{k,m}(x) + theta_{k,m}(P)
                              + rho^{-1/2} q_k(P)^T kappa_{k,m}(x)

        with theta / q zero-initialized, kappa small-random (a zero kappa
        would saddle the bilinear interaction dead) and beta a learned
        content prior. Each mode owns a private decoder head mapping its C-dim
        feature to RGB; all heads start identical, so replicated texture
        modes decode to the same color at step zero.

    (2) Subspace fusion gate carrying the hypernetwork structure
        (Operator H). The routing weight of subspace k is

            W_k = A_k + U diag(gamma(P)) V

        where A_k is a per-subspace base weight, U and V are shared
        low-rank bases, and the camera-conditioned coefficients
        gamma(P) = G(e(P)) are produced by a zero-initialized linear
        hypernetwork G on the shared pose embedding. Fusion weights are
        omega = softmax over subspaces of the gate logits.

    Function preservation at step zero: gamma = 0 (zero-init G), and the
    per-point subspace offsets (opacity / reflection-strength / SH-DC
    deltas) are all zero, so every subspace renders the identical image of
    the host method; the gate weights sum to one, hence the fused output
    equals the unconditioned host output regardless of omega.
    """

    def __init__(self, content_dim=10, embed_dim=8, n_spaces=2, n_modes=3,
                 feat_dim=16, rank=8, rho=4, gate_hidden=16):
        super().__init__()
        self.n_spaces = n_spaces
        self.n_modes = n_modes
        self.feat_dim = feat_dim
        self.rank = rank
        self.rho = rho
        self.gate_hidden = gate_hidden
        K, M, C = n_spaces, n_modes, feat_dim

        self.pose_embedder = PoseEmbedder(embed_dim=embed_dim)

        # per-space mode mixtures (batched Operator A readouts)
        self.beta_w = nn.Parameter(torch.randn(K, content_dim, M) * (1.0 / content_dim ** 0.5))
        self.beta_b = nn.Parameter(torch.zeros(K, M))
        self.theta_w = nn.Parameter(torch.zeros(K, embed_dim, M))
        self.theta_b = nn.Parameter(torch.zeros(K, M))
        self.query_w = nn.Parameter(torch.zeros(K, embed_dim, rho))
        self.query_b = nn.Parameter(torch.zeros(K, rho))
        # content keys: NONZERO init matching the reference GroupedLinear
        # (uniform(-in^-0.5, in^-0.5)). Only q is zero-init: the bilinear term
        # vanishes at step zero (function preservation) yet dL/dq ~ kappa != 0.
        # Zero-initializing both factors would be an exact saddle and freeze
        # the interaction term dead.
        _b = content_dim ** -0.5
        self.key_w = nn.Parameter(torch.empty(K, content_dim, M * rho).uniform_(-_b, _b))
        self.key_b = nn.Parameter(torch.zeros(K, M * rho))

        # per-(space, mode) decoder heads C -> 3; every head starts from the
        # same random matrix so replicated modes decode identically at step 0
        head = torch.randn(C, 3) * (1.0 / C ** 0.5)
        self.head_w = nn.Parameter(head.unsqueeze(0).unsqueeze(0).repeat(K, M, 1, 1).contiguous())

        # subspace fusion gate with hypernetwork-modulated routing weights
        self.gate_A = nn.Parameter(torch.randn(K, gate_hidden, content_dim) * 0.1)
        self.gate_b = nn.Parameter(torch.zeros(K, gate_hidden))
        self.gate_U = nn.Parameter(torch.randn(gate_hidden, rank) * 0.1)
        self.gate_V = nn.Parameter(torch.randn(rank, content_dim) * 0.1)
        self.gate_w2 = nn.Parameter(torch.randn(K, gate_hidden) * 0.1)
        self.gate_c = nn.Parameter(torch.zeros(K))
        self.gate_gamma = nn.Linear(embed_dim, rank)   # hypernetwork G
        nn.init.zeros_(self.gate_gamma.weight)
        nn.init.zeros_(self.gate_gamma.bias)

    @torch.no_grad()
    def fit_pose_normalization(self, camera_centers):
        self.pose_embedder.fit_translation_normalization(camera_centers)

    def mode_weights(self, content, R, t):
        """content: (..., K, content_dim) per-pixel shading statistics of every
        subspace. Returns pi: (..., K, M) mode-mixing weights inside every
        subspace."""
        e = self.pose_embedder(R, t)                                   # (embed_dim,)
        lead = content.shape[:-2]
        flat = content.reshape(-1, self.n_spaces, content.shape[-1])   # (n, K, D)
        beta = torch.einsum('nkd,kdm->nkm', flat, self.beta_w) + self.beta_b
        theta = (e @ self.theta_w + self.theta_b)                      # (K, M)
        q = (e @ self.query_w + self.query_b)                          # (K, rho)
        kappa = torch.einsum('nkd,kdz->nkz', flat, self.key_w)
        kappa = kappa.reshape(-1, self.n_spaces, self.n_modes, self.rho)
        interact = (kappa * q.reshape(self.n_spaces, 1, self.rho)).sum(-1) \
                   / math.sqrt(self.rho)                               # (n, K, M)
        pi = torch.softmax(beta + theta + interact, dim=-1)            # (n, K, M)
        return pi.reshape(*lead, self.n_spaces, self.n_modes)

    def decode_modes(self, feats, pi, k):
        """Per-subspace mode decoding. feats: (..., M, C) raw elevated envmap
        features of subspace k; pi: (..., M) mode weights of subspace k.
        Returns the reflection color of subspace k: (..., 3)."""
        color = torch.einsum('...mc,mcj->...mj', feats, self.head_w[k])
        color = torch.sigmoid(color)
        return torch.einsum('...mj,...m->...j', color, pi)

    def fuse(self, content, R, t):
        """Subspace fusion weights omega: (..., K)."""
        e = self.pose_embedder(R, t)
        gamma = self.gate_gamma(e)                                     # (rank,)
        shared = (self.gate_U * gamma[None, :]) @ self.gate_V          # (hidden, D)
        W = self.gate_A + shared                                       # (K, hidden, D)
        h = torch.einsum('...d,khd->...kh', content, W) + self.gate_b  # (..., K, hidden)
        logits = (h * self.gate_w2).sum(-1) + self.gate_c              # (..., K)
        return torch.softmax(logits, dim=-1)
