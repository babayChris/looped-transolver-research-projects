"""Published weight-tied / iterative neural-operator baselines for the test-time looping study.

Protocol: docs/test-time-looping/protocol.md (LT1 arms LT-DEQ and LT-IRNO; used again in LT2
and LT4). Both models expose the interface of looping.Looped:

    forward(x, loops=None)          x [B, N, 3] = [x-coord, y-coord, standardised log a] on a
                                    row-major g*g grid (contrast.grid_coordinates); returns the
                                    standardised pressure [B, N, 1]. Works at any g.
    sample_train_loops(generator)   iteration count for one training batch (fixed, as in both papers)
    select_loops                    iteration count for validation / checkpoint choice
    loop_outputs(x, counts, trace)  predictions after each count from one pass, plus optional
                                    per-case ||h(t) - h(t-1)|| / ||h(t-1)||, shape [B, max(counts)]
    unique_parameters()             trainable parameter count
    fixed_depth = False

Both models count their own training forward calls (buffer `train_calls`, incremented on every
forward in train mode with grad enabled) to reproduce the papers' two-phase schedules. The
runner must therefore call forward exactly once per optimiser step in train mode.

FLOP note: torch.utils.flop_counter counts torch.fft.* as 0 FLOPs and counts a complex einsum
as if it were real (1/4 of its real-arithmetic cost). Matched-FLOP comparisons of these FNO-based
models must add the spectral-convolution cost analytically: each model's
uncounted_flops(n_points, loops) returns exactly that missing amount (batch 1).

---------------------------------------------------------------------------------------------
FNO-DEQ  (class FNODEQ, name "DEQ")
---------------------------------------------------------------------------------------------
Marwah, Pokle, Kolter, Lipton, Lu, Risteski, "Deep Equilibrium Based Neural Operators for
Steady-State PDEs", NeurIPS 2023, arXiv 2312.00234. Followed the authors' released code:
https://github.com/risteskilab/deq-neural-operators, commit
8bf24bd244e17b54903b3f7f5952399ab56ccfda (2023-12-14): models/fourier_2d_deq.py (FNO2dDEQ,
BasicBlock), models/commons.py (SpectralConv2d, MLP2d), lib/solvers.py (anderson),
runners/fourier_2d_runner_darcy.py and runners/scripts/darcy/run_deq.sh (Darcy settings:
add_mlp=True, depth_per_block=1, use_pg=True, tau=0.5, pg_steps=1, solver_steps=32,
pretrain_iter_steps=8, pretrain_steps=300 from runners/configs/darcy/config.yaml).

Architecture (as FNO2dDEQ with add_mlp=True, normalize=False):
  lift      v0 = Linear(3 -> width)(x), then zero-pad right/bottom by p cells -> injection u
  f(z; u)   three input-injected Fourier layers, weights tied across iterations:
              z <- GELU( MLP(Spectral(z)) + Conv1x1(z) + u )      (x3, separate weights)
            MLP = 1x1 conv width->width, GELU, 1x1 conv width->width
  solve     z* = f(z*; u) from z0 = 0 with Anderson acceleration (m=5, lambda=1e-4, beta=1)
  readout   y = MLP(Spectral(z*)) + Conv1x1(z*); crop padding; Q = 1x1 conv width->4*width,
            GELU, 1x1 conv 4*width->1
One "loop" = one evaluation of f (three Fourier layers) inside the solver.

Training gradient scheme (authors' code, use_pg=True):
  * First `pretrain_steps` (300) training forwards: no solver; z is unrolled with 8 plain
    fixed-point iterations z <- f(z) from 0 WITH full backprop (authors' "pretrain" mode).
  * Afterwards: `loops` (default 32) Anderson iterations under torch.no_grad, then one phantom
    gradient step with grad, z <- (1 - tau) z + tau f(z), tau = 0.5 (Geng et al. 2021), and the
    readout acts on that z. In eval mode the readout acts on the solver output directly.
  sample_train_loops always returns 32 (fixed; the paper does not randomise).

Deviations / assumptions (DEQ):
  * Size: the paper's Darcy model is width 32, 12 modes, 2.37M parameters. We keep width 32
    and use 8 modes (about 1.06M parameters) to sit in the study's 0.6-1.2M band; the training
    grid (33) is also 2.6x coarser than the paper's 85.
  * Padding: the authors pad 9 cells at 85x85 (as Li et al.'s FNO Darcy code). We pad
    round(9/84 * (g-1)) cells (3 at g=33, 7 at g=65, 14 at g=129), i.e. the same fraction of
    the domain at every resolution. Modes are fixed (clamped only if a tiny grid has fewer).
  * Anderson output: the authors return the iterate with the lowest residual, selected with a
    residual norm taken over the WHOLE batch (so one case's output depends on its batchmates),
    and their early-stop tolerance is overwritten to 1e-9 so they always run to the threshold.
    We return the latest Anderson iterate after exactly `loops` evaluations of f, per case,
    which makes forward(loops=k) and loop_outputs agree exactly and is batch-independent.
  * Hidden-state trace: h(t) is the Anderson iterate after t evaluations (full padded state).
    h(0) = 0, so the t=1 relative change is defined as 1.
  * Authors' optimiser: Adam, lr 1e-3, weight decay 1e-4, cosine annealing, 500 epochs, batch
    32, relative-L2 loss on un-normalised outputs, input noise in some runs. The study's shared
    optimiser (Adam, one-cycle, MSE on standardised targets) is used instead.
  * Input: the authors feed (a, x, y) with per-point Gaussian-normalised a; we feed the study's
    (x, y, scalar-standardised log a). Same channel count.

---------------------------------------------------------------------------------------------
IRNO-style  (class IRNO, name "IRNO")
---------------------------------------------------------------------------------------------
Liu, Shang, Wang, Ren, Yang, "Iterative Refinement Neural Operators are Learned Fixed-Point
Solvers: A Principled Approach to Spectral Bias Mitigation", ICML 2026, arXiv 2605.24041.
Followed the authors' released code: https://github.com/xiaotianliu-dartmouth/
Iterative_Refinement_Neural_Operator, commit d5522dd16aa1f15e0c9111105a781638ec26fc37
(2026-05-25): models/model.py (RefinementOperator), models/losses.py, train.py, config.yaml.

Method:  h0 = T_base(x) (a frozen, pretrained base operator);  h_{k+1} = h_k + alpha *
Phi_theta([x, h_k]), with one shared refinement operator Phi (a U-Net: per level two 3x3 convs
each followed by channel LayerNorm and GELU, 2x max-pool down, bilinear x2 upsample + 3x3 conv
up, skip concatenation, 1x1 output conv initialised xavier gain 0.1, bias 0). alpha = 0.2,
training horizon K = 6 (config.yaml). One "loop" = one refinement step (one U-Net call).
Training (train.py): base output under no_grad; full backprop through all K steps (no detach).

Base operator: the paper wraps a pretrained FNO from The Well. Darcy has no such model, so the
base is a standard Li et al. FNO2d (lift Linear(3->w), 4 Fourier layers Spectral + Conv1x1 with
GELU between, the same fractional padding as the DEQ, projection w->128->1), trained INSIDE this
module in a first phase, then frozen, reproducing "pretrain base, freeze, train refinement":
  * Phase 1, the first `base_steps` training forwards: output = base(x); only the base gets
    gradients (the refiner's grads stay None, so Adam leaves it unchanged).
  * Phase 2: base runs under no_grad (frozen; its grads stay None) and `loops` (default K = 6)
    refinement steps are applied with full backprop.
  Default base_steps = 18750 = half of the study's 300 epochs x 125 batches (2000 cases, batch
  16). Pass base_steps=0 for joint end-to-end training with the base never frozen.

Deviations / assumptions (IRNO):
  * Loss: the paper trains with (1/K) sum_k [MSE(h_k, y) + 1.0 * progressive spectral loss
    (lambda from 1 to 2 over k)] + 0.01 * ||Phi(x, y)||^2 (fixed-point regulariser, warmed up
    over 5 epochs). The shared runner uses MSE on the final output only. `paper_loss(x, y)`
    implements the paper's objective (without the epoch warm-ups) for a runner that opts in.
  * U-Net depth 3 (paper: 4) with base_channels 16 (paper: 16): depth 4 alone is about 2.1M
    parameters and reduces a 33-point grid to 3x3. The grid is zero-padded right/bottom to a
    multiple of 2^depth and cropped back. Convolutions use zero padding (the code's
    non-periodic option; the paper's data are periodic and use circular padding).
  * The U-Net is a local, grid-dependent operator (3x3 kernels in cells), as in the paper, so
    on finer test grids its physical receptive field shrinks: grid extrapolation is confounded.
  * Input to Phi: [x (3 channels), h_k (1 channel)] on the grid, as in the paper (input concatenated
    with the current estimate).
  * Hidden-state trace: h(t) is the prediction field h_t on the grid (1 channel); h(0) is the
    base output. Counts may include 0 (the base prediction).
  * Authors' optimiser: AdamW-style Adam with weight decay 1e-5, lr 3e-4, cosine to 1e-6, 150
    epochs, batch 16, grad clip 1. The study's shared optimiser is used instead.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


# ----------------------------------------------------------------------------------------- utils

def _to_grid(x):
    """[B, N, C] row-major points -> [B, C, g, g] (rows = y, columns = x)."""
    b, n, c = x.shape
    g = math.isqrt(n)
    if g * g != n:
        raise ValueError(f"{n} points is not a square grid")
    return x.reshape(b, g, g, c).permute(0, 3, 1, 2)


def _to_points(y):
    """[B, C, g, g] -> [B, g*g, C]."""
    b, c = y.shape[:2]
    return y.permute(0, 2, 3, 1).reshape(b, -1, c)


def _relative_change(new, old):
    """Per-case ||new - old|| / ||old|| over all channels and points; 1 where old is zero."""
    diff = torch.linalg.vector_norm((new - old).flatten(1), dim=1)
    base = torch.linalg.vector_norm(old.flatten(1), dim=1)
    return torch.where(base > 0, diff / base.clamp_min(1e-30), torch.ones_like(diff))


def fno_padding(grid, cells_at_85=9):
    """Right/bottom zero padding: the FNO Darcy code's 9 cells at 85 points, as a fixed fraction."""
    return max(1, round(cells_at_85 / 84 * (grid - 1)))


class SpectralConv2d(nn.Module):
    """Li et al. / authors' 2-D Fourier layer: keep `modes` x `modes` low frequencies (both signs
    of the first axis), multiply by complex weights. Modes are clamped on very small grids."""

    def __init__(self, channels, modes):
        super().__init__()
        self.channels, self.modes = channels, modes
        scale = 1 / (channels * channels)
        self.weights1 = nn.Parameter(scale * torch.rand(channels, channels, modes, modes, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(scale * torch.rand(channels, channels, modes, modes, dtype=torch.cfloat))

    def forward(self, x):
        b, c, h, w = x.shape
        x_ft = torch.fft.rfft2(x)
        m1, m2 = min(self.modes, h // 2), min(self.modes, w // 2 + 1)
        out = torch.zeros(b, c, h, w // 2 + 1, dtype=torch.cfloat, device=x.device)
        out[:, :, :m1, :m2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, :m1, :m2],
                                           self.weights1[:, :, :m1, :m2])
        out[:, :, -m1:, :m2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, -m1:, :m2],
                                            self.weights2[:, :, :m1, :m2])
        return torch.fft.irfft2(out, s=(h, w))


    def uncounted_flops(self, h, w):
        """FLOPs FlopCounterMode misses for one call at batch 1 on an h x w grid (see
        uncounted_spectral_flops)."""
        return uncounted_spectral_flops(self.channels, self.modes, h, w)


def uncounted_spectral_flops(channels, modes, h, w):
    """Forward FLOPs of one SpectralConv2d call (batch 1, h x w padded grid) that
    torch.utils.flop_counter.FlopCounterMode does not count.

    Conventions:
      * FFT: a 2-D real FFT of C channels on h x w costs 2.5 * C * h * w * log2(h * w) (the
        usual 5 N log2 N for a complex FFT, halved for real input); irfft2 is counted the same.
        The counter reports 0 for both.
      * Complex einsum: one complex multiply-add = 4 real multiplies + 4 real adds = 8 FLOPs, so
        the two einsums cost 2 * 8 * C^2 * m1 * m2. The counter treats them as real matmuls and
        reports 2 * 2 * C^2 * m1 * m2 (checked in tests), so 2 * 6 * C^2 * m1 * m2 is missing.
      * Element-wise work (the zero-filled spectrum, slicing) is not counted, as the counter
        counts no element-wise ops anywhere (consistent with the Transolver arms).
    """
    m1, m2 = min(modes, h // 2), min(modes, w // 2 + 1)
    fft = 2 * 2.5 * channels * h * w * math.log2(h * w)
    einsum_missing = 2 * 6 * channels * channels * m1 * m2
    return int(round(fft)) + einsum_missing


class MLP2d(nn.Module):
    def __init__(self, inputs, outputs, hidden):
        super().__init__()
        self.mlp1 = nn.Conv2d(inputs, hidden, 1)
        self.mlp2 = nn.Conv2d(hidden, outputs, 1)

    def forward(self, x):
        return self.mlp2(F.gelu(self.mlp1(x)))


# --------------------------------------------------------------------------------------- FNO-DEQ

class _InjectedLayers(nn.Module):
    """Authors' BasicBlock (add_mlp=True): three input-injected Fourier layers."""

    def __init__(self, width, modes):
        super().__init__()
        self.convs = nn.ModuleList(SpectralConv2d(width, modes) for _ in range(3))
        self.mlps = nn.ModuleList(MLP2d(width, width, width) for _ in range(3))
        self.ws = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(3))

    def forward(self, z, injection):
        for conv, mlp, w in zip(self.convs, self.mlps, self.ws):
            z = F.gelu(mlp(conv(z)) + w(z) + injection)
        return z


def anderson_iterates(f, z0, steps, m=5, lam=1e-4, beta=1.0):
    """Yield (t, z_t) for t = 1..steps: the Anderson iterate after t evaluations of f.

    Same update as the authors' lib/solvers.anderson (history m, Tikhonov lam, mixing beta;
    z_1 = f(z_0)), but solved per case and without lowest-residual selection or early stop."""
    shape, b = z0.shape, z0.shape[0]
    xs, fs = [], []
    z = z0.reshape(b, -1)
    for t in range(1, steps + 1):
        xs.append(z)
        fs.append(f(z.reshape(shape)).reshape(b, -1))
        xs, fs = xs[-m:], fs[-m:]
        n = len(xs)
        X, Fx = torch.stack(xs, 1), torch.stack(fs, 1)
        G = Fx - X
        H = torch.zeros(b, n + 1, n + 1, dtype=z.dtype, device=z.device)
        H[:, 0, 1:] = H[:, 1:, 0] = 1
        H[:, 1:, 1:] = G @ G.transpose(1, 2) + lam * torch.eye(n, dtype=z.dtype, device=z.device)
        rhs = torch.zeros(b, n + 1, 1, dtype=z.dtype, device=z.device)
        rhs[:, 0] = 1
        alpha = torch.linalg.solve(H, rhs)[:, 1:, 0]  # [b, n]
        z = beta * (alpha[:, None] @ Fx)[:, 0] + (1 - beta) * (alpha[:, None] @ X)[:, 0]
        yield t, z.reshape(shape)


class FNODEQ(nn.Module):
    fixed_depth = False

    def __init__(self, width=32, modes=8, solver_steps=32, tau=0.5, pg_steps=1,
                 pretrain_steps=300, pretrain_iter_steps=8, anderson_m=5, anderson_lam=1e-4,
                 anderson_beta=1.0):
        super().__init__()
        self.width, self.modes = width, modes
        self.select_loops = solver_steps
        self.tau, self.pg_steps = tau, pg_steps
        self.pretrain_steps, self.pretrain_iter_steps = pretrain_steps, pretrain_iter_steps
        self.anderson = dict(m=anderson_m, lam=anderson_lam, beta=anderson_beta)
        self.fc = nn.Linear(3, width)
        self.deq_block = _InjectedLayers(width, modes)
        self.conv = SpectralConv2d(width, modes)
        self.mlp = MLP2d(width, width, width)
        self.w0 = nn.Conv2d(width, width, 1)
        self.q = MLP2d(width, 1, width * 4)
        self.register_buffer("train_calls", torch.zeros((), dtype=torch.long))

    def sample_train_loops(self, generator):
        return self.select_loops

    def unique_parameters(self):
        return sum(p.numel() * (2 if p.is_complex() else 1) for p in self.parameters() if p.requires_grad)

    def uncounted_flops(self, n_points, loops):
        """FLOPs FlopCounterMode misses for one eval forward(loops=loops) at batch 1 on a
        g x g grid, n_points = g*g: FFTs and 3/4 of the complex einsums of the 3 Fourier layers
        in each of the `loops` evaluations of f, plus the readout's Fourier layer, all on the
        padded (g+p) x (g+p) grid. Conventions: uncounted_spectral_flops.

        Anderson mixing is excluded: its matmuls (G G^T and the alpha-weighted sums) ARE
        counted by FlopCounterMode, and torch.linalg.solve on the (m+1) x (m+1) system (at most
        6 x 6, ~10^2 FLOPs) is negligible. A train-mode forward adds one phantom-gradient
        evaluation of f, not included here."""
        g = math.isqrt(n_points)
        if g * g != n_points:
            raise ValueError(f"{n_points} points is not a square grid")
        side = g + fno_padding(g)
        per_layer = self.conv.uncounted_flops(side, side)  # all spectral layers share C and modes
        return per_layer * (3 * loops + 1)

    def inject(self, x):
        """Lifted, padded input u [B, width, g+p, g+p] and the grid size g."""
        grid = _to_grid(x)
        g = grid.shape[-1]
        p = fno_padding(g)
        u = self.fc(grid.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return F.pad(u, [0, p, 0, p]), g

    def readout(self, z, g):
        y = self.mlp(self.conv(z)) + self.w0(z)
        return _to_points(self.q(y[..., :g, :g]))

    def _solve(self, u, steps):
        f = lambda z: self.deq_block(z, u)
        with torch.no_grad():
            z = torch.zeros_like(u)
            for _, z in anderson_iterates(f, z, steps, **self.anderson):
                pass
        return z

    def forward(self, x, loops=None):
        loops = self.select_loops if loops is None else loops
        if loops < 1:
            raise ValueError("loops must be >= 1")
        u, g = self.inject(x)
        if self.training and torch.is_grad_enabled():
            self.train_calls += 1
            if self.train_calls <= self.pretrain_steps:  # authors' pretraining: unrolled, full backprop
                z = torch.zeros_like(u)
                for _ in range(self.pretrain_iter_steps):
                    z = self.deq_block(z, u)
                return self.readout(z, g)
            z = self._solve(u, loops).requires_grad_()
            for _ in range(self.pg_steps):  # phantom gradient
                z = (1 - self.tau) * z + self.tau * self.deq_block(z, u)
            return self.readout(z, g)
        return self.readout(self._solve(u, loops), g)

    @torch.no_grad()
    def loop_outputs(self, x, counts, trace=False):
        wanted, last = set(counts), max(counts)
        if min(counts) < 1:
            raise ValueError("counts must be >= 1")
        u, g = self.inject(x)
        prev = torch.zeros_like(u)
        preds, deltas = {}, []
        for t, z in anderson_iterates(lambda s: self.deq_block(s, u), prev, last, **self.anderson):
            if trace:
                deltas.append(_relative_change(z, prev))
            prev = z
            if t in wanted:
                preds[t] = self.readout(z, g)
        return preds, (torch.stack(deltas, 1) if trace else None)


# ------------------------------------------------------------------------------------------ IRNO

class FNO2d(nn.Module):
    """Li et al. FNO2d (Darcy): lift, 4 Fourier layers, projection; fractional zero padding."""

    def __init__(self, width=24, modes=8, layers=4, projection=128):
        super().__init__()
        self.fc0 = nn.Linear(3, width)
        self.convs = nn.ModuleList(SpectralConv2d(width, modes) for _ in range(layers))
        self.ws = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(layers))
        self.fc1 = nn.Linear(width, projection)
        self.fc2 = nn.Linear(projection, 1)

    def forward(self, grid):
        g = grid.shape[-1]
        p = fno_padding(g)
        z = self.fc0(grid.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        z = F.pad(z, [0, p, 0, p])
        for i, (conv, w) in enumerate(zip(self.convs, self.ws)):
            z = conv(z) + w(z)
            if i < len(self.convs) - 1:
                z = F.gelu(z)
        z = z[..., :g, :g].permute(0, 2, 3, 1)
        return self.fc2(F.gelu(self.fc1(z))).permute(0, 3, 1, 2)


class LayerNorm2d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class RefinementUNet(nn.Module):
    """Authors' RefinementOperator (norm_type='layer'), zero padding, any grid size."""

    def __init__(self, in_channels=4, out_channels=1, base_channels=16, depth=3):
        super().__init__()
        self.depth = depth
        block = lambda i, o: nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1), LayerNorm2d(o), nn.GELU(),
            nn.Conv2d(o, o, 3, padding=1), LayerNorm2d(o), nn.GELU())
        self.encoders, ch = nn.ModuleList(), base_channels
        for i in range(depth):
            self.encoders.append(block(in_channels if i == 0 else ch // 2, ch))
            ch *= 2
        self.bottleneck = block(ch // 2, ch)
        self.upconvs, self.decoders = nn.ModuleList(), nn.ModuleList()
        for _ in range(depth):
            self.upconvs.append(nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
                                              nn.Conv2d(ch, ch // 2, 3, padding=1)))
            self.decoders.append(block(ch, ch // 2))
            ch //= 2
        self.output = nn.Conv2d(base_channels, out_channels, 1)
        nn.init.xavier_uniform_(self.output.weight, gain=0.1)
        nn.init.zeros_(self.output.bias)

    def forward(self, x):
        h, w = x.shape[-2:]
        unit = 2 ** self.depth
        x = F.pad(x, [0, -w % unit, 0, -h % unit])
        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bottleneck(x)
        for up, dec, skip in zip(self.upconvs, self.decoders, reversed(skips)):
            x = dec(torch.cat([up(x), skip], 1))
        return self.output(x)[..., :h, :w]


def spectral_loss(pred, target, lam):
    """Authors' radially weighted amplitude loss (models/losses.py), inputs [B, C, H, W]."""
    h, w = pred.shape[-2:]
    pa = torch.fft.rfft2(pred, norm="ortho").abs()
    ta = torch.fft.rfft2(target, norm="ortho").abs()
    fh = torch.fft.fftfreq(h, device=pred.device)[:, None]
    fw = torch.fft.rfftfreq(w, device=pred.device)[None, :]
    weights = 1.0 + (torch.sqrt(fh ** 2 + fw ** 2) / 0.5) ** lam
    weights = weights / weights.mean()
    return torch.mean(weights * (pa - ta) ** 2)


class IRNO(nn.Module):
    fixed_depth = False

    def __init__(self, K=6, alpha=0.2, base_width=24, base_modes=8, base_layers=4,
                 base_channels=16, depth=3, base_steps=18750, spectral_weight=1.0,
                 lambda_start=1.0, lambda_end=2.0, fp_weight=0.01):
        super().__init__()
        self.select_loops, self.alpha, self.base_steps = K, alpha, base_steps
        self.spectral_weight, self.lambdas, self.fp_weight = spectral_weight, (lambda_start, lambda_end), fp_weight
        self.base = FNO2d(base_width, base_modes, base_layers)
        self.refine = RefinementUNet(4, 1, base_channels, depth)
        self.register_buffer("train_calls", torch.zeros((), dtype=torch.long))

    def sample_train_loops(self, generator):
        return self.select_loops

    def unique_parameters(self):
        return sum(p.numel() * (2 if p.is_complex() else 1) for p in self.parameters() if p.requires_grad)

    def uncounted_flops(self, n_points, loops):
        """FLOPs FlopCounterMode misses for one eval forward(loops=loops) at batch 1 on a
        g x g grid, n_points = g*g: only the base FNO's Fourier layers (FFTs and 3/4 of the
        complex einsums, on the padded (g+p) x (g+p) grid; conventions:
        uncounted_spectral_flops). The U-Net refiner has no FFTs and no complex ops, so the
        counter already counts it fully; the result does not depend on `loops`."""
        g = math.isqrt(n_points)
        if g * g != n_points:
            raise ValueError(f"{n_points} points is not a square grid")
        side = g + fno_padding(g)
        return sum(conv.uncounted_flops(side, side) for conv in self.base.convs)

    def step(self, grid, h):
        return h + self.alpha * self.refine(torch.cat([grid, h], 1))

    def _phase(self):
        """'base' while the base operator trains, 'refine' afterwards (training only)."""
        if not (self.training and torch.is_grad_enabled()):
            return None
        self.train_calls += 1
        return "base" if self.train_calls <= self.base_steps else "refine"

    def _start(self, grid, phase):
        if phase == "refine" and self.base_steps > 0:
            with torch.no_grad():
                return self.base(grid)
        return self.base(grid)

    def forward(self, x, loops=None):
        loops = self.select_loops if loops is None else loops
        grid = _to_grid(x)
        phase = self._phase()
        h = self._start(grid, phase)
        if phase == "base":
            return _to_points(h)
        for _ in range(loops):
            h = self.step(grid, h)
        return _to_points(h)

    def paper_loss(self, x, y, loops=None):
        """The paper's objective for one batch (call instead of forward + MSE; counts as the
        batch's training forward). y: standardised targets [B, N, 1]."""
        loops = self.select_loops if loops is None else loops
        grid, target = _to_grid(x), _to_grid(y)
        phase = self._phase()
        h = self._start(grid, phase)
        if phase == "base":
            return F.mse_loss(h, target)
        lo, hi = self.lambdas
        total = 0.0
        for k in range(loops):
            h = self.step(grid, h)
            lam = lo + (hi - lo) * k / max(loops - 1, 1)
            total = total + F.mse_loss(h, target) + self.spectral_weight * spectral_loss(h, target, lam)
        fp = self.refine(torch.cat([grid, target], 1)).pow(2).mean()
        return total / loops + self.fp_weight * fp

    @torch.no_grad()
    def loop_outputs(self, x, counts, trace=False):
        wanted, last = set(counts), max(counts)
        grid = _to_grid(x)
        h = self.base(grid)
        preds, deltas = {}, []
        if 0 in wanted:
            preds[0] = _to_points(h)
        for t in range(1, last + 1):
            new = self.step(grid, h)
            if trace:
                deltas.append(_relative_change(new, h))
            h = new
            if t in wanted:
                preds[t] = _to_points(h)
        if trace:
            deltas = torch.stack(deltas, 1) if deltas else torch.zeros(x.shape[0], 0, device=x.device)
        return preds, (deltas if trace else None)


# --------------------------------------------------------------------------------------- factory

BASELINES = {"DEQ": FNODEQ, "IRNO": IRNO}


def make_baseline(name, seed, **kwargs):
    """Seed torch and build a baseline with its defaults (overridable by kwargs)."""
    if name not in BASELINES:
        raise ValueError(f"unknown baseline {name!r}; use one of {sorted(BASELINES)}")
    torch.manual_seed(seed)
    return BASELINES[name](**kwargs)
