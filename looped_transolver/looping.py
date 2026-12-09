"""Looped (weight-tied) Transolver arms for the test-time looping study, LT1 to LT4.

Protocol: docs/test-time-looping/protocol.md. Every arm, looped or not, exposes the same
interface so one runner can train and evaluate them all:

    forward(x, loops=None)             prediction after `loops` loops (default: select_loops)
    sample_train_loops(generator)      loop count for one training batch
    select_loops                       loop count used for validation and checkpoint choice
    loop_outputs(x, counts, trace)     predictions after each count in one pass, plus optional
                                       per-case relative hidden-state change at every loop
    fixed_depth                        True when the arm cannot change its depth (untied)

A loop applies the one shared block once. Without re-injection a loop is h <- block(h). With
re-injection the input embedding e is added to the block's input but not to the residual
stream: z = h + e, h <- h + (block(z) - z). The update is then zero at a fixed point, so the
hidden state can settle, which LT4 measures. h starts at e in both cases.
"""

import torch
from torch import nn

from .model import ModelConfig, Transolver, make_arm


class Untied(nn.Module):
    """The untied control: `blocks` independent blocks, depth fixed."""

    fixed_depth = True

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.select_loops = model.config.evaluations

    def forward(self, x, loops=None):
        if loops not in (None, self.select_loops):
            raise ValueError(f"untied model has fixed depth {self.select_loops}")
        return self.model(x)

    def sample_train_loops(self, generator):
        return self.select_loops

    @torch.no_grad()
    def loop_outputs(self, x, counts, trace=False):
        if set(counts) != {self.select_loops}:
            raise ValueError(f"untied model has fixed depth {self.select_loops}")
        return {self.select_loops: self.model(x)}, None

    def unique_parameters(self):
        return self.model.unique_parameters()


class Looped(nn.Module):
    """One shared Transolver++ block applied `loops` times."""

    fixed_depth = False

    def __init__(self, config, inject, sampling, loops):
        super().__init__()
        if sampling not in ("fixed", "uniform"):
            raise ValueError("sampling must be 'fixed' or 'uniform'")
        low, high = (loops, loops) if sampling == "fixed" else loops
        if not 1 <= low <= high:
            raise ValueError("bad loop range")
        self.core = Transolver(config)  # unique_blocks = evaluations = 1; its forward is not used
        self.inject, self.sampling, self.low, self.high = bool(inject), sampling, low, high
        self.select_loops = high

    def sample_train_loops(self, generator):
        if self.sampling == "fixed":
            return self.high
        return int(torch.randint(self.low, self.high + 1, (1,), generator=generator))

    def embed(self, x):
        return self.core.preprocess(x) + self.core.placeholder[None, None, :]

    def step(self, h, e):
        block = self.core.blocks[0]
        if not self.inject:
            return block(h)
        z = h + e
        return h + (block(z) - z)

    def readout(self, h):
        return self.core.mlp2(self.core.ln_3(h))

    def forward(self, x, loops=None):
        loops = loops or self.select_loops
        e = self.embed(x)
        h = e
        for _ in range(loops):
            h = self.step(h, e)
        return self.readout(h)

    @torch.no_grad()
    def loop_outputs(self, x, counts, trace=False):
        """Predictions after each loop count in `counts`, from one pass of max(counts) loops.
        With trace, also [batch, max(counts)]: ||h(t+1) - h(t)|| / ||h(t)|| per case."""
        wanted, last = set(counts), max(counts)
        e = self.embed(x)
        h, preds, deltas = e, {}, []
        for t in range(1, last + 1):
            new = self.step(h, e)
            if trace:
                deltas.append(torch.linalg.vector_norm(new - h, dim=(1, 2))
                              / torch.linalg.vector_norm(h, dim=(1, 2)).clamp_min(1e-12))
            h = new
            if t in wanted:
                preds[t] = self.readout(h)
        return preds, (torch.stack(deltas, 1) if trace else None)

    def unique_parameters(self):
        return self.core.unique_parameters()


def build(spec, seed, base):
    """Build one arm from its config entry. `base` holds the shared block settings (width,
    heads, slices, mlp_ratio, reference_depth). Width-128 arms are paired: every arm with a
    given seed starts from the same canonical untied model, so the looped block starts as the
    untied model's first block, with the same embedding and head."""
    kind = spec["kind"]
    shape = {k: spec.get(k, base[k]) for k in ("width", "heads", "slices", "mlp_ratio")}
    # LT5's benchmarks set their own channel counts; the Darcy configs leave the defaults.
    shape.update({k: base[k] for k in ("input_channels", "output_channels") if k in base})
    if kind == "untied":
        return Untied(make_arm(f"U{spec['blocks']}", seed, reference_depth=base["reference_depth"],
                               checkpointing=False, **shape))
    if kind == "looped":
        config = ModelConfig(unique_blocks=1, evaluations=1, checkpointing=False, **shape)
        model = Looped(config, spec["inject"], spec["sampling"], spec["loops"])
        if shape["width"] == base["width"] and shape["heads"] == base["heads"]:
            reference = make_arm("U1", seed, reference_depth=base["reference_depth"],
                                 checkpointing=False, **shape)
            model.core.load_state_dict(reference.state_dict(), strict=True)
        else:  # a different width cannot share weights; seed its own initialisation
            torch.manual_seed(seed)
            model.core = Transolver(config)
        return model
    if kind == "baseline":
        from .baselines import make_baseline

        return make_baseline(spec["name"], seed, **spec.get("kwargs", {}))
    raise ValueError(f"unknown arm kind {kind!r}")


def flops(model, x, loops):
    """Forward FLOPs for one call, counted by PyTorch's FLOP counter. The counter misses FFTs
    and most of a complex einsum, so FNO-based baselines add that cost analytically through
    their uncounted_flops(n_points, loops) method."""
    from torch.utils.flop_counter import FlopCounterMode

    counter = FlopCounterMode(display=False)
    with torch.no_grad(), counter:
        if getattr(model, "fixed_depth", False):
            model(x)
        else:
            model(x, loops=loops)
    extra = model.uncounted_flops(x.shape[1], loops) if hasattr(model, "uncounted_flops") else 0
    return int(counter.get_total_flops()) + int(extra) * x.shape[0]  # extra is per case
