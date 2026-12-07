"""Single-device adaptation of THUML Transolver++, pinned in third_party/.

MIT licensed upstream: copyright (c) 2025 THUML @ Tsinghua University.
See third_party/Transolver_plus/LICENSE. The output head is factored out of
the final block; all arms use the same model and differ only in block counts.
"""

from dataclasses import asdict, dataclass
import re

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class ModelConfig:
    width: int = 64
    heads: int = 4
    slices: int = 32
    mlp_ratio: int = 2
    evaluations: int = 4
    unique_blocks: int = 4
    input_channels: int = 3
    output_channels: int = 1
    dropout: float = 0.0
    checkpointing: bool = True

    def __post_init__(self):
        for key, value in asdict(self).items():
            if key not in {"dropout", "checkpointing"} and (type(value) is not int or value < 1):
                raise ValueError(f"{key} must be a positive integer")
        if self.width % self.heads:
            raise ValueError("width must be divisible by heads")
        if self.unique_blocks > self.evaluations or self.evaluations % self.unique_blocks:
            raise ValueError("evaluations must be a multiple of unique_blocks")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")


class MLP(nn.Module):
    def __init__(self, inputs, hidden, outputs):
        super().__init__()
        self.linear_pre = nn.Sequential(nn.Linear(inputs, hidden), nn.GELU())
        self.linear_post = nn.Linear(hidden, outputs)

    def forward(self, x):
        return self.linear_post(self.linear_pre(x))


class PhysicsAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        c, h, m = config.width, config.heads, config.slices
        d = c // h
        self.heads, self.dim_head = h, d
        self.bias = nn.Parameter(torch.full((1, h, 1, 1), 0.5))
        self.proj_temperature = nn.Sequential(
            nn.Linear(d, m), nn.GELU(), nn.Linear(m, 1), nn.GELU()
        )
        self.in_project_x = nn.Linear(c, c)
        self.in_project_slice = nn.Linear(d, m)
        nn.init.orthogonal_(self.in_project_slice.weight)
        self.to_q = nn.Linear(d, d, bias=False)
        self.to_k = nn.Linear(d, d, bias=False)
        self.to_v = nn.Linear(d, d, bias=False)
        self.to_out = nn.Sequential(nn.Linear(c, c), nn.Dropout(config.dropout))
        # Upstream behaviour: Gumbel noise on slice logits in training AND evaluation.
        # Not a parameter or config field, so checkpoints and configs are unchanged.
        self.stochastic = True

    def forward(self, x):
        b, n, c = x.shape
        mid = self.in_project_x(x).reshape(b, n, self.heads, self.dim_head)
        mid = mid.permute(0, 2, 1, 3).contiguous()
        temperature = (self.proj_temperature(mid) + self.bias).clamp(min=0.01)
        logits = self.in_project_slice(mid)
        # Preserve upstream stochastic slicing in BOTH train and eval. Never
        # reseed inside this call: separate iterations require independent draws.
        if self.stochastic:
            uniform = torch.rand_like(logits)
            noise = -torch.log(-torch.log(uniform + 1e-8) + 1e-8)
            logits = logits + noise
        weights = (logits / temperature).softmax(dim=-1)
        norm = weights.sum(2)
        tokens = torch.einsum("bhnc,bhng->bhgc", mid, weights).contiguous()
        # Single device: upstream point-shard all-reduces are identity operations.
        tokens = tokens / (norm + 1e-5).unsqueeze(-1)
        tokens = F.scaled_dot_product_attention(
            self.to_q(tokens), self.to_k(tokens), self.to_v(tokens)
        )
        out = torch.einsum("bhgc,bhng->bhnc", tokens, weights)
        out = out.permute(0, 2, 1, 3).reshape(b, n, c)
        return self.to_out(out)


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.width)
        self.Attn = PhysicsAttention(config)
        self.ln_2 = nn.LayerNorm(config.width)
        self.mlp = MLP(config.width, config.width * config.mlp_ratio, config.width)
        self.checkpointing = config.checkpointing

    def forward(self, x):
        if self.training and self.checkpointing:
            x = x + checkpoint(self.Attn, self.ln_1(x), use_reentrant=True)
            return x + checkpoint(self.mlp, self.ln_2(x), use_reentrant=True)
        x = x + self.Attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class Transolver(nn.Module):
    def __init__(self, config=ModelConfig()):
        super().__init__()
        self.config = config
        c = config.width
        self.preprocess = MLP(config.input_channels, c * 2, c)
        # Keep the upstream optional-condition embedding, including its parameters.
        # It is unused for Darcy and does not acquire optimizer state there.
        self.embedding = nn.Linear(3, c)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.unique_blocks)])
        self.ln_3 = nn.LayerNorm(c)
        self.mlp2 = nn.Linear(c, config.output_channels)
        self.apply(self._initialize)
        self.placeholder = nn.Parameter(torch.rand(c) / c)

    @staticmethod
    def _initialize(module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)

    def forward(self, inputs, condition=None):
        x = self.preprocess(inputs) + self.placeholder[None, None, :]
        if condition is not None:
            x = x + self.embedding(condition).unsqueeze(1)
        for step in range(self.config.evaluations):
            x = self.blocks[step % len(self.blocks)](x)
        return self.mlp2(self.ln_3(x))

    def unique_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def set_slice_noise(model, enabled):
    """Turn the upstream Gumbel slice noise on (default) or off, e.g. for a noise-off evaluation."""
    for module in model.modules():
        if isinstance(module, PhysicsAttention):
            module.stochastic = bool(enabled)
    return model


def arm_shape(arm):
    """U8: eight independent blocks; S2x4: AB repeated four times (eight calls)."""
    untied = re.fullmatch(r"U([1-9][0-9]*)", arm)
    shared = re.fullmatch(r"S([1-9][0-9]*)x([1-9][0-9]*)", arm)
    if untied:
        unique = evaluations = int(untied[1])
    elif shared:
        unique = int(shared[1])
        evaluations = unique * int(shared[2])
    else:
        raise ValueError(f"Invalid arm {arm!r}; use U<blocks> or S<blocks>x<repeats>")
    if evaluations > 64:
        raise ValueError("At most 64 block applications are supported")
    return unique, evaluations


def initialization_depth(arms):
    # Retain the original four-block initialization for existing pilot configs.
    return max(4, *(arm_shape(arm)[0] for arm in arms))


def make_arm(arm, seed, *, reference_depth=None, **kwargs):
    """Pair initial embedding, head and corresponding blocks across a suite.

    Copy from a common canonical untied model. Its depth is the largest unique
    block count in the suite, at least four. This preserves the old pilot's
    initialization while making U8/S1x8 share the same head and first block.
    """
    unique, evaluations = arm_shape(arm)
    reference_depth = reference_depth or max(4, unique)
    if type(reference_depth) is not int or not unique <= reference_depth <= 64:
        raise ValueError("reference_depth must cover every unique block and be <=64")
    torch.manual_seed(seed)
    reference = Transolver(ModelConfig(unique_blocks=reference_depth,
                                      evaluations=reference_depth, **kwargs))
    if unique == evaluations == reference_depth:
        return reference
    result = Transolver(ModelConfig(unique_blocks=unique, evaluations=evaluations, **kwargs))
    subset = {key: value for key, value in reference.state_dict().items()
              if not key.startswith("blocks.") or int(key.split(".")[1]) < unique}
    result.load_state_dict(subset, strict=True)
    return result
