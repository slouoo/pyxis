"""SMILES decoder based on Pyxis SmilesGPT."""

from typing import Mapping, Sequence
from dataclasses import asdict, dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class SmilesGPTConfig:
    vocab_size: int
    n_layer: int = 12
    n_head: int = 8
    n_embd: int = 512
    ffn_hidden: int = 1408
    rms_norm_eps: float = 1e-6
    initializer_std: float = 0.02
    max_seq_length: int = 1024
    embd_pdrop: float = 0.1
    resid_pdrop: float = 0.1
    attn_pdrop: float = 0.1
    rope_theta: float = 10000.0
    use_sdpa: bool = True

    def __post_init__(self):
        if (
            min(
                self.vocab_size, self.n_layer, self.n_head, self.n_embd, self.ffn_hidden
            )
            < 1
        ):
            raise ValueError("Positive architecture dimensions required")
        if self.n_embd % self.n_head or (self.n_embd // self.n_head) % 2:
            raise ValueError("RoPE requires an even head dimension")
        if not 1 <= self.max_seq_length <= 1024:
            raise ValueError("Supported sequence cap is 1024")
        for value in (self.embd_pdrop, self.resid_pdrop, self.attn_pdrop):
            if not 0 <= value < 1:
                raise ValueError("Dropout must lie in [0,1)")
        if self.rope_theta != 10000.0:
            raise ValueError("Registered native RoPE theta is 10000")
        if self.rms_norm_eps <= 0 or self.initializer_std <= 0:
            raise ValueError("RMS epsilon and initialization std must be positive")

    def to_dict(self):
        return asdict(self)


def rotary_position_embedding(q, k, start_position=0, theta=10000.0):
    batch, heads, length, dim = q.shape
    position = torch.arange(
        start_position, start_position + length, device=q.device, dtype=torch.float32
    ).unsqueeze(-1)
    div_term = torch.exp(
        torch.arange(0, dim, 2, device=q.device, dtype=torch.float32)
        * -(math.log(theta) / dim)
    )
    pos = position * div_term
    pos = torch.stack((torch.sin(pos), torch.cos(pos)), dim=-1).flatten(-2, -1)
    pos = pos.unsqueeze(0).unsqueeze(1).expand(batch, heads, -1, -1)
    cos = pos[..., 1::2].repeat_interleave(2, dim=-1).to(q.dtype)
    sin = pos[..., ::2].repeat_interleave(2, dim=-1).to(q.dtype)
    qa = torch.stack((-q[..., 1::2], q[..., ::2]), dim=-1).reshape(q.shape)
    ka = torch.stack((-k[..., 1::2], k[..., ::2]), dim=-1).reshape(k.shape)
    return q * cos + qa * sin, k * cos + ka * sin


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.key = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.query = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.value = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.attn_drop = nn.Dropout(config.attn_pdrop)
        self.resid_drop = nn.Dropout(config.resid_pdrop)
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.n_head = config.n_head
        self.rope_theta = config.rope_theta
        self.use_sdpa = config.use_sdpa
        self.k_cache, self.v_cache = None, None

    def reset_cache(self):
        self.k_cache, self.v_cache = None, None

    def forward(self, x, kv_cache=False, start_position=0):
        batch, length, width = x.shape
        k = (
            self.key(x)
            .view(batch, length, self.n_head, width // self.n_head)
            .transpose(1, 2)
        )
        q = (
            self.query(x)
            .view(batch, length, self.n_head, width // self.n_head)
            .transpose(1, 2)
        )
        v = (
            self.value(x)
            .view(batch, length, self.n_head, width // self.n_head)
            .transpose(1, 2)
        )
        q, k = rotary_position_embedding(q, k, start_position, self.rope_theta)
        if kv_cache:
            if self.training:
                raise ValueError("KV cache is inference-only")
            if start_position == 0:
                self.reset_cache()
            else:
                if length != 1 or self.k_cache is None or self.v_cache is None:
                    raise ValueError(
                        "Incremental decode requires one token and populated cache"
                    )
                if self.k_cache.shape[2] != start_position:
                    raise ValueError("Cache length does not match position")
                if self.k_cache.shape[0] != batch or self.k_cache.device != x.device:
                    raise ValueError("Cache batch/device mismatch; call reset_cache")
                k = torch.cat((self.k_cache, k), dim=2)
                v = torch.cat((self.v_cache, v), dim=2)
            self.k_cache, self.v_cache = k, v
        if self.use_sdpa and not kv_cache:
            y = F.scaled_dot_product_attention(
                q,
                k,
                v,
                is_causal=True,
                dropout_p=self.attn_drop.p if self.training else 0.0,
            )
            return self.resid_drop(
                self.proj(y.transpose(1, 2).contiguous().view(batch, length, width))
            )
        scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.shape[-1]))
        if length > 1:
            mask = torch.ones(
                (length, k.shape[2]), device=x.device, dtype=torch.bool
            ).triu(diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))
        weights = self.attn_drop(F.softmax(scores, dim=-1))
        y = weights @ v
        y = y.transpose(1, 2).contiguous().view(batch, length, width)
        return self.resid_drop(self.proj(y))


class RMSNorm(nn.Module):
    """FP32 RMS statistics; no centering, bias or fused/Flash dependency."""

    def __init__(self, width, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = float(eps)

    def forward(self, x):
        xf = x.float()
        y = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        return y.to(dtype=x.dtype) * self.weight.to(dtype=x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate = nn.Linear(config.n_embd, config.ffn_hidden, bias=False)
        self.up = nn.Linear(config.n_embd, config.ffn_hidden, bias=False)
        self.down = nn.Linear(config.ffn_hidden, config.n_embd, bias=False)
        self.drop = nn.Dropout(config.resid_pdrop)

    def forward(self, x):
        return self.drop(self.down(F.silu(self.gate(x)) * self.up(x)))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln1 = RMSNorm(config.n_embd, config.rms_norm_eps)
        self.ln2 = RMSNorm(config.n_embd, config.rms_norm_eps)
        self.attn = CausalSelfAttention(config)
        self.mlp = SwiGLU(config)

    def forward(self, x, kv_cache=False, start_position=0):
        x = x + self.attn(self.ln1(x), kv_cache, start_position)
        return x + self.mlp(self.ln2(x))


class SmilesGPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.drop = nn.Dropout(config.embd_pdrop)
        self.blocks = nn.Sequential(*[Block(config) for _ in range(config.n_layer)])
        self.ln_f = RMSNorm(config.n_embd, config.rms_norm_eps)
        self.head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight
        # named_parameters deduplicates the tied embedding: initialize it once.
        with torch.no_grad():
            for name, parameter in self.named_parameters():
                if parameter.ndim >= 2:
                    parameter.normal_(mean=0.0, std=config.initializer_std)
                else:
                    parameter.fill_(1.0)
        self.initialization_report = None

    def reset_cache(self):
        for block in self.blocks:
            block.attn.reset_cache()

    def train(self, mode=True):
        self.reset_cache()
        return super().train(mode)

    def forward(self, input_ids, kv_cache=False, current_idx=None):
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be a [batch,sequence] torch.long tensor")
        batch, length = input_ids.shape
        if batch < 1 or length < 1:
            raise ValueError("Empty batch or sequence")
        if kv_cache:
            if self.training:
                raise ValueError("KV cache cannot be used in training")
            if current_idx is None:
                self.reset_cache()
                start = 0
            else:
                if not isinstance(current_idx, int) or current_idx < 1 or length != 1:
                    raise ValueError(
                        "Incremental decode requires position>=1 and one token"
                    )
                start = current_idx
        else:
            if current_idx is not None:
                raise ValueError("current_idx is valid only with cache")
            start = 0
        if start + length > self.config.max_seq_length:
            raise ValueError("Sequence exceeds max_seq_length")
        x = self.drop(self.tok_emb(input_ids))
        for block in self.blocks:
            x = block(x, kv_cache, start)
        return self.head(self.ln_f(x))

    @torch.no_grad()
    def generate_tokens(
        self,
        prefix,
        max_total=None,
        eos_id=2,
        temperature=1.0,
        top_k=None,
        generator=None,
        use_cache=True,
    ):
        """Single-sample generation; report true EOS or cap, never insert EOS."""
        if max_total is None:
            max_total = self.config.max_seq_length
        if not 1 <= max_total <= self.config.max_seq_length:
            raise ValueError("Invalid max_total")
        if temperature < 0 or not 0 <= eos_id < self.config.vocab_size:
            raise ValueError("Invalid temperature or EOS ID")
        if top_k is not None and (not isinstance(top_k, int) or top_k < 1):
            raise ValueError("Invalid top_k")
        device = self.tok_emb.weight.device
        ids = torch.as_tensor(prefix, dtype=torch.long, device=device)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 1:
            raise ValueError("One nonempty prefix required")
        if ids.shape[1] > max_total or bool((ids == eos_id).any()):
            raise ValueError("Prefix exceeds cap or contains EOS")
        if bool((ids < 0).any()) or bool((ids >= self.config.vocab_size).any()):
            raise ValueError("Invalid prefix token")
        ids = ids.clone()
        prefix_length = ids.shape[1]
        previous_mode = self.training
        self.eval()
        self.reset_cache()
        reason = "token_limit"
        try:
            if ids.shape[1] < max_total:
                logits = self(ids, kv_cache=use_cache)
                while ids.shape[1] < max_total:
                    scores = logits[0, -1].float()
                    if temperature == 0:
                        token = int(torch.argmax(scores).item())
                    else:
                        scores = scores / temperature
                        if top_k is not None:
                            cutoff = torch.topk(
                                scores, min(top_k, scores.numel())
                            ).values[-1]
                            scores = scores.masked_fill(scores < cutoff, float("-inf"))
                        token = int(
                            torch.multinomial(
                                F.softmax(scores, dim=-1), 1, generator=generator
                            ).item()
                        )
                    ids = torch.cat(
                        (ids, torch.tensor([[token]], device=device, dtype=torch.long)),
                        dim=1,
                    )
                    if token == eos_id:
                        reason = "eos"
                        break
                    if ids.shape[1] == max_total:
                        break
                    logits = (
                        self(ids[:, -1:], kv_cache=True, current_idx=ids.shape[1] - 1)
                        if use_cache
                        else self(ids)
                    )
            return {
                "token_ids": ids[0].tolist(),
                "termination": reason,
                "prefix_length": prefix_length,
                "generated_tokens": ids.shape[1] - prefix_length,
            }
        finally:
            self.reset_cache()
            self.train(previous_mode)

    @torch.inference_mode()
    def generate_batch(
        self,
        prefix_ids: torch.Tensor | Sequence[Sequence[int]],
        max_new_tokens: int,
        eos_id: int = 2,
        pad_id: int = 0,
        temperature: float = 1.0,
        top_k: int | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Return equal-length prefixes plus continuations padded after EOS."""
        ids = torch.as_tensor(
            prefix_ids, device=self.tok_emb.weight.device, dtype=torch.long
        )
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        if (
            ids.ndim != 2
            or not ids.numel()
            or (ids == pad_id).any()
            or (ids == eos_id).any()
        ):
            raise ValueError("Expected nonempty unpadded live prefixes")
        batch, length = ids.shape
        if max_new_tokens < 0 or length + max_new_tokens > self.config.max_seq_length:
            raise ValueError("Invalid generation length")
        if temperature < 0 or (top_k is not None and top_k < 1):
            raise ValueError("Invalid sampling settings")
        out = ids.new_full((batch, length + max_new_tokens), pad_id)
        out[:, :length] = ids
        done = ids.new_zeros(batch, dtype=torch.bool)
        mode = self.training
        self.eval()
        try:
            for pos in range(length, out.size(1)):
                logits = self(
                    ids, kv_cache=True, current_idx=None if pos == length else pos - 1
                )
                scores = logits[:, -1].float()
                scores[:, pad_id] = -torch.inf
                if top_k is not None:
                    cutoff = scores.topk(min(top_k, scores.size(-1))).values[:, -1:]
                    scores.masked_fill_(scores < cutoff, -torch.inf)
                if temperature == 0:
                    token = scores.argmax(-1)
                else:
                    probs = (scores / temperature).softmax(-1)
                    token = torch.multinomial(probs, 1, generator=generator).squeeze(1)
                out[:, pos] = token.masked_fill(done, pad_id)
                done |= token == eos_id
                if done.all():
                    break
                ids = out[:, pos : pos + 1]
            return out
        finally:
            self.train(mode)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16):
        super().__init__()
        if rank < 1:
            raise ValueError("Positive rank required")
        self.base = base.requires_grad_(False)
        self.enabled: bool = True
        self.scale = alpha / rank
        self.lora_A = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.lora_B = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return self.base(x)
        return self.base(x) + self.scale * F.linear(
            F.linear(x, self.lora_A), self.lora_B
        )


def inject_lora(
    model: nn.Module,
    target_modules: Sequence[str] = (
        "query",
        "key",
        "value",
        "proj",
    ),
    rank: int = 8,
    alpha: float = 16,
) -> nn.Module:
    targets = [
        (parent, name, child)
        for parent in model.modules()
        for name, child in parent.named_children()
        if name in target_modules and isinstance(child, nn.Linear)
    ]
    if not targets or rank < 1:
        raise ValueError("Check LoRA targets and rank")
    model.requires_grad_(False)
    for parent, name, child in targets:
        setattr(parent, name, LoRALinear(child, rank, alpha))
    return model


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        k: v.detach().clone()
        for k, v in model.named_parameters()
        if k.endswith(("lora_A", "lora_B"))
    }


@torch.no_grad()
def load_lora_state_dict(model: nn.Module, state: Mapping[str, torch.Tensor]) -> None:
    expected = lora_state_dict(model)
    if (
        not expected
        or expected.keys() != state.keys()
        or any(state[k].shape != v.shape for k, v in expected.items())
    ):
        raise ValueError("LoRA keys or shapes mismatch")
    for name, param in model.named_parameters():
        if name in state:
            param.copy_(state[name])
