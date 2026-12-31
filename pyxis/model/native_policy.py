"""StereoLinkGPT native policy adapter. Frozen sources are loaded read-only.

Versions count target adaptation updates (native starts at zero). No legacy
FRAGPT adapter or tokenizer is compatible. Importing this module does not read a
checkpoint; loading a policy always requires explicit checkpoint and hash.
"""
import contextlib
import dataclasses
import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from pyxis.config import SERVER_NATIVE_MODEL_SRC as NATIVE_SOURCE
from . import stereolinkgpt as _frozen
NATIVE_SOURCE_SHA256 = "3dcf14a6af1a083d355d9573cc2df2fecf00992693fb80150ae5f669e876b6de"


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


NativeConfig = _frozen.NativeConfig


class NativeTokenizer:
    def __init__(self, vocab_path, vocab_sha256=None):
        from pyxis.codec import brics_codec as codec
        self.path = str(Path(vocab_path).resolve())
        self.sha256 = sha256_file(self.path)
        if vocab_sha256 is not None and self.sha256 != vocab_sha256:
            raise ValueError("Native vocabulary hash mismatch")
        value = json.loads(Path(self.path).read_text())
        self.tokens = list(value["tokens"])
        if len(self.tokens) != 700 or len(set(self.tokens)) != len(self.tokens):
            raise ValueError("Require the exact native 700-token inventory")
        self.token_to_id = {token: i for i, token in enumerate(self.tokens)}
        self.bos_token, self.eos_token, self.sep_token, self.pad_token = "[BOS]", "[EOS]", "[SEP]", "[PAD]"
        for name in ("bos", "eos", "sep", "pad"):
            setattr(self, name + "_token_id", self.token_to_id[getattr(self, name + "_token")])
        if (self.bos_token_id, self.eos_token_id, self.sep_token_id, self.pad_token_id) != (1, 2, 13, 0):
            raise ValueError("Native boundary IDs changed")
        self.vocab_size = len(self.tokens)
        self.codec = codec

    def tokenize(self, sentence):
        return self.codec.tokenize(sentence, self.token_to_id)

    def convert_tokens_to_ids(self, tokens):
        if isinstance(tokens, str):
            return self.token_to_id[tokens]
        return [self.token_to_id[token] for token in tokens]

    def convert_ids_to_tokens(self, ids):
        if isinstance(ids, int):
            if not 0 <= ids < self.vocab_size:
                raise ValueError("Native token ID outside vocabulary")
            return self.tokens[ids]
        values = ids.detach().cpu().tolist() if torch.is_tensor(ids) else list(ids)
        if any(type(i) is not int or not 0 <= i < self.vocab_size for i in values):
            raise ValueError("Native token ID outside vocabulary")
        return [self.tokens[i] for i in values]

    def encode(self, sentence):
        return self.convert_tokens_to_ids(self.tokenize(sentence))

    def decode(self, ids):
        return self.codec.untokenize(self.convert_ids_to_tokens(ids))


class LoRALinear(nn.Module):
    def __init__(self, base, rank=8, alpha=16):
        super().__init__()
        if not isinstance(base, nn.Linear) or type(rank) is not int or rank != 8 or alpha != 16:
            raise ValueError("Registered native adapter is attention LoRA8/16")
        self.base, self.scale, self.enabled = base, alpha / rank, True
        self.a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=base.weight.dtype))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        value = self.base(x)
        return value + F.linear(F.linear(x, self.a), self.b) * self.scale if self.enabled else value


class NativeModel(_frozen.NativeGPT):
    """Legacy MCTS-compatible facade; state_dict names retain native names."""
    def logits(self, input_ids, kv_cache=False, current_idx=None):
        return super().forward(input_ids, kv_cache=kv_cache, current_idx=current_idx)

    def forward(self, input_ids, tokenizer=None, kv_cache=False, current_idx=None):
        return self.logits(input_ids, kv_cache=kv_cache, current_idx=current_idx), None, None

    @torch.no_grad()
    def generate(self, idx, tokenizer, max_new_tokens=1024, temperature=1.0,
                 top_k=None, stream=False, rp=1.0, kv_cache=True, is_simulation=False):
        if self.training:
            raise ValueError("MCTS generation requires eval/dropout-off")
        if idx.ndim != 2 or idx.shape[0] != 1 or idx.dtype != torch.long:
            raise ValueError("Generation requires one long tensor prefix")
        cap = min(max_new_tokens, self.config.max_seq_length)
        if type(cap) is not int or cap < 1 or idx.shape[1] > cap:
            raise ValueError("Invalid total sequence cap")
        if tokenizer.eos_token_id in idx[0].tolist():
            raise ValueError("Cannot generate from a terminal prefix")
        if temperature < 0 or rp != 1.0 or top_k is not None:
            raise ValueError("D3 retains temperature0/1, no top-k or repetition change")
        if temperature not in (0.0, 1.0):
            raise ValueError("D3 generation temperature changed")
        prefix_length = idx.shape[1]
        seq = idx.clone()
        self.reset_cache()
        try:
            if seq.shape[1] < cap:
                logits = self.logits(seq, kv_cache=kv_cache)
                while seq.shape[1] < cap:
                    scores = logits[0, -1].float()
                    token = int(torch.argmax(scores)) if temperature == 0 else int(torch.multinomial(F.softmax(scores, dim=-1), 1))
                    seq = torch.cat((seq, torch.tensor([[token]], dtype=torch.long, device=seq.device)), dim=1)
                    terminal = token == tokenizer.eos_token_id
                    boundary = token == tokenizer.sep_token_id
                    if stream:
                        yield seq[:, prefix_length:]
                    if terminal or (boundary and not is_simulation) or seq.shape[1] >= cap:
                        break
                    logits = self.logits(seq[:, -1:], kv_cache=True, current_idx=seq.shape[1] - 1) if kv_cache else self.logits(seq)
            if not stream:
                yield seq[:, prefix_length:]
        finally:
            self.reset_cache()


@dataclasses.dataclass
class Trajectory:
    tokens: list
    prefix_length: int
    fragment_spans: list
    old_logprobs: list
    reference_logprobs: list
    sentence: str
    smiles: str | None
    termination: str
    policy_version: int
    source: str = "direct_policy"

    def to_dict(self):
        return dataclasses.asdict(self)


class NativePolicy:
    def __init__(self, base_checkpoint, base_sha256, vocab_path, vocab_sha256=None,
                 device="cpu", rank=8, alpha=16, adapters=True, source_model_path=None):
        if not base_checkpoint or not base_sha256:
            raise ValueError("Explicit native base path and SHA are mandatory")
        self.device = torch.device(device)
        self.checkpoint = str(Path(base_checkpoint).resolve())
        source = NATIVE_SOURCE.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(source).hexdigest() != NATIVE_SOURCE_SHA256:
            raise ValueError("Frozen native architecture changed")
        self.checkpoint_sha256 = sha256_file(self.checkpoint)
        if self.checkpoint_sha256 != base_sha256:
            raise ValueError("Native base checkpoint hash mismatch")
        if source_model_path is not None and Path(source_model_path).resolve() != NATIVE_SOURCE.resolve():
            raise ValueError("Only registered frozen native architecture is supported")
        self.tokenizer = NativeTokenizer(vocab_path, vocab_sha256)
        self.model = NativeModel(NativeConfig(vocab_size=self.tokenizer.vocab_size))
        state = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        if not isinstance(state, dict) or "state_dict" in state or "adapter" in state:
            raise ValueError("Require exported native base state_dict, not trainer/adapter checkpoint")
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).float().eval()
        self.base_parameter_count = sum(p.numel() for p in self.model.parameters())
        if self.base_parameter_count != 38906368:
            raise ValueError("Native base parameter count mismatch")
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.rank, self.alpha = rank, alpha
        if (rank, alpha) != (8, 16):
            raise ValueError("D3 LoRA rank/alpha changed")
        if adapters:
            for block in self.model.blocks:
                for name in ("query", "key", "value", "proj"):
                    setattr(block.attn, name, LoRALinear(getattr(block.attn, name), rank, alpha))
        self.version = 0

    def trainable_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    @contextlib.contextmanager
    def reference(self):
        layers = [m for m in self.model.modules() if isinstance(m, LoRALinear)]
        prior = [m.enabled for m in layers]
        try:
            for layer in layers:
                layer.enabled = False
            yield
        finally:
            for layer, value in zip(layers, prior):
                layer.enabled = value

    def logprobs(self, tokens, prefix_length=1):
        if type(prefix_length) is not int or not 1 <= prefix_length < len(tokens):
            raise ValueError("Nonempty prompt and action suffix required")
        if self.model.training:
            raise ValueError("Policy logits require dropout off")
        x = torch.tensor([tokens], dtype=torch.long, device=self.device)
        logits = self.model.logits(x[:, :-1], kv_cache=False)
        logp = F.log_softmax(logits.float(), dim=-1)
        chosen = logp.gather(-1, x[:, 1:].unsqueeze(-1)).squeeze(-1)[0]
        return chosen[prefix_length - 1:]

    def validate_prefix(self, prefix):
        if not prefix or prefix[0] != self.tokenizer.bos_token_id or any(type(t) is not int or not 0 <= t < 700 for t in prefix):
            raise ValueError("Valid native BOS prefix required")
        if self.tokenizer.eos_token_id in prefix:
            raise ValueError("Prefix contains EOS")
        if len(prefix) > 1:
            if prefix[-1] != self.tokenizer.sep_token_id:
                raise ValueError("Prefix must end at genuine SEP")
            self.tokenizer.codec.partial(self.tokenizer.decode(prefix))

    @torch.no_grad()
    def sample(self, max_tokens=256, max_fragments=10, prefix=None):
        if type(max_tokens) is not int or type(max_fragments) is not int or min(max_tokens, max_fragments) < 1:
            raise ValueError("Positive action token/fragment limits required")
        prefix = list(prefix) if prefix is not None else [self.tokenizer.bos_token_id]
        self.validate_prefix(prefix)
        remaining_fragments = max_fragments - prefix.count(self.tokenizer.sep_token_id)
        if remaining_fragments < 1 or len(prefix) >= self.model.config.max_seq_length:
            raise ValueError("Prefix exhausts registered budget")
        seq = torch.tensor([prefix], dtype=torch.long, device=self.device)
        spans, sampled_logp, span_start = [], [], len(prefix)
        reason = "token_limit"
        self.model.eval()
        self.model.reset_cache()
        try:
            for step in range(min(max_tokens, self.model.config.max_seq_length - len(prefix))):
                logits = self.model.logits(seq, kv_cache=True) if step == 0 else self.model.logits(seq[:, -1:], kv_cache=True, current_idx=seq.shape[1] - 1)
                logp = F.log_softmax(logits[0, -1].float(), dim=-1)
                token = int(torch.multinomial(logp.exp(), 1))
                sampled_logp.append(float(logp[token]))
                seq = torch.cat((seq, torch.tensor([[token]], device=self.device)), dim=1)
                if token in (self.tokenizer.sep_token_id, self.tokenizer.eos_token_id):
                    spans.append([span_start, seq.shape[1]])
                    span_start = seq.shape[1]
                    if token == self.tokenizer.eos_token_id:
                        reason = "eos"
                        break
                    if len(spans) >= remaining_fragments:
                        reason = "fragment_limit"
                        break
        finally:
            self.model.reset_cache()
        if span_start < seq.shape[1]:
            spans.append([span_start, seq.shape[1]])
        tokens = seq[0].tolist()
        sentence = self.tokenizer.decode(tokens)
        smiles = None
        if reason == "eos":
            try:
                smiles = self.tokenizer.codec.full(sentence)[1]
            except self.tokenizer.codec.QualityError:
                pass
        with self.reference():
            ref = self.logprobs(tokens, len(prefix)).cpu().tolist()
        return Trajectory(tokens, len(prefix), spans, sampled_logp, ref, sentence, smiles, reason, self.version)

    def save_adapter(self, path):
        path = Path(path)
        if path.exists():
            raise FileExistsError(path)
        state = {n: p.detach().cpu() for n, p in self.model.named_parameters() if p.requires_grad}
        torch.save({"adapter": state, "rank": self.rank, "alpha": self.alpha,
                    "base_checkpoint_sha256": self.checkpoint_sha256,
                    "vocabulary_sha256": self.tokenizer.sha256,
                    "model_family": "StereoLinkGPT-native-v1", "policy_version": self.version}, path)

    def load_adapter(self, path):
        data = torch.load(path, map_location=self.device, weights_only=True)
        if (data.get("base_checkpoint_sha256") != self.checkpoint_sha256 or
                data.get("vocabulary_sha256") != self.tokenizer.sha256 or
                data.get("model_family") != "StereoLinkGPT-native-v1" or
                data.get("rank") != self.rank or data.get("alpha") != self.alpha):
            raise ValueError("Native adapter source/config mismatch")
        names = {n for n, p in self.model.named_parameters() if p.requires_grad}
        if set(data["adapter"]) != names or type(data.get("policy_version")) is not int or data["policy_version"] < 0:
            raise ValueError("Adapter tensor inventory/version mismatch")
        params = dict(self.model.named_parameters())
        for n, value in data["adapter"].items():
            if value.shape != params[n].shape or value.dtype != torch.float32 or not bool(torch.isfinite(value).all()):
                raise ValueError("Invalid native adapter tensor")
        self.model.load_state_dict(data["adapter"], strict=False)
        self.version = data["policy_version"]
