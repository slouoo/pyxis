"""Audited StereoLinkGPT mother-first data loading; no molecule reconstruction.

Packed files are readonly. Full payload hashes and source chemistry audit are
required upstream; this module rechecks completed/audit control bindings, file
sizes and packed-index structure before opening a split. Do not point it at an
active build. Each mother contributes one complete legal view in each epoch.
"""
import hashlib
import json
import math
import operator
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

PAD_ID, BOS_ID, EOS_ID, SEP_ID, UNK_ID = 0, 1, 2, 13, 11
MAX_SEQUENCE_TOKENS = 1024
VIEW_ROTATION_SEED = 20261009


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(value, name, minimum=None):
    _require(not isinstance(value, (bool, np.bool_)), name + " cannot be boolean")
    try:
        result = operator.index(value)
    except TypeError:
        raise ValueError(name + " must be an integer")
    result = int(result)
    if minimum is not None:
        _require(result >= minimum, name + " below minimum")
    return result


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha(value):
    return (isinstance(value, str) and len(value) == 64 and
            all(c in "0123456789abcdef" for c in value))


def _safe_file(root, relative):
    _require(isinstance(relative, str), "file path must be text")
    rel = Path(relative)
    _require(not rel.is_absolute() and ".." not in rel.parts, "unsafe relative file")
    path = root / rel
    _require(path.is_file() and not path.is_symlink(), "missing/nonregular file: " + relative)
    resolved = path.resolve()
    _require(root == resolved or root in resolved.parents, "file escapes data root")
    for parent in path.parents:
        if parent == root:
            break
        _require(not parent.is_symlink(), "symlink in data file path")
    return path


def _read(root, relative):
    with _safe_file(root, relative).open("rt", encoding="utf-8") as handle:
        result = json.load(handle)
    _require(isinstance(result, dict), "control document is not an object: " + relative)
    return result


def _counts(document, location):
    result = {}
    for key in ("mothers", "views", "tokens"):
        result[key] = _integer(document[key], location + "." + key, 1)
    _require(result["views"] >= result["mothers"], "fewer views than mothers")
    return result


def _ready_split(root, split):
    """Verify small control/hash gates; full binary SHA is an upstream gate."""
    completion = _read(root, "DATA_PREPARATION_COMPLETED.json")
    _require(completion.get("passed") is True and
             completion.get("ready_for_training_dataset") is True,
             "dataset preparation not ready")
    _require(completion.get("dataset_manifest") == "DATASET.json" and
             completion.get("raw_audit") == "reports/DATASET_RAW_AUDIT.json",
             "unexpected dataset/audit completion paths")
    data_path = _safe_file(root, "DATASET.json")
    audit_path = _safe_file(root, "reports/DATASET_RAW_AUDIT.json")
    data_sha, audit_sha = _sha(data_path), _sha(audit_path)
    _require(completion.get("dataset_manifest_sha256") == data_sha,
             "completion dataset manifest hash mismatch")
    _require(completion.get("raw_audit_sha256") == audit_sha,
             "completion raw audit hash mismatch")
    data = _read(root, "DATASET.json")
    audit = _read(root, "reports/DATASET_RAW_AUDIT.json")
    schema = _read(root, "BUILD_SCHEMA.json")
    build = _read(root, "BUILD_COMPLETED.json")
    vocab = _read(root, "VOCAB.json")
    _require(audit.get("passed") is True and audit.get("ready_for_training_dataset") is True,
             "independent raw dataset audit not ready")
    _require(build.get("passed") is True and build.get("dataset_sha256") == data_sha,
             "build completion manifest binding mismatch")
    _require(schema.get("mother_index_semantics") == "catalog_id" and
             schema.get("indices_may_be_noncontinuous") is True,
             "unsupported mother index semantics")
    expected_formats = {
        "tokens.u16": "little endian uint16 token IDs",
        "offsets.u64": "little endian uint64, token element offsets, Nviews+1, starts0",
        "mother_index.u32": "little endian uint32 catalog_id per view",
        "view_index.u8": "uint8, 0 canonical,1..3 augmented",
    }
    _require(schema.get("token_format") == expected_formats, "unsupported packed token layout")
    bindings = audit.get("bindings", {})
    for name in ("DATASET.json", "VOCAB.json", "BUILD_SCHEMA.json", "BUILD_COMPLETED.json"):
        expected = bindings.get(name)
        _require(_is_sha(expected) and _sha(_safe_file(root, name)) == expected,
                 "raw audit binding mismatch: " + name)
    tokens = vocab.get("tokens")
    _require(isinstance(tokens, list) and 14 <= len(tokens) < 65536,
             "invalid fixed vocabulary")
    _require(len(tokens) == len(set(tokens)) == data.get("vocab_size") == vocab.get("vocab_size"),
             "vocabulary size/duplicate mismatch")
    for token, tid in (("[PAD]", PAD_ID), ("[BOS]", BOS_ID), ("[EOS]", EOS_ID),
                       ("[SEP]", SEP_ID), ("[UNK]", UNK_ID)):
        _require(tokens[tid] == token, "special token ID changed: " + token)
    _require(data.get("vocab_sha256") == _sha(_safe_file(root, "VOCAB.json")),
             "dataset vocabulary hash mismatch")
    info = data["splits"][split]
    expected = _counts(info, "manifest." + split)
    _require(_counts(completion["splits"][split], "completion." + split) == expected,
             "completion split counts mismatch")
    _require(_counts(audit["dataset"][split], "audit." + split) == expected and
             audit["split_counts"][split] == expected["mothers"],
             "raw audit split counts mismatch")
    maximum = 4 if split == "train" else 1
    _require(expected["views"] <= maximum * expected["mothers"], "too many views per split")
    files = info.get("files")
    _require(isinstance(files, dict), "split file manifest missing")
    required = {"tokens.u16", "offsets.u64", "mother_index.u32", "view_index.u8", "mothers.jsonl.gz"}
    _require(required.issubset(files), "required packed/metadata file missing from manifest")
    split_dir = root / "dataset" / split
    _require(split_dir.is_dir() and not split_dir.is_symlink(), "missing split directory")
    present = {p.name for p in split_dir.iterdir() if p.is_file()}
    _require(present == set(files), "unexpected/missing split files")
    audited = audit["dataset"][split].get("files", [])
    audit_files = {}
    for record in audited:
        _require(isinstance(record, dict) and isinstance(record.get("path"), str),
                 "malformed audited file record")
        name = Path(record["path"]).name
        _require(record["path"] == "dataset/" + split + "/" + name and name not in audit_files,
                 "duplicate/unsafe audited split file")
        audit_files[name] = {"bytes": record.get("bytes"), "sha256": record.get("sha256")}
    # The actual raw auditor lists binary files + view shards here. It checks
    # mothers.jsonl.gz against the catalog separately, then binds DATASET.json.
    expected_audit_files = {name: record for name, record in files.items()
                            if name != "mothers.jsonl.gz"}
    _require(audit_files == expected_audit_files,
             "audit/manifest binary-view file binding mismatch")
    for name, record in files.items():
        _require(Path(name).name == name and name not in (".", ".."), "unsafe split filename")
        _require(isinstance(record, dict) and _is_sha(record.get("sha256")),
                 "invalid split file hash: " + name)
        size = _integer(record["bytes"], "file bytes", 1)
        _require(_safe_file(root, "dataset/" + split + "/" + name).stat().st_size == size,
                 "split file size mismatch: " + name)
    sizes = {
        "tokens.u16": 2 * expected["tokens"],
        "offsets.u64": 8 * (expected["views"] + 1),
        "mother_index.u32": 4 * expected["views"],
        "view_index.u8": expected["views"],
    }
    for name, size in sizes.items():
        _require(files[name]["bytes"] == size, "packed dtype/file-size mismatch: " + name)
    return expected, tokens, {"dataset_manifest_sha256": data_sha,
                              "raw_audit_sha256": audit_sha,
                              "binary_sha_validation": "upstream full-copy hash gate required"}


def _view_phases(catalog_ids, counts, seed):
    """Stable SplitMix64 integer hash, independent of rank/worker/shuffle RNG."""
    seed = _integer(seed, "view_seed", 0)
    _require(seed < (1 << 64), "view_seed exceeds uint64")
    values = np.asarray(catalog_ids, dtype=np.uint64) ^ np.uint64(seed)
    values = values + np.uint64(0x9E3779B97F4A7C15)
    values = (values ^ (values >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    values = (values ^ (values >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    values = values ^ (values >> np.uint64(31))
    return np.asarray(values % counts.astype(np.uint64), dtype=np.int64)


class MolecularViews(Dataset):
    """Dense mother positions map to noncontinuous catalog IDs and full views.

    ``set_epoch`` is shared with persistent DataLoader workers through a CPU
    shared-memory scalar. It must be called between fully exhausted iterators.
    Explicit ``(position, weight, epoch)`` keys are also accepted for replay.
    """
    def __init__(self, data_root, split, view_seed=VIEW_ROTATION_SEED):
        if split == "val":
            split = "validation"
        _require(split in ("train", "validation", "test"), "unknown dataset split")
        self.root = Path(data_root).resolve()
        self.split = split
        self.view_seed = _integer(view_seed, "view_seed", 0)
        self.counts, self.vocabulary, self.gate_bindings = _ready_split(self.root, split)
        self.vocab_size = len(self.vocabulary)
        self.split_dir = self.root / "dataset" / split
        self._tokens = self._offsets = self._mother_index = self._view_index = None
        self._epoch_shared = torch.zeros((), dtype=torch.int64).share_memory_()
        self._open_mmaps()
        try:
            nv, nt = self.counts["views"], self.counts["tokens"]
            _require(int(self._offsets[0]) == 0 and int(self._offsets[-1]) == nt,
                     "token offset endpoints mismatch")
            lengths = np.diff(self._offsets)
            _require(np.all(lengths >= 4) and np.all(lengths <= MAX_SEQUENCE_TOKENS),
                     "view length outside 4..1024; truncation forbidden")
            _require(np.all(self._mother_index > 0) and
                     np.all(self._mother_index[1:] >= self._mother_index[:-1]),
                     "catalog IDs must be positive, monotonic grouped IDs")
            starts = np.r_[np.int64(0), np.flatnonzero(self._mother_index[1:] !=
                                                     self._mother_index[:-1]) + 1]
            self.mother_starts = np.asarray(starts, dtype=np.int64)
            self.views_per_mother = np.diff(np.r_[starts, np.int64(nv)]).astype(np.int64)
            self.mother_ids = np.array(self._mother_index[starts], dtype=np.int64, copy=True)
            _require(len(starts) == self.counts["mothers"], "packed mother count mismatch")
            maximum = 4 if self.split == "train" else 1
            _require(np.all(self.views_per_mother >= 1) and np.all(self.views_per_mother <= maximum),
                     "packed mother view count outside policy")
            # Validate view indices per complete mother run, in bounded chunks.
            for begin in range(0, nv, 262144):
                end = min(nv, begin + 262144)
                row_numbers = np.arange(begin, end, dtype=np.int64)
                mothers = np.searchsorted(starts, row_numbers, side="right") - 1
                expected = row_numbers - starts[mothers]
                _require(np.array_equal(self._view_index[begin:end], expected),
                         "canonical/augmented view indices malformed")
            self.view_phases = (_view_phases(self.mother_ids, self.views_per_mother, self.view_seed)
                                if self.split == "train" else np.zeros(len(starts), dtype=np.int64))
            _require(self._tokens.flags.writeable is False and self._offsets.flags.writeable is False,
                     "training mmap must be readonly")
        except BaseException:
            self.close()
            raise

    def _open_mmaps(self):
        if self._tokens is not None:
            return
        self._tokens = np.memmap(self.split_dir / "tokens.u16", dtype="<u2", mode="r",
                                 shape=(self.counts["tokens"],))
        self._offsets = np.memmap(self.split_dir / "offsets.u64", dtype="<u8", mode="r",
                                  shape=(self.counts["views"] + 1,))
        self._mother_index = np.memmap(self.split_dir / "mother_index.u32", dtype="<u4", mode="r",
                                      shape=(self.counts["views"],))
        self._view_index = np.memmap(self.split_dir / "view_index.u8", dtype="u1", mode="r",
                                    shape=(self.counts["views"],))

    def close(self):
        for name in ("_tokens", "_offsets", "_mother_index", "_view_index"):
            mapped = getattr(self, name, None)
            if mapped is not None:
                try:
                    mapped._mmap.close()
                finally:
                    setattr(self, name, None)

    def __getstate__(self):
        state = self.__dict__.copy()
        for name in ("_tokens", "_offsets", "_mother_index", "_view_index"):
            state[name] = None
        return state

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __len__(self):
        return self.counts["mothers"]

    @property
    def epoch(self):
        return int(self._epoch_shared.item())

    def set_epoch(self, epoch):
        self._epoch_shared.fill_(_integer(epoch, "epoch", 0))

    def _row(self, position, epoch=None):
        position = _integer(position, "mother position", 0)
        _require(position < len(self), "mother position outside split")
        epoch = self.epoch if epoch is None else _integer(epoch, "epoch", 0)
        choice = ((int(self.view_phases[position]) + epoch) % int(self.views_per_mother[position])
                  if self.split == "train" else 0)
        return int(self.mother_starts[position]) + choice

    def __getitem__(self, key):
        if isinstance(key, tuple):
            _require(len(key) in (2, 3), "index tuple requires (mother_position, weight[, epoch])")
            position, weight = key[:2]
            epoch = key[2] if len(key) == 3 else None
        else:
            position, weight, epoch = key, 1.0, None
        weight = float(weight)
        _require(math.isfinite(weight) and weight in (0.0, 1.0), "sample weight must be 0 or 1")
        row = self._row(position, epoch)
        self._open_mmaps()
        begin, end = int(self._offsets[row]), int(self._offsets[row + 1])
        ids = np.array(self._tokens[begin:end], dtype=np.int64, copy=True)
        _require(4 <= len(ids) <= MAX_SEQUENCE_TOKENS, "complete token tuple outside limits")
        _require(ids[0] == BOS_ID and ids[-1] == EOS_ID and ids[-2] == SEP_ID,
                 "complete BOS..SEP/EOS view required")
        _require(np.all(ids >= 0) and np.all(ids < self.vocab_size), "token ID outside vocabulary")
        _require(np.count_nonzero(ids == BOS_ID) == 1 and np.count_nonzero(ids == EOS_ID) == 1,
                 "duplicate BOS/EOS in complete view")
        _require(not np.any(ids == PAD_ID) and not np.any(ids == UNK_ID), "source PAD/UNK forbidden")
        return {"ids": torch.from_numpy(ids), "weight": weight,
                "mother_id": int(self._mother_index[row]), "row": row}

    def training_order(self, seed, epoch, bucket_size=4096):
        """One global dense-mother permutation with local stable length buckets."""
        seed, epoch = _integer(seed, "shuffle seed", 0), _integer(epoch, "epoch", 0)
        bucket_size = _integer(bucket_size, "bucket size", 1)
        _require(seed < (1 << 64), "shuffle seed exceeds uint64")
        self.set_epoch(epoch)
        self._open_mmaps()
        rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
        order = rng.permutation(len(self))
        if self.split == "train":
            choices = (self.view_phases + epoch) % self.views_per_mother
        else:
            choices = np.zeros(len(self), dtype=np.int64)
        selected_rows = self.mother_starts + choices
        lengths = self._offsets[selected_rows + 1] - self._offsets[selected_rows]
        for begin in range(0, len(order), bucket_size):
            block = order[begin:begin + bucket_size]
            order[begin:begin + bucket_size] = block[np.argsort(lengths[block], kind="stable")]
        return np.asarray(order, dtype=np.int64)


def make_microbatches(order, micro, accum, world, rank, epoch=None):
    """Yield ``accum`` synchronized microbatches per full optimizer update.

    Every real mother is used exactly once. The final global update is padded
    using a valid input mother with weight0; no mother is dropped or overweighted.
    All ranks must pass the same global order/micro/accum/world/epoch. If epoch is
    supplied, index tuples pin the legal view even in persistent worker prefetch.
    """
    micro = _integer(micro, "micro", 1)
    accum = _integer(accum, "accum", 1)
    world = _integer(world, "world", 1)
    rank = _integer(rank, "rank", 0)
    _require(rank < world, "rank outside world")
    if epoch is not None:
        epoch = _integer(epoch, "epoch", 0)
    order = np.asarray(order)
    _require(order.ndim == 1 and np.issubdtype(order.dtype, np.integer) and len(order) > 0,
             "order must be a nonempty integer mother-position vector")
    _require(np.all(order >= 0) and len(np.unique(order)) == len(order),
             "order cannot repeat or contain negative real mother positions")
    order = order.astype(np.int64, copy=False)
    per_update = micro * accum * world
    fallback = int(order[0])
    for start in range(0, len(order), per_update):
        for micro_step in range(accum):
            begin = start + (micro_step * world + rank) * micro
            batch = []
            for position in range(begin, begin + micro):
                index, weight = ((int(order[position]), 1.0) if position < len(order)
                                 else (fallback, 0.0))
                batch.append((index, weight) if epoch is None else (index, weight, epoch))
            yield batch


def collate(batch):
    """Shift once, preserve all connections/stereo and ignore trailing PAD loss."""
    _require(isinstance(batch, (list, tuple)) and len(batch) > 0, "empty collate batch")
    lengths = []
    for item in batch:
        ids = item["ids"]
        _require(isinstance(ids, torch.Tensor) and ids.dtype == torch.long and ids.ndim == 1,
                 "complete ids must be 1D torch.long")
        _require(4 <= ids.numel() <= MAX_SEQUENCE_TOKENS, "sequence clipping/packing forbidden")
        _require(int(ids[0]) == BOS_ID and int(ids[-1]) == EOS_ID and int(ids[-2]) == SEP_ID,
                 "collate requires complete BOS..SEP/EOS")
        _require(not bool(torch.any(ids == PAD_ID)) and not bool(torch.any(ids == UNK_ID)),
                 "source PAD/UNK forbidden")
        _require(float(item["weight"]) in (0.0, 1.0), "invalid collate weight")
        lengths.append(ids.numel() - 1)
    maximum = max(lengths)
    inputs = torch.full((len(batch), maximum), PAD_ID, dtype=torch.long)
    targets = torch.full((len(batch), maximum), -100, dtype=torch.long)
    for index, item in enumerate(batch):
        length = lengths[index]
        inputs[index, :length] = item["ids"][:-1]
        targets[index, :length] = item["ids"][1:]
    return {"input_ids": inputs, "targets": targets,
            "weights": torch.tensor([float(item["weight"]) for item in batch], dtype=torch.float32),
            "mother_ids": torch.tensor([int(item["mother_id"]) for item in batch], dtype=torch.long),
            "rows": torch.tensor([int(item["row"]) for item in batch], dtype=torch.long),
            "lengths": torch.tensor(lengths, dtype=torch.long)}
