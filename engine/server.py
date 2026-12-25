"""Nuemac: a local LLM server for memory-tight Apple Silicon Macs, with continuous batching.

The engine (this file) is model-agnostic: chunked prefill that computes logits
for the last position only, pipelined decode, multi-turn cache reuse (snapshot
at the end of each prompt), and llama-server + OpenAI compatible HTTP APIs.
A model family (engine/families/<name>/) supplies the model-specific parts:
loading and patching, the KV-cache layout and kernels, stop tokens and the
output parser. Requests run concurrently: they join and leave one decode batch between steps (Engine).

API: /health, /completion (llama-server style, with "timings"), /v1/models and
/v1/chat/completions (streaming, reasoning_content, tool calls, images when the build has a vision tower).
"""
import argparse
import base64
import hashlib
import hmac
import json
import logging
import os
import queue
import sys
import threading
import time
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# MLX ends a Metal command buffer after 40 ops (or 40 MB of bound arrays) on M4 / M4 Pro. A decode step is thousands of
# small kernels, so the default commits dozens of buffers per token. 200 ops measured best on an M4 Pro: decode +2%,
# 4 requests at once +5%; 1000 ops was 4% slower. The MB cap stays at MLX's default: it also bounds how much temporary
# memory one buffer holds, and lifting it made prompt reading slower and ran a 16 GB Mac out of GPU memory.
# Set before MLX initializes the device; an explicit environment value still wins.
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "200")

import mlx.core as mx  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402

from families import ContextFull, for_model  # noqa: E402
from nuekernels.sample import Sampler, available as sample_kernel_ok, sample_step  # noqa: E402
from kv_peer_sync import PeerKVClient, compute_crc32_file, parse_slab_key
from prefix_cache import PrefixCache
from spec_policy import MarginalSpecController
from startup_parity import check_or_record_parity, hardware_signature, verify_wired_limit  # noqa: E402

PROFILE = os.environ.get("NUEMAC_PROFILE") == "1"

__version__ = "0.8.0"
log = logging.getLogger("nuemac")


def _tight_memory(limit, mem):
    """True on 16-24 GiB Macs (or any Mac with a GPU limit below 20 GiB). Raising iogpu.wired_limit_mb >= 20 GiB
    on a 24 GiB Mac is meant to add OOM headroom, not trigger +2.5 GiB of aggressive prefill/cache/vision
    allocations (1024-token chunks, 512 MB MLX cache pool, resident bf16 vision tower) that consume it back."""
    return limit < 20 * 2**30 or (mem > 0 and mem <= 24 * 2**30)

BANDS = (4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576)


def band_for(n, ctx):
    """The cache length a sequence gets: the first band holding n keys, capped at ctx (few distinct shapes, so the
    compiled decode step compiles a handful of times)."""
    for b in BANDS:
        if n <= b:
            return min(b, ctx)
    return ctx


class Request:
    """One generation: filled by an HTTP thread, run by the engine thread, read back through `events`."""

    def __init__(self, ids, max_tokens, sampler, ignore_eos=False, cache_prompt=True, on_token=None, images=None):
        self.ids, self.max_tokens, self.sampler = list(ids), max_tokens, sampler
        self.ignore_eos, self.cache_prompt, self.on_token = ignore_eos, cache_prompt, on_token
        self.images = images or {}       # image id (negative token stand-in) -> PromptImage
        self.events = queue.Queue()      # ("done", out, stats) or ("error", exc)
        self.cancelled = False
        # engine-side state
        self.cache = None
        self.tokens = []                 # tokens whose K/V are in self.cache
        self.snap = None                 # (n_tokens, family state) at the end of the prompt
        self.todo = []                   # prompt tokens still to prefill
        self.reused = 0
        self.y = None                    # next token to emit (lazy)
        self.out = []
        self.max_len = 0
        self.want = 0                    # prompt + max_tokens: the most keys this reply can need
        self.paused = False              # waiting for memory to grow its cache
        self.t1 = 0.0
        self.t_prompt = 0.0
        self.drafter = None              # CopyDrafter, MTP drafter, or DFlash2 stats
        self.draft_kv = None             # per-request DFlash2 sliding context cache (<= 2048 tokens)
        self._cap_buf = None             # transient tail hidden capture during prefill (<= 2048 tokens)
        self._shared_pid = None          # (key_hash, shared_len) when sharing zero-copy prefix K/V in DecodeBatch

    def cancel(self):
        self.cancelled = True


class PromptImage:
    """One image in a prompt. Its image tokens are written in the request's ids as one negative stand-in id (made from
    the image's bytes and its place among the prompt's images), so prompt reuse can only match the same image at the
    same place; prefill swaps the stand-ins for the image token and its embeddings for the image's features."""

    def __init__(self, pixels, grid, start):
        self.pixels, self.grid, self.start = pixels, grid, start
        self.count = grid[1] * grid[2]
        self.feats = None


def image_stand_in(digest, k):
    return -1 - (int(digest[:15], 16) ^ (k * 0x9E3779B1)) % (1 << 60)


class CopyDrafter:
    """Drafts from the context: when the reply is repeating an earlier stretch of the prompt or reply (a rewritten
    file, an edit, quoted code), propose the tokens that followed that stretch. The lookup uses only tokens already
    known, so a step that finds nothing costs no GPU sync; a draft is checked in one forward pass.
    - Candidates: up to CANDS earlier positions of the last NGRAM tokens; the one with the longest run of equal tokens
      before it wins, and drafting needs at least MIN_RUN equal tokens (verbatim copying, not a common phrase).
    - The pending next token is checked along with the draft (the draft starts with the token after it)."""

    NGRAM = 4
    CANDS = 8
    MIN_RUN = 12              # equal tokens before the match point needed to draft (8 cost code 5%: common lines)
    MIN, START, MAX = 3, 4, 15
    COOLDOWN = 8              # normal tokens after a draft whose first token missed
    SCAN = 64                 # how far back a candidate's run is compared

    def __init__(self):
        self.seq = []
        self.index = {}       # n-gram -> recent positions just past it, newest last
        self.k = self.START
        self.wait = 0
        self.stats = [0, 0, 0]   # checks, drafted, accepted
        self.secs = [0.0, 0.0, 0.0, 0]   # switch out of the compiled decoder, check pass, re-run, re-runs

    def extend(self, toks):
        n, seq, idx = self.NGRAM, self.seq, self.index
        for t in toks:
            seq.append(t)
            if len(seq) > n:
                key = tuple(seq[-n - 1:-1])
                lst = idx.get(key)
                if lst is None:
                    idx[key] = [len(seq) - 1]
                else:
                    lst.append(len(seq) - 1)
                    if len(lst) > self.CANDS:
                        del lst[0]

    def _run(self, p):
        """Equal tokens immediately before position p and before the end of seq."""
        seq, n, i = self.seq, len(self.seq), 0
        while i < self.SCAN and p - 1 - i >= 0 and seq[p - 1 - i] == seq[n - 1 - i] and p - 1 - i < n - 1 - i:
            i += 1
        return i

    def propose(self, limit):
        """Draft for the tokens after the pending one: [guess of the pending token's successor, ...]."""
        if self.wait > 0:
            self.wait -= 1
            return []
        if len(self.seq) < self.MIN_RUN:
            return []
        cands = self.index.get(tuple(self.seq[-self.NGRAM:]))
        if not cands:
            return []
        best, run = None, 0
        for p in cands:
            if p >= len(self.seq):
                continue
            r = self._run(p)
            if r > run:
                best, run = p, r
        if best is None or run < self.MIN_RUN:
            return []
        k = min(self.k, limit)
        d = self.seq[best + 1:best + 1 + k]      # seq[best] is the guess for the pending token, checked as is
        if any(t < 0 for t in d):                # never draft into an image's stand-in tokens
            d = d[:next(i for i, t in enumerate(d) if t < 0)]
        return d if len(d) >= 2 and self.seq[best] >= 0 else []

    def update(self, drafted, accepted):
        self.stats[0] += 1
        self.stats[1] += drafted
        self.stats[2] += accepted
        if accepted == drafted:
            self.k = min(self.MAX, self.k * 2 + 1)
        else:
            self.k = max(self.MIN, accepted + 2)
            if accepted == 0:
                self.wait = self.COOLDOWN


class Engine:
    """Continuous batching: requests join and leave a running decode batch between steps.
    - Each sequence has its own caches; a batched step runs the projections, experts and head for all rows at once
      and each row's attention against its own cache (family.batch_cache). One sequence alone uses the compiled
      decode step.
    - Prompts prefill in chunks between decode steps, taking turns so decoding users keep getting tokens.
    - Admission: at most `slots` sequences, and their caches must fit the memory budget. A cache starts at prompt +
      min(max_tokens, reply_reserve) (in BANDS) and grows a band at a time while the reply runs on, so a request
      without a max_tokens (no cap: up to the context) doesn't hold memory other users could start with. Finished sequences' caches stay for prompt reuse while memory allows (`keep`)."""

    def __init__(self, model_path, ctx, prefill_chunk, options=None):
        options = options or {}
        info = mx.device_info()
        self.limit = int(info["max_recommended_working_set_size"])
        mem = int(info.get("memory_size", 0)) or self.limit
        small = _tight_memory(self.limit, mem)
        self.small = small
        self._eager_clear_cache = small or (os.environ.get("NUEMAC_EAGER_CLEAR_CACHE", "0") == "1")
        mx.set_wired_limit(self.limit)
        # Freed buffers MLX keeps for reuse stay in memory (wired) and aren't in the peak figures. On 16-24 GB Macs
        # 512 MB of them squeezed macOS into swap or pushed tight wired limits over OOM; 128 MB keeps the reuse that matters.
        mx.set_cache_limit((128 if small else 512) * 2**20)
        self.family = for_model(model_path)
        self.fitq2_info = None
        if os.path.isfile(os.path.join(model_path, "fitq_manifest.json")):
            from fitq2_loader import FITQ2Checkpoint
            from nuekernels import fitq2 as fitq2_kernels

            verify_hashes = os.environ.get("NUEMAC_FITQ2_VERIFY_HASHES", "1").strip().lower() not in ("0", "false", "off")
            fq = FITQ2Checkpoint(model_path, verify_hashes=verify_hashes)
            self.fitq2_info = fq.summary_info()
            log.info(
                "FITQ 2.0 Container v%d verified: snapshot=%s shards=%d tensors=%d a8_block=%s weights_sha256=%s metal=%s",
                self.fitq2_info["version"],
                self.fitq2_info["snapshot"],
                self.fitq2_info["shards"],
                self.fitq2_info["tensors"],
                self.fitq2_info["a8_block_size"],
                self.fitq2_info["weights_sha256"][:12],
                "on" if fitq2_kernels.metal_enabled() else "off",
            )
            options = dict(options, fitq2_checkpoint=fq)
        # While a prompt is read, a family may keep a bigger pool of freed buffers between chunks instead of clearing
        # it after each one: on Qwen4-35B-A3B (64 GB Studio) re-allocating each chunk's workspaces cost ~40% of the
        # prompt time. Only with a GPU limit of 20 GiB or more; the pool is counted in the memory plan below.
        pool = float(options.get("prefill_pool_gb", -1))
        if pool < 0:
            pool = 0.0 if small else float(getattr(self.family, "PREFILL_POOL_GB", 0.0))
        self.prefill_pool = int(pool * 2**30)
        log.info("nuemac %s, family %s", __version__, self.family.NAME)
        self.model_path = model_path
        draft = "off" if os.environ.get("NUEMAC_NO_DRAFT") else options.get("draft", "auto")
        options = dict(options, draft=draft, mtp=draft in ("auto", "mtp") and hasattr(self.family, "mtp_drafter"))
        self.model, self.tok = self.family.load(model_path, options)
        self.decoder = None
        if options.get("compiled_decode", True) and hasattr(self.family, "make_decoder"):
            self.decoder = self.family.make_decoder(self.model, options)
        self.dec_seq = None              # the sequence the compiled decoder holds
        self.ctx = ctx
        # While other sequences decode: they wait ~one chunk between tokens. 256 was sized for 16-24 GB Macs;
        # on 32+ GB Macs, MoE models (like Qwen4-35B-A3B) saturate all experts at 256 tokens and pay 4-8x extra
        # weight reads unless chunk >= 1024. Explicit --prefill-chunk N or NUEMAC_PREFILL_CHUNK overrides.
        if prefill_chunk <= 0:
            env_chunk = int(os.environ.get("NUEMAC_PREFILL_CHUNK", "0") or 0)
            if env_chunk > 0:
                self.chunk = env_chunk
            else:
                self.chunk = 256 if small else int(getattr(self.family, "PREFILL_CHUNK", 1024))
        else:
            self.chunk = prefill_chunk
        # Nothing decoding: no one waits on a chunk, so a bigger one can read the prompt faster. Measured with
        # Inkling 2 Mini oQ3e on a 24 GB M4 Pro, 256 -> 1024 tokens: +6-9% prompt speed (1.6K-18K tokens), same
        # accuracy, +1.1-1.7 GiB peak memory (2048: no faster, +3 GiB). On a 16 GB M4 it was no faster and a 94K
        # prompt ran out of GPU memory, so "auto" (<= 0) keeps 256 below a 20 GiB GPU limit.
        alone = int(options.get("prefill_chunk_alone", 0))
        if alone <= 0:
            env_alone = int(os.environ.get("NUEMAC_PREFILL_CHUNK_ALONE", "0") or 0)
            if env_alone > 0:
                alone = env_alone
            else:
                alone = (self.chunk if small else getattr(self.family, "PREFILL_CHUNK_ALONE", 1024))
        self.chunk_alone = max(self.chunk, alone)
        self.family_hint("prefill_chunk", self.chunk_alone)
        self.slots = max(1, int(options.get("slots", 4)))
        # several sequences decode in one step: per-step batch views over their caches (family.batch_cache) or a
        # persistent batch the family keeps across steps (family.decode_batch)
        self.group = self.family.decode_batch(self.model) if hasattr(self.family, "decode_batch") else None
        if not hasattr(self.family, "batch_cache") and self.group is None:
            self.slots = 1
        keep_opt = int(options.get("keep_caches", -1))
        if keep_opt < 0:
            self.keep = 2 if small else 16
        else:
            self.keep = keep_opt
        self.reply_reserve = max(256, int(options.get("reply_reserve", 8192)))
        # Multi-turn hybrid checkpoint prefix cache (RAM + optional NVMe SSD spillover)
        pc_dir = options.get("prefix_cache_dir") or ""
        pc_gb = float(options.get("prefix_cache_gb", 0.0) or 0.0)
        self.prefix_stride = max(0, int(options.get("prefix_checkpoint_stride", 4096)))
        pc_sig = f"{os.path.realpath(model_path)}:kv{getattr(self.model, 'kv_bits', 16)}:{self.family.NAME}"
        peer_url = (options.get("peer_cache_url") or "").strip()
        peer_client = PeerKVClient(peer_url, MODEL_ID, api_key=API_KEY) if peer_url else None
        self.prefix_cache = PrefixCache(
            self.family, self.model, pc_sig,
            disk_dir=pc_dir, max_disk_gb=pc_gb,
            max_ram_entries=(max(self.keep, 2) if (pc_dir or self.keep >= 2) else (0 if small else max(self.keep, 8))),
            peer_client=peer_client,
        )
        self.spec_policy = MarginalSpecController(max_k=max(1, int(options.get("mtp_depth", 1))))
        self.startup_parity = {"signature": hardware_signature(MODEL_ID, model_path), "warnings": []}
        self.startup_parity["warnings"] = verify_wired_limit(self.startup_parity["signature"])
        for w in self.startup_parity["warnings"]:
            log.warning("startup hardware check: %s", w)
        # DFlash2 batched speculation (1..slots lanes): takes priority in "auto" when the draft checkpoint is loaded
        self.dflash2 = None
        if draft in ("auto", "dflash2") and hasattr(self.family, "dflash2_runner"):
            self.dflash2 = self.family.dflash2_runner(self.model, fixed_k=options.get("dflash2_k"))
        if draft == "dflash2" and self.dflash2 is None:
            raise ValueError("--draft dflash2 requested, but this family/model has no DFlash2 draft loaded")
        # drafts while one request decodes alone: the checkpoint's MTP head where the family has one ("auto" or
        # "mtp"), else copying from the context ("auto" or "copy")
        self.mtp_depth = max(1, int(options.get("mtp_depth", 1)))
        self.mtp = (self.dflash2 is None) and options["mtp"] and self.family.mtp_drafter(self.model, self.mtp_depth) is not None
        if draft == "mtp" and not self.mtp:
            log.warning("--draft mtp: this model has no MTP head; drafting is off")
        self.draft = (self.dflash2 is None) and (draft == "copy" or (draft == "auto" and not self.mtp))
        weights = mx.get_active_memory()
        # Plan for what macOS needs too, not just the GPU limit: GPU memory is wired, so whatever the engine takes
        # macOS can't page out, and on a 16 GB Mac (limit 14.5 GB) it was left ~1.5 GB: logged-in apps ran from
        # swap and prompts stalled for a minute at a time. The engine now plans total use <= RAM - headroom (3 GiB
        # by default; on 24 GB+ Macs that is already the GPU limit, so nothing changes there).
        headroom = float(options.get("headroom_gb", -1))
        if headroom < 0:
            headroom = 3.0
        plan = min(self.limit, mem - int(headroom * 2**30))
        # Models occupying >= 72% of the GPU memory plan (e.g. 47.4 GiB Mistral 5 on 58.6 GiB Studio) run in
        # tight-weight-fill mode even on 64 GB Macs: cap MLX buffer pool, enable eager cache clears, keep
        # a generous Metal prefill workspace reserve, and cap in-RAM idle/prefix caches (relying on fast NVMe).
        self._tight_weights = bool(plan > 0 and weights >= int(0.72 * plan))
        if self._tight_weights and not small:
            self._eager_clear_cache = True
            mx.set_cache_limit(128 * 2**20)
            if keep_opt < 0:
                self.keep = min(self.keep, 2)
                self.prefix_cache.max_ram_entries = min(self.prefix_cache.max_ram_entries, 2)
        # what prefill workspaces, a lazily loaded vision tower and MLX's buffer pool need on top of the caches
        reserve = float(options.get("reserve_gb", -1))
        if reserve < 0:
            reserve = 0.8 if small else (5.0 if self._tight_weights else 1.5)
        # Account for DFlash2 draft KV (~10 MiB/slot) and batched verify scratch (~0.5 GiB)
        dflash_reserve = (self.slots * 10 * 2**20 + 512 * 2**20) if self.dflash2 is not None else 0
        self.budget = plan - weights - int(reserve * 2**30) - self.prefill_pool - dflash_reserve
        full = self._bytes(band_for(ctx, ctx)) if hasattr(self, "family") else 0
        if self.budget < full:                  # one full-context conversation must always fit
            log.warning("memory plan leaves %.2f GiB for caches, a full %d-token context needs %.2f GiB: using that "
                        "(macOS gets less headroom)", self.budget / 2**30, ctx, full / 2**30)
            self.budget = full
        self.stop_ids = self.family.stop_ids(self.tok)
        self.inbox = queue.Queue()
        self.waiting, self.prefilling, self.decoding = [], [], []
        self.idle = []                   # finished sequences kept for prompt reuse, oldest first
        self.decode_credit = 0.0         # decode time owed before the next prefill chunk
        self._prof = [0, 0.0, 0.0, 0.0, 0, time.perf_counter()]   # NUEMAC_PROFILE=1: per-step timing
        draft_label = (f"dflash2 (batched 1..{self.slots})" if self.dflash2 is not None
                       else f"mtp (depth {self.mtp_depth})" if self.mtp
                       else "copy" if self.draft else "off")
        log.info("loaded %s: %.2f GiB weights, ctx %d, %d slots, memory plan %.1f of %.1f GiB (GPU limit %.1f), "
                 "cache budget %.2f GiB, prefill chunk %d (%d alone, pool %.1f GiB), drafts %s, stop ids %s", model_path,
                 weights / 2**30, ctx, self.slots, plan / 2**30, mem / 2**30, self.limit / 2**30, self.budget / 2**30,
                 self.chunk, self.chunk_alone, self.prefill_pool / 2**30, draft_label, sorted(self.stop_ids))

    def family_hint(self, name, value):
        """Tell the family an engine setting its cache sizing depends on (if it cares)."""
        hint = getattr(self.family, "set_hint", None)
        if hint is not None:
            hint(name, value)

    # -- memory -------------------------------------------------------------------------------------------------
    def _bytes(self, max_len):
        if hasattr(self.family, "cache_bytes"):
            return self.family.cache_bytes(self.model, max_len)
        return 0

    def _in_use(self):
        pc = getattr(self, "prefix_cache", None)
        # Active decoding lanes sharing a prefix in RaggedQ8KV (qwen4) store that prefix ONCE, not N times!
        seen_shared = set()
        dec_bytes = 0
        per_tok_kv = 0
        if self.decoding and getattr(self.family, "NAME", "") == "qwen4" and hasattr(self.family, "_per_token"):
            try:
                per_tok_kv = self.family._per_token(self.model)[0]
            except Exception:  # noqa: BLE001
                per_tok_kv = 0
        for r in self.decoding:
            b = self._bytes(r.max_len)
            spid = getattr(r, "_shared_pid", None)
            if spid is not None and per_tok_kv > 0:
                if spid in seen_shared:
                    b = max(0, b - int(per_tok_kv * spid[1]))
                else:
                    seen_shared.add(spid)
            dec_bytes += b
        other_bytes = sum(self._bytes(r.max_len) for r in self.prefilling + self.idle)
        return dec_bytes + other_bytes + (pc.ram_bytes() if pc is not None else 0)

    def _evict_for_budget(self, extra_bytes, *, exclude_idle=None):
        """Evict LRU idle sequences and RAM prefix checkpoints (spilling to NVMe) until extra_bytes fits."""
        pc = getattr(self, "prefix_cache", None)
        while self._in_use() + extra_bytes > self.budget:
            evictable_idle = [r for r in self.idle if r is not exclude_idle]
            if evictable_idle:
                evicted = evictable_idle[0]
                self.idle.remove(evicted)
                if pc is not None and pc.can_disk and evicted.cache is not None and len(evicted.tokens) >= pc.min_tokens:
                    pc.put_ram(evicted.tokens, evicted.cache, evicted.max_len, self._bytes(evicted.max_len),
                               clone=False, also_save_disk=True)
                    pc.evict_one_ram(spill_to_disk=True)
                evicted.cache = None
                evicted.snap = None
                mx.clear_cache()
            elif pc is not None and pc.ram:
                pc.evict_one_ram(spill_to_disk=True)
                mx.clear_cache()
            else:
                break

    # -- admission ----------------------------------------------------------------------------------------------
    @staticmethod
    def _reuse_len(req, r):
        """(tokens reusable from idle sequence r, whether its prompt snapshot must be restored)."""
        n = len(r.tokens)
        if n and len(req.ids) > n and req.ids[:n] == r.tokens:
            return n, False
        if r.snap is not None:
            m = r.snap[0]
            if m and len(req.ids) > m and req.ids[:m] == r.tokens[:m]:
                return m, True
        return 0, False

    def _peek_reusable(self, req):
        best, best_n = None, 0
        for r in self.idle:
            n, _ = self._reuse_len(req, r)
            if n > best_n:
                best, best_n = r, n
        return best

    def _claim(self, req, r):
        """Move idle sequence r's cache into req. Returns the reused token count."""
        n, use_snap = self._reuse_len(req, r)
        self.idle.remove(r)
        req.cache, req.tokens, req.snap, req.max_len = r.cache, r.tokens, r.snap, r.max_len
        req.draft_kv = r.draft_kv
        r.cache = None
        r.draft_kv = None
        if use_snap:
            self.family.restore(req.cache, req.snap[1])
            req.tokens = req.tokens[:n]
            if req.draft_kv is not None and len(req.snap) >= 3 and req.snap[2] is not None:
                req.draft_kv.restore(req.snap[2])
        return n

    def _admit(self):
        while self.waiting and len(self.prefilling) + len(self.decoding) < self.slots:
            req = self.waiting[0]
            if req.cancelled:
                self.waiting.pop(0)
                req.events.put(("done", [], self._stats(req, "stop")))
                continue
            if len(req.ids) + req.max_tokens > self.ctx:
                req.max_tokens = self.ctx - len(req.ids)
                if req.max_tokens < 1:
                    self.waiting.pop(0)
                    req.events.put(("error", ContextFull(f"prompt is {len(req.ids)} tokens; context is {self.ctx}")))
                    continue
            req.want = len(req.ids) + req.max_tokens
            need = band_for(len(req.ids) + min(req.max_tokens, self.reply_reserve), self.ctx)
            # memory first: a new cache (or a reused one grown to `need`) must fit beside the running ones
            pc = getattr(self, "prefix_cache", None)
            cand = self._peek_reusable(req) if req.cache_prompt else None
            cand_n = self._reuse_len(req, cand)[0] if cand is not None else 0
            pc_match = pc.peek_longest(req.ids) if (req.cache_prompt and pc is not None) else None
            if pc_match is None and req.cache_prompt and pc is not None and pc.peer_client is not None:
                try:
                    pc_match = pc.try_fetch_from_peer(req.ids, stride=self.prefix_stride)
                except Exception as exc:
                    log.warning("peer prefix cache fetch failed (advisory): %s", exc)
                    pc_match = None
            pc_n = pc_match[1] if pc_match is not None else 0
            use_pc = pc_match is not None and pc_n > cand_n
            if use_pc:
                cand = None
            new_bytes = self._bytes(need) - (self._bytes(cand.max_len) if cand is not None else 0)
            self._evict_for_budget(new_bytes, exclude_idle=cand)
            if self._in_use() + new_bytes > self.budget and (self.prefilling or self.decoding):
                return                              # wait for a running sequence to finish
            self.waiting.pop(0)
            reused = 0
            if use_pc:
                # Preserve shared RAM checkpoints when other requests may share them (e.g. system+tools <= 16K)
                preserve = pc_match[0] == "ram" and pc_n <= 16384 and pc.can_clone
                claimed = pc.claim(pc_match, need, preserve_ram=preserve)
                if claimed is not None:
                    req.cache, req.max_len, tok_copy, dkv_snap = claimed
                    req.tokens = tok_copy if tok_copy is not None else list(req.ids[:pc_n])
                    req.snap = None
                    req._shared_pid = (pc_match[2], pc_n)
                    if dkv_snap is not None and getattr(self, "dflash2", None) is not None:
                        from families.qwen4.dflash2 import DraftKV

                        req.draft_kv = DraftKV(self.dflash2.draft.n_layers, self.dflash2.draft.window)
                        req.draft_kv.restore(dkv_snap)
                    reused = pc_n
            elif cand is not None:
                reused = self._claim(req, cand)
            else:
                if pc is not None and req.cache_prompt:
                    pc.stats["misses"] += 1
            if req.cache is not None and req.max_len < need:
                self.family.fit_cache(req.cache, need)
                req.max_len = need
            if req.cache is None:
                req.cache = self.family.make_cache(self.model, need)
                req.tokens, req.snap, req.max_len = [], None, need
            req.reused = reused
            req.todo = req.ids[reused:]
            self.prefilling.append(req)

    # -- prefill --------------------------------------------------------------------------------------------------
    def _prefill_chunk(self, req):
        t = time.time()
        if self.prefill_pool:
            mx.set_cache_limit(self.prefill_pool)
        step = self.chunk if self.decoding else self.chunk_alone
        if getattr(self, "_tight_weights", False) and len(req.tokens) >= 49152:
            step = min(step, 256)
        part = req.todo[:step]
        rem_after = len(req.todo) - len(part)
        need_logits = (rem_after == 0)
        want_cap = self.dflash2 is not None and rem_after < self.dflash2.draft.window
        cap = self.family.dflash2_capture_session(self.model, tail=self.dflash2.draft.window) if want_cap else None

        def _run_model():
            if req.images and any(t < 0 for t in part):
                emb = self._image_embeds(req, part)
                if getattr(self.family, "PASS_IMAGE_IDS", False):
                    img_tok = self.family.image_token_id(self.model)
                    clean_ids = mx.array([img_tok if t < 0 else t for t in part], dtype=mx.int32)[None]
                    return self.model.model(clean_ids, req.cache, input_embeddings=emb, need_logits=need_logits)
                return self.model.model(None, req.cache, input_embeddings=emb)
            if not need_logits:
                try:
                    return self.model.model(mx.array(part)[None], req.cache, need_logits=False)
                except TypeError:
                    pass
            return self.model.model(mx.array(part)[None], req.cache)

        if cap is not None:
            with cap:
                h = _run_model()
                cap_h = cap.concat()
        else:
            h = _run_model()
            cap_h = None
        logits = self.model.logits_from_hidden(h[:, -1:, :])[:, -1, :] if need_logits else h[:, -1:, :]
        if cap_h is not None:
            mx.eval(logits, cap_h)
            win = self.dflash2.draft.window
            if req._cap_buf is None:
                req._cap_buf = cap_h[:, -win:, :]
            else:
                req._cap_buf = mx.concatenate([req._cap_buf, cap_h], axis=1)[:, -win:, :]
            mx.eval(req._cap_buf)
        else:
            mx.eval(logits)
        del h
        if not self.prefill_pool:
            mx.clear_cache()                  # prefill workspaces are large; don't let the pool keep them
        prev_len = len(req.tokens)
        req.tokens.extend(part)
        req.todo = req.todo[len(part):]
        # Mid-prefill prefix checkpointing at stride boundaries (enables shared system+tools reuse & long prompt resume).
        # Cap mid-prefill NVMe writes at <= 16K tokens so a single 200K+ prompt never evicts warm system prefixes
        # with dozens of multi-GB intermediate stride files (completed huge prompts still save once at end-of-prefill).
        pc = getattr(self, "prefix_cache", None)
        stride = getattr(self, "prefix_stride", 0)
        if (pc is not None and stride > 0 and req.cache_prompt and req.todo and not req.cancelled
                and pc.can_clone and (len(req.tokens) // stride > prev_len // stride)):
            ck_bytes = self._bytes(band_for(len(req.tokens), self.ctx))
            tight_w = getattr(self, "_tight_weights", False)
            if tight_w and len(req.tokens) > 4096:
                if pc.can_disk and len(req.tokens) <= 16384:
                    pc.save_disk(req.tokens, req.cache)
            elif self._in_use() + ck_bytes <= self.budget:
                pc.put_ram(req.tokens, req.cache, band_for(len(req.tokens), self.ctx), ck_bytes,
                           clone=True, also_save_disk=(pc.can_disk and len(req.tokens) <= 16384))
        dt = time.time() - t
        req.t_prompt += dt
        self.decode_credit = dt               # decoding sequences get as much time before the next chunk
        if req.cancelled:
            req._cap_buf = None
            self.prefilling.remove(req)
            self._pool_off()
            self._finish(req, "stop")
            return
        if not req.todo:
            had_images, req.images = bool(req.images), {}   # features and pixels only matter while reading the prompt
            if had_images and hasattr(self.family, "release_vision") and                     not any(r.images for r in self.prefilling + self.waiting if r is not req):
                self.family.release_vision(self.model)
            # Build or extend per-request DFlash2 sliding draft context from captured tail hidden states
            dkv_snap = None
            if self.dflash2 is not None:
                if req._cap_buf is not None:
                    cap_n = int(req._cap_buf.shape[1])
                    start_pos = len(req.tokens) - cap_n
                    if req.draft_kv is not None and req.draft_kv.pos == start_pos:
                        ks, vs, hc = self.dflash2.draft.project_context(req._cap_buf, start_pos)
                        req.draft_kv.append(ks, vs, cap_n, h_ctx=hc)
                        mx.eval(req.draft_kv.k, req.draft_kv.v)
                    else:
                        req.draft_kv = self.dflash2.draft.build_single_context(req._cap_buf, start_pos=start_pos)
                    req._cap_buf = None
                if req.draft_kv is not None:
                    dkv_snap = req.draft_kv.snapshot()
            log.info("prompt read: %d tokens in %.1f s, peak GPU memory %.2f GiB", len(req.tokens) - req.reused,
                     req.t_prompt, mx.get_peak_memory() / 2**30)
            mx.reset_peak_memory()
            if hasattr(self.family, "compact_cache"):
                self.family.compact_cache(req.cache)
            req.snap = (len(req.tokens), self.family.snapshot(req.cache), dkv_snap)
            # Cache completed prompt prefix in PrefixCache when memory permits (instant reuse for shared prompts)
            pc = getattr(self, "prefix_cache", None)
            if pc is not None and req.cache_prompt and len(req.tokens) >= pc.min_tokens and pc.can_clone:
                ck_bytes = self._bytes(band_for(len(req.tokens), self.ctx))
                ram_tok_cap = 4096 if getattr(self, "_tight_weights", False) else 16384
                if len(req.tokens) <= ram_tok_cap and self._in_use() + ck_bytes <= self.budget:
                    pc.put_ram(req.tokens, req.cache, band_for(len(req.tokens), self.ctx), ck_bytes,
                               clone=True, draft_kv_snap=dkv_snap, also_save_disk=pc.can_disk)
                elif pc.can_disk and (len(req.tokens) - req.reused) >= pc.min_tokens:
                    # Save directly to NVMe without extra GPU RAM copy for huge prompts
                    pc.save_disk(req.tokens, req.cache)
            req.y = req.sampler(logits)
            mx.eval(req.y)
            req.t1 = time.time()
            self.prefilling.remove(req)
            self.decoding.append(req)
            self._pool_off()
            if getattr(self, "_eager_clear_cache", False) or self._in_use() > 0.85 * self.budget:
                mx.clear_cache()

    def _prefill_packed(self, grp):
        """Equal-width zero-padding packed multi-request prefill for B >= 2 eligible requests.

        Runs all linear/MoE/GDN/HC projections ONCE across [B, W] tokens instead of B separate
        weight reads (3-6x lower TTFT p95 on short-prompt and shared-prefix suffix bursts).
        """
        t = time.time()
        if self.prefill_pool:
            mx.set_cache_limit(self.prefill_pool)
        chunk_cap = min(self.chunk if self.decoding else self.chunk_alone, 2048)
        tight_cap = int(getattr(self.family, "TIGHT_PACKED_PREFILL_CAP", 0) or 0)
        if getattr(self, "_tight_weights", False) and tight_cap > 0:
            chunk_cap = min(chunk_cap, tight_cap)
        # Shrink group if needed so W >= 16 (keeps q8kv._batch strictly in prefill branch, never verify <= 8)
        while len(grp) > 2 and (chunk_cap // len(grp)) < 16:
            grp = grp[:-1]
        W = min(min(len(r.todo) for r in grp), max(16, chunk_cap // len(grp)))
        B = len(grp)
        any_done = any(len(r.todo) == W for r in grp)
        ids = mx.array([r.todo[:W] for r in grp], dtype=mx.int32)
        batch_cache = [type(layer[0]).merge(list(layer)) for layer in zip(*[r.cache for r in grp])]
        for r in grp:
            r.cache = None
        try:
            h = self.model.model(ids, batch_cache, need_logits=any_done)
            mx.eval(h)
        finally:
            extract = getattr(self.group, "_extract_detached", None)
            for b, r in enumerate(grp):
                if r.cache is None:
                    r.cache = [extract(c, b) if extract is not None else c.extract(b) for c in batch_cache]
        del batch_cache
        if not self.prefill_pool:
            mx.clear_cache()
        dt = time.time() - t
        self.decode_credit = dt
        pc = getattr(self, "prefix_cache", None)
        stride = getattr(self, "prefix_stride", 0)
        for b, r in enumerate(grp):
            part = r.todo[:W]
            prev_len = len(r.tokens)
            r.tokens.extend(part)
            r.todo = r.todo[W:]
            r.t_prompt += dt
            if r.cancelled:
                r._cap_buf = None
                self.prefilling.remove(r)
                self._pool_off()
                self._finish(r, "stop")
                continue
            if (pc is not None and stride > 0 and r.cache_prompt and r.todo
                    and pc.can_clone and (len(r.tokens) // stride > prev_len // stride)):
                ck_bytes = self._bytes(band_for(len(r.tokens), self.ctx))
                if self._in_use() + ck_bytes <= self.budget:
                    pc.put_ram(r.tokens, r.cache, band_for(len(r.tokens), self.ctx), ck_bytes,
                               clone=True, also_save_disk=(pc.can_disk and len(r.tokens) <= 16384))
            if not r.todo:
                if hasattr(self.family, "compact_cache"):
                    self.family.compact_cache(r.cache)
                r.snap = (len(r.tokens), self.family.snapshot(r.cache), None)
                if pc is not None and r.cache_prompt and len(r.tokens) >= pc.min_tokens and pc.can_clone:
                    ck_bytes = self._bytes(band_for(len(r.tokens), self.ctx))
                    if len(r.tokens) <= 16384 and self._in_use() + ck_bytes <= self.budget:
                        pc.put_ram(r.tokens, r.cache, band_for(len(r.tokens), self.ctx), ck_bytes,
                                   clone=True, also_save_disk=pc.can_disk)
                    elif pc.can_disk and (len(r.tokens) - r.reused) >= pc.min_tokens:
                        pc.save_disk(r.tokens, r.cache)
                logits_b = self.model.logits_from_hidden(h[b: b + 1, -1:, :])[:, -1, :]
                r.y = r.sampler(logits_b)
                mx.eval(r.y)
                r.t1 = time.time()
                self.prefilling.remove(r)
                self.decoding.append(r)
        self._pool_off()
        if getattr(self, "_eager_clear_cache", False) or self._in_use() > 0.85 * self.budget:
            mx.clear_cache()

    def _pool_off(self):
        """No prompt left to read: back to the small buffer pool and release oversized prefill scratch."""
        if self.prefill_pool and not self.prefilling:
            limit = (128 if self.limit < 20 * 2**30 else 512) * 2**20
            mx.set_cache_limit(limit)
            if getattr(mx, "get_cache_memory", lambda: 0)() > limit:
                mx.clear_cache()

    def _image_embeds(self, req, part):
        """Prompt embeddings for a chunk holding image stand-ins: token embeddings, with each image's features (run
        through the vision tower the first time a chunk reaches that image) in place of its image tokens."""
        s = len(req.tokens)                   # absolute position of part[0]
        img_tok = self.family.image_token_id(self.model)
        clean = [img_tok if t < 0 else t for t in part]
        emb = self.family.embed_tokens(self.model, mx.array(clean)[None])
        pieces, i = [], 0
        while i < len(part):
            if part[i] >= 0:
                j = i
                while j < len(part) and part[j] >= 0:
                    j += 1
                pieces.append(emb[:, i:j])
            else:
                pid = part[i]
                j = i
                while j < len(part) and part[j] == pid:
                    j += 1
                img = req.images[pid]
                if img.feats is None:
                    t0 = time.time()
                    img.feats = self.family.encode_image(self.model, img.pixels, img.grid)
                    mx.eval(img.feats)
                    img.pixels = None
                    log.info("image %dx%d blocks (%d tokens) encoded in %.2f s", img.grid[2], img.grid[1],
                             img.count, time.time() - t0)
                off = sum(1 for t in req.tokens[img.start:] if t == pid) + sum(1 for t in part[:i] if t == pid)
                pieces.append(img.feats[off:off + j - i][None].astype(emb.dtype))
            i = j
        return pieces[0] if len(pieces) == 1 else mx.concatenate(pieces, axis=1)

    # -- decode ---------------------------------------------------------------------------------------------------
    def _unbatch(self, r):
        """Give r its own caches back if it is in the family's persistent decode batch."""
        if self.dflash2 is not None:
            self.dflash2.release(r)
        if self.group is not None:
            self.group.release(r)

    def _batch_plan(self, step):
        """Which of `step` go in the persistent batch, which decode on their own. A left-padded batch holds every row
        at the longest row's length, so the longest rows stay out when the padding would not fit in free memory."""
        if hasattr(self.family, "pad_bytes"):          # what a padding token costs (less than a real one when the
            per_tok = self.family.pad_bytes(self.model)  # family's batch keeps K/V unpadded)
        else:
            per_tok = (self._bytes(1 << 16) - self._bytes(0)) / (1 << 16)
        spare = self.budget - self._in_use()
        take = []
        for r in sorted(step, key=lambda x: len(x.tokens)):
            longest = len(r.tokens) + self.GROW_MARGIN
            pad = per_tok * sum(longest - len(x.tokens) for x in take + [r])
            if take and pad > spare:
                break
            take.append(r)
        if len(take) < 2:
            return [], list(step)
        return take, [r for r in step if r not in take]

    def _use_decoder(self, req):
        """Hand the compiled decoder to req (or to nobody)."""
        if req is not None:
            self._unbatch(req)
        if self.decoder is None or self.dec_seq is req:
            return
        if self.dec_seq is not None:
            self.decoder.end()
            self.dec_seq = None
        if req is not None:
            self.decoder.begin(req.cache)
            self.dec_seq = req

    def _draft_step(self, r):
        """One copy-draft cycle for r, decoding alone. Returns False when there was nothing to draft."""
        if r.drafter is None:
            r.drafter = CopyDrafter()
        dr = r.drafter
        self._unbatch(r)
        dr.extend(r.tokens[len(dr.seq):])       # catch up with tokens decoded normally since the last check
        # room: the reply's token budget and the cache (prompt + max_tokens keys)
        limit = min(r.max_tokens - len(r.out) - 3, r.max_len - len(r.tokens) - 3, CopyDrafter.MAX)
        d = dr.propose(limit) if limit >= 2 else []   # known tokens only: no wait on the pending token r.y
        if not d:
            return False
        t0 = time.perf_counter()
        self._use_decoder(None)
        snap = self.family.snapshot(r.cache)
        t1 = time.perf_counter()
        x = mx.concatenate([r.y.reshape(1).astype(mx.int32), mx.array(d, dtype=mx.int32)])[None]
        logits = self.model(x, cache=r.cache)[0]          # [K + 1, vocab]
        s = r.sampler(logits)
        mx.eval(s)
        s = s.tolist()
        tok0 = r.y.item()
        t2 = time.perf_counter()
        dr.secs[0] += t1 - t0
        dr.secs[1] += t2 - t1
        j = 0
        while j < len(d) and d[j] == s[j]:
            j += 1
        dr.update(len(d), j)
        if j < len(d):                          # roll the cache back to tok0 + the accepted drafts
            self.family.restore(r.cache, snap)
            mx.eval(self.model.model(mx.array([tok0] + d[:j], dtype=mx.int32)[None], r.cache))
            dr.secs[2] += time.perf_counter() - t2
            dr.secs[3] += 1
        emitted = [tok0] + d[:j]
        r.tokens.extend(emitted)                # the cache holds all of them, even past a stop token
        r.y = mx.array([s[j]], dtype=mx.int32)
        for tok in emitted:
            r.out.append(tok)
            stop = (tok in self.stop_ids and not r.ignore_eos) or r.cancelled
            if not stop and r.on_token is not None and r.on_token(tok) is False:
                stop = True
            if stop:
                self.decoding.remove(r)
                self._finish(r, "stop")
                return True
        return True

    def _mtp_step(self, r):
        """One MTP cycle for r, decoding alone: verify the pending token and the head's drafts in one pass, keep the
        matching prefix, draft the next ones. Sampled tokens are compared with the drafts, so the reply follows the
        request's own sampler."""
        if r.drafter is None:
            r.drafter = self.family.mtp_drafter(self.model, self.mtp_depth)
        md = r.drafter
        self._unbatch(r)
        if md.at != len(r.tokens):              # plain steps ran since the drafts were made: they're stale
            md.drafts = []
        room = min(r.max_tokens - len(r.out) - 3, r.max_len - len(r.tokens) - 3)
        d = md.drafts[:max(0, room)]
        if d and getattr(self, "spec_policy", None) is not None:
            w_cap = self.spec_policy.decide(id(r), active_lanes=max(1, len(self.decoding)), max_cap=len(d))
            d = d[:w_cap]
        self._use_decoder(None)
        tok0 = r.y.item()
        t0 = time.perf_counter()
        s = r.sampler(md.verify(r.cache, tok0, d))
        mx.eval(s)
        s = s.reshape(-1).tolist()
        t1 = time.perf_counter()
        m = 0
        while m < len(d) and d[m] == s[m]:
            m += 1
        md.commit(r.cache, d, m, s[m])
        t2 = time.perf_counter()
        md.secs[0] += t1 - t0
        md.secs[1] += t2 - t1
        if getattr(self, "spec_policy", None) is not None:
            self.spec_policy.observe_round(id(r), len(d), m, (t2 - t0) * 1000.0)
        emitted = [tok0] + d[:m]
        r.tokens.extend(emitted)
        md.at = len(r.tokens)
        r.y = mx.array([s[m]], dtype=mx.int32)
        for tok in emitted:
            r.out.append(tok)
            stop = (tok in self.stop_ids and not r.ignore_eos) or r.cancelled
            if not stop and r.on_token is not None and r.on_token(tok) is False:
                stop = True
            if stop:
                self.decoding.remove(r)
                self._finish(r, "stop")
                return

    def _mtp_batch_step(self, reqs):
        """Batched B=2 Lightning MTP cycle (oMLX 0.8.8 ragged GDP/KV rollback)."""
        if self.group is None or not hasattr(self.family, "mtp_verify_batch"):
            return False
        for r in reqs:
            if r.drafter is None:
                r.drafter = self.family.mtp_drafter(self.model, self.mtp_depth)
            if r.drafter.at != len(r.tokens):
                r.drafter.drafts = []
        drafters = [r.drafter for r in reqs]
        rooms = [min(r.max_tokens - len(r.out) - 3, r.max_len - len(r.tokens) - 3) for r in reqs]
        drafts_list = [md.drafts[:max(0, rm)] for md, rm in zip(drafters, rooms)]
        k = min(len(d) for d in drafts_list)
        if k > 0 and getattr(self, "spec_policy", None) is not None:
            k = min(self.spec_policy.decide(id(r), active_lanes=len(reqs), max_cap=k) for r in reqs)
        drafts_list = [d[:k] for d in drafts_list]
        self._use_decoder(None)
        batch_cache, ordered = self.group.cache_for(reqs)
        idx_map = {id(r): i for i, r in enumerate(reqs)}
        order_idx = [idx_map[id(r)] for r in ordered]
        reqs = ordered
        drafters = [drafters[i] for i in order_idx]
        drafts_list = [drafts_list[i] for i in order_idx]
        tok0s = [r.y.item() for r in reqs]
        t0 = time.perf_counter()
        logits, hidden_states, gdn_states, k = self.family.mtp_verify_batch(
            self.model, batch_cache, tok0s, drafts_list
        )
        sampled_rows = [r.sampler(logits[i]) for i, r in enumerate(reqs)]
        mx.eval(*sampled_rows)
        s_lists = [s.reshape(-1).tolist() for s in sampled_rows]
        t1 = time.perf_counter()
        accepted_list, next_toks = [], []
        for d_row, s_row in zip(drafts_list, s_lists):
            m = 0
            while m < len(d_row) and d_row[m] == s_row[m]:
                m += 1
            accepted_list.append(m)
            next_toks.append(s_row[m])
        self.family.mtp_commit_batch(
            self.model, batch_cache, drafters, hidden_states, gdn_states,
            drafts_list, accepted_list, next_toks, k,
        )
        t2 = time.perf_counter()
        for md, m in zip(drafters, accepted_list):
            md.secs[0] += (t1 - t0) / len(reqs)
            md.secs[1] += (t2 - t1) / len(reqs)
        if getattr(self, "spec_policy", None) is not None:
            for r, m in zip(reqs, accepted_list):
                self.spec_policy.observe_round(id(r), k, m, (t2 - t0) * 1000.0)
        finishing = []
        for r, md, t0_tok, d_row, m, nxt in zip(reqs, drafters, tok0s, drafts_list, accepted_list, next_toks):
            emitted = [t0_tok] + d_row[:m]
            r.tokens.extend(emitted)
            md.at = len(r.tokens)
            r.y = mx.array([nxt], dtype=mx.int32)
            for tok in emitted:
                r.out.append(tok)
                stop = (tok in self.stop_ids and not r.ignore_eos) or r.cancelled
                if not stop and r.on_token is not None and r.on_token(tok) is False:
                    stop = True
                if stop or len(r.out) >= r.max_tokens:
                    self.decoding.remove(r)
                    finishing.append((r, "stop" if (stop or (tok in self.stop_ids and not r.ignore_eos)) else "length"))
                    break
        if finishing:
            if hasattr(self.group, "release_many"):
                self.group.release_many([r for r, _ in finishing])
            for r, reason in finishing:
                self._finish(r, reason)
        return True

    GROW_MARGIN = 64                     # grow a cache this many keys before it fills (drafts need room too)

    def _grow(self):
        """Give replies running past their cache's length the next band. Without the memory for it, a reply waits
        while others run on (they finish and free memory); one with nobody else running grows regardless, as
        admission does."""
        for r in list(self.decoding):
            if len(r.tokens) + self.GROW_MARGIN < r.max_len or r.max_len >= min(r.want, self.ctx):
                r.paused = False
                continue
            need = band_for(min(len(r.tokens) + self.GROW_MARGIN + 1, r.want), self.ctx)
            others = [x for x in self.decoding + self.prefilling if x is not r and not x.paused]
            self._evict_for_budget(self._bytes(need))
            if self._in_use() + self._bytes(need) > self.budget and others:
                if not r.paused:
                    log.info("reply at %d tokens waits for memory to grow its cache", len(r.out))
                r.paused = True
                continue
            if self.dec_seq is r:
                self._use_decoder(None)       # the compiled decoder holds the buffers; give them back first
            if r.cache is not None:           # a batched row's caches grow as keys arrive
                self.family.fit_cache(r.cache, need)
            log.info("reply at %d tokens: cache %d -> %d keys", len(r.out), r.max_len, need)
            r.max_len, r.paused = need, False

    def _decode_step(self):
        t = time.time()
        self._grow()
        running = [r for r in self.decoding if not r.paused]
        if not running:                       # every reply waits for memory: let the prompts being read go on
            self.decode_credit = 0
            return
        if self.dflash2 is not None and self.group is not None:
            # Batched DFlash2 for ALL running lanes (1..slots): a single request is just a batch of one
            last = [r for r in running if len(r.out) + 1 >= r.max_tokens]
            step = [r for r in running if r not in last]
            for r in last:
                self._unbatch(r)
            if step:
                self._use_decoder(None)
                results = self.dflash2.step(step, self.group)
                for r, emitted, nxt, _m, _k in results:
                    r.tokens.extend(emitted)
                    r.y = nxt
                    stopped = False
                    for tok in emitted:
                        r.out.append(tok)
                        stop = (tok in self.stop_ids and not r.ignore_eos) or r.cancelled
                        if not stop and r.on_token is not None and r.on_token(tok) is False:
                            stop = True
                        if stop or len(r.out) >= r.max_tokens:
                            self.decoding.remove(r)
                            fin = "stop" if (stop or (tok in self.stop_ids and not r.ignore_eos)) else "length"
                            self._finish(r, fin)
                            stopped = True
                            break
                    if stopped:
                        continue
            for r in last:
                tok = r.y.item()
                r.out.append(tok)
                if r.on_token is not None:
                    r.on_token(tok)
                self.decoding.remove(r)
                self._finish(r, "stop" if tok in self.stop_ids and not r.ignore_eos else "length")
            self.decode_credit -= time.time() - t
            return
        alone = (len(self.decoding) == 1 and running and not self.prefilling and not self.waiting
                 and len(self.decoding[0].out) + 3 < self.decoding[0].max_tokens)
        if alone and self.mtp:
            self._mtp_step(self.decoding[0])
            self.decode_credit -= time.time() - t
            return
        if (
            self.mtp
            and self.group is not None
            and hasattr(self.family, "mtp_verify_batch")
            and len(self.decoding) == 2
            and len(running) == 2
            and not self.prefilling
            and not self.waiting
            and all(len(r.out) + 3 < r.max_tokens for r in running)
            and os.environ.get("NUEMAC_BATCH_MTP", "1") != "0"
        ):
            if self._mtp_batch_step(running):
                self.decode_credit -= time.time() - t
                return
        if alone and self.draft:
            if self._draft_step(self.decoding[0]):
                self.decode_credit -= time.time() - t
                return
        # a sequence about to emit its last allowed token is not stepped (its cache has no room past it)
        last = [r for r in running if len(r.out) + 1 >= r.max_tokens]
        step = [r for r in running if r not in last]
        nxts = []
        tp0 = time.perf_counter()
        if step:
            if len(step) == 1 and self.decoder is not None:
                self._use_decoder(step[0])
                logits = self.decoder.step(step[0].y.reshape(1, 1))
            elif self.group is not None:
                self._use_decoder(None)
                together, alone = self._batch_plan(step)
                for r in alone:
                    self._unbatch(r)
                parts = []
                if together:
                    cache, together = self.group.cache_for(together)
                    ys = mx.concatenate([r.y.reshape(1, 1) for r in together], axis=0)
                    parts.append(self.model(ys, cache=cache)[:, -1, :])
                parts += [self.model(r.y.reshape(1, 1), cache=r.cache)[:, -1, :] for r in alone]
                step = together + alone
                logits = mx.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
            else:
                self._use_decoder(None)
                ys = mx.concatenate([r.y.reshape(1, 1) for r in step], axis=0)
                cache = step[0].cache if len(step) == 1 else self.family.batch_cache([r.cache for r in step])
                logits = self.model(ys, cache=cache)[:, -1, :]
            if all(isinstance(r.sampler, Sampler) for r in step):
                toks = sample_step([r.sampler for r in step], logits)     # one launch for every row
                nxts = [toks[i:i + 1] for i in range(len(step))]
            else:
                nxts = [r.sampler(logits[i:i + 1]) for i, r in enumerate(step)]
            tp1 = time.perf_counter()
            mx.async_eval(nxts)               # queue the next step before reading this one's tokens
        tp2 = time.perf_counter()
        finishing = []
        for r, nxt in zip(step, nxts):
            tok = r.y.item()
            r.tokens.append(tok)              # the queued step fed it: the cache holds it
            r.out.append(tok)
            stop = (tok in self.stop_ids and not r.ignore_eos) or r.cancelled
            if not stop and r.on_token is not None and r.on_token(tok) is False:
                stop = True
            if stop:
                self.decoding.remove(r)
                finishing.append((r, "stop"))
            else:
                r.y = nxt
        for r in last:
            tok = r.y.item()
            r.out.append(tok)
            if r.on_token is not None:
                r.on_token(tok)
            self.decoding.remove(r)
            finishing.append((r, "stop" if tok in self.stop_ids and not r.ignore_eos else "length"))
        if finishing:
            if self.group is not None and hasattr(self.group, "release_many"):
                self.group.release_many([r for r, _ in finishing])
            for r, reason in finishing:
                self._finish(r, reason)
        self.decode_credit -= time.time() - t
        if PROFILE and step:
            # build: graph for this step (includes any sync the model forces, e.g. a host-side table lookup);
            # queue: async_eval; tokens: previous step's tokens out to their requests (overlaps the GPU)
            p = self._prof
            p[0] += 1; p[1] += tp1 - tp0; p[2] += tp2 - tp1; p[3] += time.perf_counter() - tp2; p[4] += len(step)
            if p[0] % 200 == 0:
                log.info("step profile (last 200, %.1f rows): build %.2f ms, queue %.2f ms, tokens %.2f ms, wall %.2f ms",
                         p[4] / 200, p[1] / 200 * 1e3, p[2] / 200 * 1e3, p[3] / 200 * 1e3,
                         (time.perf_counter() - p[5]) / 200 * 1e3)
                p[:] = [p[0], 0.0, 0.0, 0.0, 0, time.perf_counter()]

    # -- finish ---------------------------------------------------------------------------------------------------
    def _stats(self, req, finish):
        n = len(req.out)
        t_gen = time.time() - req.t1 if req.t1 else 0.0
        return {"prompt_n": len(req.ids) - req.reused, "cache_n": req.reused, "prompt_ms": req.t_prompt * 1000,
                "prompt_per_second": (len(req.ids) - req.reused) / req.t_prompt if req.t_prompt > 0 else 0.0,
                "predicted_n": n, "predicted_ms": t_gen * 1000,
                "predicted_per_second": (n - 1) / t_gen if n > 1 and t_gen > 0 else 0.0, "finish": finish,
                "draft_checks": req.drafter.stats[0] if req.drafter else 0,
                "draft_n": req.drafter.stats[1] if req.drafter else 0,
                "draft_accepted": req.drafter.stats[2] if req.drafter else 0}

    def _finish(self, req, finish):
        if getattr(self, "spec_policy", None) is not None:
            self.spec_policy.release_lane(id(req))
        if req.drafter is not None and getattr(req.drafter, "is_dflash2", False) and req.drafter.stats[0]:
            st = req.drafter.stats
            tpc = (st[0] + st[2]) / max(st[0], 1)
            mlanes = req.drafter.lane_sum / max(st[0], 1)
            log.info("dflash2: %d cycles, %d drafted, %d accepted (%.2f tok/cycle, mean_lanes=%.1f), %d tokens in %.2f s",
                     st[0], st[1], st[2], tpc, mlanes, len(req.out), time.time() - req.t1)
        elif req.drafter is not None and req.drafter.stats[0] and not isinstance(req.drafter, CopyDrafter):
            st, sc = req.drafter.stats, req.drafter.secs
            log.info("mtp drafts: %d checks, %d drafted, %d accepted (%.0f%%); verify %.2f s, commit+draft %.2f s, "
                     "%d tokens in %.2f s", st[0], st[1], st[2], 100 * st[2] / max(st[1], 1), sc[0], sc[1],
                     len(req.out), time.time() - req.t1)
        elif req.drafter is not None and req.drafter.stats[0]:
            st, sc = req.drafter.stats, req.drafter.secs
            log.info("copy drafts: %d checks, %d drafted, %d accepted; switch %.2f s, checks %.2f s, re-runs %d %.2f s,"
                     " %d tokens in %.2f s", st[0], st[1], st[2], sc[0], sc[1], sc[3], sc[2], len(req.out),
                     time.time() - req.t1)
        if self.dec_seq is req:
            self._use_decoder(None)
        self._unbatch(req)
        req.on_token = None
        pc = getattr(self, "prefix_cache", None)
        if req.cache_prompt and req.cache is not None and self.keep:
            # Save finished multi-turn conversation to NVMe if enabled (for cross-turn / restart persistence)
            if pc is not None and pc.can_disk and len(req.tokens) >= pc.min_tokens:
                pc.save_disk(req.tokens, req.cache)
            self.idle.append(req)
            while len(self.idle) > self.keep:
                evicted = self.idle.pop(0)
                evicted.cache = None
                evicted.snap = None
        else:
            req.cache = None
            req.snap = None
        req.events.put(("done", req.out, self._stats(req, finish)))
        if getattr(self, "_eager_clear_cache", False) or self._in_use() > 0.85 * self.budget:
            mx.clear_cache()

    def _recover_after_error(self, e):
        """Fail in-flight requests and drop all cached GPU memory (including idle prompt-reuse caches and any
        lazy vision tower) so a Metal OOM never leaves the engine permanently wedged."""
        if self.dec_seq is not None:
            try:
                self.decoder.end()
            except Exception:  # noqa: BLE001
                pass
            self.dec_seq = None
        if self.group is not None:
            self.group.rows, self.group.cache = [], None
        if getattr(self, "dflash2", None) is not None:
            self.dflash2.reset_after_error()
        for r in self.prefilling + self.decoding:
            r.cache = None
            r.snap = None
            r.draft_kv = None
            r._cap_buf = None
            r.events.put(("error", e))
        self.prefilling, self.decoding = [], []
        for r in self.idle:
            r.cache = None
            r.snap = None
            r.draft_kv = None
            r._cap_buf = None
        self.idle = []
        if getattr(self, "prefix_cache", None) is not None:
            self.prefix_cache.clear_ram()
        if hasattr(self.family, "release_vision"):
            try:
                self.family.release_vision(self.model)
            except Exception:  # noqa: BLE001
                pass
        mx.clear_cache()

    # -- the loop -------------------------------------------------------------------------------------------------
    def submit(self, req):
        self.inbox.put(req)

    def run_forever(self):
        while True:
            busy = bool(self.prefilling or self.decoding)
            try:
                if not busy:
                    self.waiting.append(self.inbox.get(timeout=None if not self.waiting else 0.05))
                while True:
                    self.waiting.append(self.inbox.get_nowait())
            except queue.Empty:
                pass
            try:
                self._admit()
                if self.prefilling and (not self.decoding or self.decode_credit <= 0):
                    packed = None
                    if (os.environ.get("NUEMAC_PACKED_PREFILL", "1") != "0"
                            and (not getattr(self, "_tight_weights", False)
                                 or int(getattr(self.family, "TIGHT_PACKED_PREFILL_CAP", 0) or 0) > 0)
                            and len(self.prefilling) >= 2 and self.group is not None
                            and self.family.NAME in ("qwen4", "mistral5", "nemotron_h")):
                        elig = [r for r in self.prefilling
                                if not r.images and not r.cancelled and r.cache is not None
                                and len(r.tokens) <= (16384 if self.family.NAME == "mistral5" else 32768) and len(r.todo) >= 16
                                and (self.dflash2 is None or len(r.todo) > self.dflash2.draft.window)]
                        if len(elig) >= 2:
                            elig.sort(key=lambda r: len(r.todo))
                            packed = elig[:(4 if self.family.NAME == "mistral5" else 16)]
                    if packed is not None:
                        self._prefill_packed(packed)
                    else:
                        # Shortest-Remaining-Prefill-First prevents a 30K prompt from head-of-line blocking short turns
                        nxt_pf = min(self.prefilling, key=lambda r: len(r.todo))
                        self._prefill_chunk(nxt_pf)
                elif self.decoding:
                    self._decode_step()
            except Exception as e:  # noqa: BLE001  fail the requests in flight, keep serving
                log.exception("engine step failed")
                self._recover_after_error(e)


def sampler_from(body):
    """The request's sampling: Nuemac's fused sampling kernel (nuekernels/sample.py, one launch for a whole decode step)
    where it runs, else mlx-lm's sampler chain (same settings)."""
    temp = float(body.get("temperature", 0.0) if body.get("temperature") is not None else 0.0)
    kw = dict(temp=temp, top_p=float(body.get("top_p", 1.0) or 1.0), min_p=float(body.get("min_p", 0.0) or 0.0),
              top_k=int(body.get("top_k", 0) or 0))
    return Sampler(**kw) if sample_kernel_ok() else make_sampler(**kw)


class ThinkRouter:
    """Splits parser output with <think>...</think> into reasoning and content."""

    def __init__(self):
        self.in_think = False
        self.buf = ""

    def feed(self, text, final=False):
        self.buf += text
        reasoning, content = "", ""
        while self.buf:
            marker = "</think>" if self.in_think else "<think>"
            i = self.buf.find(marker)
            if i >= 0:
                piece, self.buf = self.buf[:i], self.buf[i + len(marker):]
                if self.in_think:
                    reasoning += piece
                else:
                    content += piece
                self.in_think = not self.in_think
                continue
            keep = 0
            if not final:
                for k in range(min(len(marker) - 1, len(self.buf)), 0, -1):
                    if marker.startswith(self.buf[-k:]):
                        keep = k
                        break
            piece = self.buf[: len(self.buf) - keep]
            self.buf = self.buf[len(self.buf) - keep:]
            if self.in_think:
                reasoning += piece
            else:
                content += piece
            break
        return reasoning, content


ENGINE = None
WORKER = None
MODEL_ID = "local"
API_KEY = None          # --api-key-env: every route but /health needs it


class EngineThread(threading.Thread):
    """Owns every MLX call: MLX streams belong to the thread that made them, so the model loads here and the
    scheduler runs here. HTTP threads only submit requests and read their events."""

    def __init__(self, *engine_args):
        super().__init__(daemon=True, name="engine")
        self.engine_args = engine_args
        self.ready = threading.Event()
        self.error = None

    def run(self):
        global ENGINE
        try:
            ENGINE = Engine(*self.engine_args)
        except BaseException as e:  # noqa: BLE001
            self.error = e
            self.ready.set()
            return
        self.ready.set()
        ENGINE.run_forever()

    def generate(self, req):
        """Submit and wait. Returns (tokens, stats)."""
        ENGINE.submit(req)
        kind, *rest = req.events.get()
        if kind == "error":
            raise rest[0]
        return rest[0], rest[1]


def timings(stats):
    return {k: stats[k] for k in ("prompt_n", "prompt_ms", "prompt_per_second",
                                  "predicted_n", "predicted_ms", "predicted_per_second",
                                  "cache_n", "draft_checks", "draft_n", "draft_accepted")}


class BadRequest(Exception):
    pass


OUT_OF_MEMORY = ("insufficient memory", "outofmemory", "out of memory", "unable to allocate", "metal::malloc")


def api_error(e):
    """(HTTP status, OpenAI-style error body) for a failed request. Running out of GPU memory (Metal's "Insufficient
    Memory", an MLX allocation that failed) is a 503: the same request can work later or on another server, so
    clients and proxies retry or fail over instead of taking the error as the model's answer."""
    if isinstance(e, ContextFull):
        return 400, {"error": {"message": str(e), "type": "exceed_context_size_error"}}
    if isinstance(e, BadRequest):
        return 400, {"error": {"message": str(e), "type": "invalid_request_error"}}
    msg = f"{type(e).__name__}: {e}"
    if isinstance(e, MemoryError) or any(k in str(e).lower() for k in OUT_OF_MEMORY):
        return 503, {"error": {"message": msg, "type": "server_error", "code": "out_of_memory"}}
    return 500, {"error": {"message": msg, "type": "server_error"}}


MAX_IMAGE_BYTES = 20 * 2**20
MAX_IMAGE_TOKENS = 2304          # 40 px blocks per image; larger images are scaled down (2304 = 1920x1920 px area)


def image_parts(msgs):
    """Image content parts in prompt order (the order the chat template writes their image tokens)."""
    for m in msgs:
        c = m.get("content") if isinstance(m, dict) else None
        if isinstance(c, list):
            for p in c:
                if isinstance(p, dict) and p.get("type") in ("image", "input_image", "image_url"):
                    yield p


def image_bytes(part):
    v = part.get("image_url") or part.get("image") or part.get("url")
    if isinstance(v, dict):
        v = v.get("url")
    if not isinstance(v, str) or not v:
        raise BadRequest("image part without an image URL")
    if v.startswith("data:"):
        head, _, data = v.partition(",")
        if ";base64" not in head:
            raise BadRequest("image data URLs must be base64")
        try:
            return base64.b64decode(data, validate=False)
        except ValueError as e:
            raise BadRequest(f"bad base64 image: {e}") from None
    if v.startswith(("http://", "https://")):
        with urllib.request.urlopen(urllib.request.Request(v, headers={"User-Agent": "nuemac"}), timeout=20) as r:
            data = r.read(MAX_IMAGE_BYTES + 1)
        if len(data) > MAX_IMAGE_BYTES:
            raise BadRequest(f"image over {MAX_IMAGE_BYTES >> 20} MB")
        return data
    raise BadRequest("image URL must be a data: URL or http(s)")


def expand_images(ids, msgs):
    """Each image part's single image token -> one stand-in id per 40 px block (PromptImage). Returns (ids, images)."""
    parts = list(image_parts(msgs))
    if not parts:
        return ids, {}
    fam = ENGINE.family
    if not (hasattr(fam, "vision_ready") and fam.vision_ready(ENGINE.model)):
        raise BadRequest("this model build reads text only: it has no vision tower")
    img_tok = fam.image_token_id(ENGINE.model)
    pos = [i for i, t in enumerate(ids) if t == img_tok]
    if len(pos) != len(parts):
        raise BadRequest(f"{len(parts)} images but {len(pos)} image places in the prompt")
    out, images, last = [], {}, 0
    for k, (p, part) in enumerate(zip(pos, parts)):
        data = image_bytes(part)
        try:
            pixels, grid = fam.prepare_image(data, MAX_IMAGE_TOKENS)
        except Exception as e:  # noqa: BLE001
            raise BadRequest(f"image {k + 1} could not be read: {e}") from None
        out.extend(ids[last:p])
        pid = image_stand_in(hashlib.sha256(data).hexdigest(), k)
        images[pid] = PromptImage(pixels, grid, len(out))
        span = fam.image_span(ENGINE.model, pid, grid) if hasattr(fam, "image_span") else [pid] * images[pid].count
        out.extend(span)
        last = p + 1
    out.extend(ids[last:])
    return out, images


def canonical_messages(msgs):
    """OpenAI clients send an assistant tool call's arguments as a JSON string; chat templates such as
    Inkling's want the parsed object (and raise otherwise). Parse them; text that isn't JSON is kept under "raw"."""
    out = []
    for m in msgs:
        calls = m.get("tool_calls") if isinstance(m, dict) else None
        if calls:
            m = dict(m)
            fixed = []
            for c in calls:
                fn = (c or {}).get("function") or {}
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except ValueError:
                        args = {"raw": args}
                    if not isinstance(args, dict):
                        args = {"value": args}
                    c = dict(c, function=dict(fn, arguments=args))
                fixed.append(c)
            m["tool_calls"] = fixed
        out.append(m)
    return out


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "nuemac/" + __version__

    def log_message(self, fmt, *args):
        log.info("%s %s", self.address_string(), fmt % args)

    def _json(self, code, obj):
        self._started = True
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def _authorized(self):
        """With an API key set, a request must carry it (Authorization: Bearer <key>, or x-api-key: <key>)."""
        if not API_KEY:
            return True
        auth = self.headers.get("Authorization") or ""
        got = auth[7:].strip() if auth[:7].lower() == "bearer " else (self.headers.get("x-api-key") or "").strip()
        if got and hmac.compare_digest(got.encode(), API_KEY.encode()):
            return True
        self._json(401, {"error": {"message": "invalid or missing API key", "type": "authentication_error"}})
        return False

    def do_GET(self):
        if self.path.rstrip("/") in ("/health", "/v1/health"):
            return self._json(200, {"status": "ok"})
        if not self._authorized():
            return None
        if self.path.rstrip("/") in ("/status", "/v1/status"):
            pc = getattr(ENGINE, "prefix_cache", None)
            bpt = None
            if hasattr(ENGINE.family, "_per_token"):
                try:
                    kv_b, ix_b = ENGINE.family._per_token(ENGINE.model)
                    bpt = round((kv_b + ix_b) / 1024.0, 2)
                except Exception:  # noqa: BLE001
                    pass
            return self._json(200, {
                "version": __version__,
                "model": MODEL_ID,
                "ctx": ENGINE.ctx,
                "slots": ENGINE.slots,
                "kv_bits": getattr(ENGINE.model, "kv_bits", None),
                "kv_kb_per_token": bpt,
                "cache_budget_gib": round(ENGINE.budget / 2**30, 2),
                "decoding": len(ENGINE.decoding),
                "prefilling": len(ENGINE.prefilling),
                "waiting": len(ENGINE.waiting),
                "idle": len(ENGINE.idle),
                "draft": "dflash2" if ENGINE.dflash2 is not None else ("mtp" if ENGINE.mtp else ("copy" if ENGINE.draft else "off")),
                "dflash2": ENGINE.dflash2.ctrl.telemetry() if ENGINE.dflash2 is not None else None,
                "spec_policy": ENGINE.spec_policy.snapshot() if getattr(ENGINE, "spec_policy", None) is not None else None,
                "startup_parity": getattr(ENGINE, "startup_parity", None),
                "prefix_cache": pc.telemetry() if pc is not None else None,
            })
        if self.path.startswith("/v1/nuemac/kv-slab/"):
            pc = getattr(ENGINE, "prefix_cache", None)
            raw_key = self.path[len("/v1/nuemac/kv-slab/"):].split("?", 1)[0]
            parsed = parse_slab_key(raw_key)
            if pc is None or parsed is None:
                return self._json(404, {"error": {"message": "invalid or unavailable kv-slab"}})
            slab_path = pc.get_disk_slab_path(*parsed)
            if slab_path is None:
                return self._json(404, {"error": {"message": "kv-slab not found"}})
            try:
                crc = compute_crc32_file(slab_path)
                sz = slab_path.stat().st_size
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(sz))
                self.send_header("X-Nuemac-CRC32", crc)
                self.send_header("X-Nuemac-Model-ID", MODEL_ID)
                self.end_headers()
                with open(slab_path, "rb") as fp:
                    while True:
                        chunk = fp.read(1 << 20)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                return None
            except OSError:
                return self._json(500, {"error": {"message": "failed reading kv-slab"}})
        if self.path.rstrip("/") in ("/v1/models", "/models"):
            return self._json(200, {"object": "list", "data": [
                {"id": MODEL_ID, "object": "model", "owned_by": "local",
                 "meta": {"n_ctx": ENGINE.ctx, "vision": bool(getattr(ENGINE.family, "vision_ready", None)
                                                              and ENGINE.family.vision_ready(ENGINE.model))}}]})
        return self._json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        self._started = self._streaming = False     # per request: a keep-alive connection reuses the handler
        if not self._authorized():
            return None
        try:
            body = self._body()
        except Exception as e:  # noqa: BLE001
            return self._json(400, {"error": {"message": f"bad JSON: {e}"}})
        path = self.path.rstrip("/")
        try:
            if path in ("/completion", "/completions"):
                return self.completion(body)
            if path in ("/v1/chat/completions", "/chat/completions"):
                return self.chat(body)
        except Exception as e:  # noqa: BLE001  answer with an error instead of dropping the connection
            code, err = api_error(e)
            if code >= 500:
                log.exception("request failed")
            if not self._started:
                return self._json(code, err)
            if self._streaming:                     # a stream already under way ends with an error event
                self._sse_error(err)
            return None
        return self._json(404, {"error": {"message": "not found"}})

    def _sse_error(self, err):
        """End a started stream with an OpenAI-style error event (no [DONE]): clients raise it as an error rather
        than keep the partial reply as a finished answer."""
        try:
            self.wfile.write(f"data: {json.dumps(err)}\n\n".encode())
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    # llama-server style raw completion (used by the bench)
    def completion(self, body):
        prompt = body.get("prompt", "")
        ids = ENGINE.tok.encode(prompt) if isinstance(prompt, str) else list(prompt)
        n = int(body.get("n_predict", body.get("max_tokens", 128)))
        out, st = WORKER.generate(Request(ids, max(1, n), sampler_from(body),
                                          ignore_eos=bool(body.get("ignore_eos", False)),
                                          cache_prompt=bool(body.get("cache_prompt", True))))
        text = ENGINE.tok.decode(out)
        return self._json(200, {"content": text, "tokens_predicted": len(out),
                                "tokens_evaluated": len(ids), "model": MODEL_ID,
                                "stop": True, "timings": timings(st)})

    def _prompt_ids(self, body):
        kwargs = dict(body.get("chat_template_kwargs") or {})
        if body.get("reasoning_effort") and "reasoning_effort" not in kwargs:
            kwargs["reasoning_effort"] = body["reasoning_effort"]
        if "enable_thinking" in body and "enable_thinking" not in kwargs:
            kwargs["enable_thinking"] = body["enable_thinking"]
        msgs = canonical_messages(body.get("messages") or [])
        tools = body.get("tools") or None
        text = ENGINE.tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True,
                                              tokenize=False, **kwargs)
        return expand_images(ENGINE.tok.encode(text, add_special_tokens=False), msgs)

    def chat(self, body):
        ids, images = self._prompt_ids(body)
        # no max_tokens: no cap, the reply may run to the end of the context (admission trims it to what's left)
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or ENGINE.ctx)
        stream = bool(body.get("stream", False))
        parser = ENGINE.family.output_parser(ENGINE.tok, ENGINE.model_path)
        if hasattr(parser, "tools"):         # families that type tool-call arguments from the request's schemas
            parser.tools = body.get("tools") or None
        router = ThinkRouter()
        cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())
        parts = {"reasoning": [], "content": []}
        state = {"broken": False, "open": False}

        def write(data):
            try:
                self.wfile.write(data)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                state["broken"] = True

        def chunk(delta, finish=None):
            obj = {"id": cid, "object": "chat.completion.chunk", "created": created,
                   "model": MODEL_ID,
                   "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            return f"data: {json.dumps(obj)}\n\n".encode()

        def open_stream():
            """The 200 and the role chunk go out with the first output, not before the prompt is read: a request
            that fails before then (out of memory reading the prompt, context full) gets a real error status."""
            if state["open"]:
                return
            state["open"] = True
            self._started = self._streaming = True
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
            except (BrokenPipeError, ConnectionResetError):
                state["broken"] = True
            self.close_connection = True
            if not state["broken"]:
                write(chunk({"role": "assistant", "content": ""}))

        def send_chunk(delta, finish=None):
            open_stream()
            if not state["broken"]:
                write(chunk(delta, finish))

        req = None

        def emit(reasoning, content, direct=False):
            if reasoning:
                parts["reasoning"].append(reasoning)
            if content:
                parts["content"].append(content)
            if stream and (reasoning or content):
                d = {}
                if reasoning:
                    d["reasoning_content"] = reasoning
                if content:
                    d["content"] = content
                if direct:
                    send_chunk(d)
                else:
                    req.events.put(("delta", d))     # engine thread: queue it, the HTTP thread writes

        def on_token(tok):                          # runs on the engine thread
            r = parser.process_token(tok)
            if r.visible_text:
                emit(*router.feed(r.visible_text))
            if r.is_stop or state["broken"]:
                return False
            return True

        req = Request(ids, max(1, max_tokens), sampler_from(body),
                      cache_prompt=bool(body.get("cache_prompt", True)), on_token=on_token, images=images)
        ENGINE.submit(req)
        st = None
        while st is None:
            kind, *rest = req.events.get()
            if kind == "delta":
                if not state["broken"]:
                    send_chunk(rest[0])
                    if state["broken"]:
                        req.cancel()                # client went away: stop at the next step
            elif kind == "done":
                st = rest[1]
            else:
                e = rest[0]
                if not state["open"]:
                    raise e                         # nothing sent yet: do_POST answers with an error status
                log.warning("stream ended by an error after it started: %s", e)
                self._sse_error(api_error(e)[1])
                return
        fin = parser.finalize()
        if fin.visible_text:
            emit(*router.feed(fin.visible_text), direct=True)
        emit(*router.feed("", final=True), direct=True)
        tool_calls = [{"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                       "function": {"name": t["name"], "arguments": t["arguments"]}}
                      for t in fin.tool_calls]
        finish = "tool_calls" if tool_calls else ("length" if st["finish"] == "length" else "stop")
        usage = {"prompt_tokens": len(ids), "completion_tokens": st["predicted_n"],
                 "total_tokens": len(ids) + st["predicted_n"],
                 "prompt_tokens_details": {"cached_tokens": st["cache_n"]}}
        if stream:
            if tool_calls:
                send_chunk({"tool_calls": [dict(tc, index=i) for i, tc in enumerate(tool_calls)]})
            obj = {"id": cid, "object": "chat.completion.chunk", "created": created,
                   "model": MODEL_ID, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                   "usage": usage, "timings": timings(st)}
            open_stream()                           # a reply with no visible text still gets its 200 and role chunk
            if not state["broken"]:
                write(f"data: {json.dumps(obj)}\n\ndata: [DONE]\n\n".encode())
            return
        msg = {"role": "assistant", "content": "".join(parts["content"]).strip()}
        reasoning = "".join(parts["reasoning"]).strip()
        if reasoning:
            msg["reasoning_content"] = reasoning
        if tool_calls:
            msg["tool_calls"] = tool_calls
        return self._json(200, {"id": cid, "object": "chat.completion", "created": created,
                                "model": MODEL_ID,
                                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                                "usage": usage, "timings": timings(st)})


def main():
    global ENGINE, MODEL_ID, MAX_IMAGE_TOKENS, API_KEY
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="MLX model directory")
    ap.add_argument("--alias", default=MODEL_ID)
    ap.add_argument("--api-key-env", default="",
                    help="name of an environment variable holding an API key; then every route but /health needs "
                         "it (Authorization: Bearer <key> or x-api-key). Kept out of argv on purpose")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--ctx", type=int, default=98304)
    ap.add_argument("--prefill-chunk", type=int, default=0,
                    help="prompt tokens per step while other requests are generating; 0 = auto (256 on <=24 GB, family default e.g. 1024 on 32+ GB)")
    ap.add_argument("--prefill-chunk-alone", type=int, default=0,
                    help="prompt tokens per step when no request is generating; 0 = auto (1024, or the family's "
                         "choice, with a GPU limit of 20 GiB or more, else --prefill-chunk)")
    ap.add_argument("--prefill-pool-gb", type=float, default=-1,
                    help="freed buffers kept between prompt chunks instead of clearing them each chunk; -1 = auto "
                         "(the family's choice with a GPU limit of 20 GiB or more, else 0)")
    ap.add_argument("--expect-omlx", default="", help="oMLX version the model's recipe was tested with")
    ap.add_argument("--slots", type=int, default=4,
                    help="most sequences decoding at once (continuous batching); 1 = one request at a time")
    ap.add_argument("--keep-caches", type=int, default=-1,
                    help="finished conversations whose caches stay in RAM for prompt reuse; -1 = auto (2 on <=24 GB, 16 on 32+ GB)")
    ap.add_argument("--prefix-cache-dir", default="",
                    help="directory for persistent NVMe SSD prefix checkpoints (restores 30K turns in ~0.1s; empty = RAM only)")
    ap.add_argument("--prefix-cache-gb", type=float, default=32.0,
                    help="maximum NVMe disk quota in GiB for --prefix-cache-dir (default 32)")
    ap.add_argument("--prefix-checkpoint-stride", type=int, default=4096,
                    help="save mid-prefill shared prefix checkpoints every N tokens (0 = end-of-prompt/reply only)")
    ap.add_argument("--peer-cache-url", default="",
                    help="advisory URL of a paired Nuemac node for CRC-32 warm KV slab handoff (e.g. http://peer-host:8450)")
    ap.add_argument("--mem-headroom-gb", type=float, default=-1,
                    help="memory to leave macOS and other apps; the engine plans its own use within RAM minus this "
                         "(and the GPU limit). -1 = 3 GiB")
    ap.add_argument("--reserve-gb", type=float, default=-1,
                    help="GPU workspace reserve held outside KV cache budget for prefill/vision/Metal scratch "
                         "(-1 = auto: 0.8 on <=24 GB, 5.0 when weights >= 72%% of plan, else 1.5)")
    ap.add_argument("--reply-reserve", type=int, default=8192,
                    help="reply tokens a request's cache starts with; it grows past this as the reply runs on")
    ap.add_argument("--draft", default="auto", choices=("auto", "dflash2", "mtp", "copy", "off"),
                    help="speculative decoding mode: dflash2 = batched DFlash2 (1..slots lanes), mtp = single-lane MTP, "
                         "copy = prompt-lookup copy drafts, off = disabled; auto = dflash2 if installed, else mtp/copy")
    ap.add_argument("--draft-model", default="",
                    help="path to DFlash2 draft checkpoint directory (default: sibling Qwen4-35B-A3B-Dflash2)")
    ap.add_argument("--dflash2-k", type=int, default=None,
                    help="override adaptive k with a fixed draft block length (0..7) for testing")
    ap.add_argument("--mtp-depth", type=int, default=1,
                    help="MTP drafts per cycle (1 was fastest overall on Qwen4-35B-A3B; 2 only helped JSON)")
    ap.add_argument("--no-compiled-decode", action="store_true",
                    help="decode eagerly (one MLX graph built per token) instead of the compiled decode step")
    ap.add_argument("--attn-bits", type=int, default=8, choices=(4, 5, 6, 8),
                    help="inkling2: requantize the 8-bit attention projections")
    ap.add_argument("--head-bits", type=int, default=6, choices=(4, 5, 6, 8),
                    help="inkling2: requantize the 8-bit output head (6: near-lossless, faster)")
    ap.add_argument("--vision", default="auto", choices=("auto", "resident", "lazy", "off"),
                    help="inkling2: keep the vision tower in memory (resident), load it per image (lazy), or off; "
                         "auto = lazy below a 20 GiB GPU limit")
    ap.add_argument("--vision-bits", type=int, default=-1, choices=(-1, 0, 4, 8),
                    help="inkling2: quantize the vision tower's linear layers (0: as stored; -1 auto: 8 below a "
                         "20 GiB GPU limit, else 0)")
    ap.add_argument("--kv-bits", type=int, default=0, choices=(0, 4, 8, 16),
                    help="qwen4: QSA K/V precision: 8 = K8V8 (~11.5 KB/tok, bit-exact indexer), "
                         "4 = K8V4 (8-bit K + 4-bit V, ~8.96 KB/tok, +58%% pool), 16 = bf16; 0 = family default")
    ap.add_argument("--ple", default="auto", choices=("auto", "mmap", "resident"),
                    help="qwen4: keep the n-gram embedding table memory-mapped (mmap) or in memory (resident: "
                         "~6%% faster decode, ~17 GB more); auto = mmap when the checkpoint is over 70%% of RAM")
    ap.add_argument("--max-image-tokens", type=int, default=MAX_IMAGE_TOKENS,
                    help="40 px blocks per image; larger images are scaled down to fit")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    global WORKER
    MODEL_ID = a.alias
    if a.api_key_env:
        API_KEY = os.environ.get(a.api_key_env, "").strip()
        if not API_KEY:
            ap.error(f"--api-key-env {a.api_key_env}: that environment variable is empty or unset")
    MAX_IMAGE_TOKENS = max(1, a.max_image_tokens)
    WORKER = EngineThread(a.model, a.ctx, a.prefill_chunk,
                          {"expect_omlx": a.expect_omlx, "head_bits": a.head_bits, "attn_bits": a.attn_bits,
                           "compiled_decode": not a.no_compiled_decode, "slots": a.slots, "draft": a.draft,
                           "draft_model": a.draft_model, "dflash2_k": a.dflash2_k, "mtp_depth": a.mtp_depth,
                           "keep_caches": a.keep_caches, "reply_reserve": a.reply_reserve,
                           "prefix_cache_dir": a.prefix_cache_dir, "prefix_cache_gb": a.prefix_cache_gb,
                           "prefix_checkpoint_stride": a.prefix_checkpoint_stride,
                           "peer_cache_url": a.peer_cache_url,
                           "headroom_gb": a.mem_headroom_gb, "reserve_gb": a.reserve_gb,
                           "prefill_chunk_alone": a.prefill_chunk_alone, "prefill_pool_gb": a.prefill_pool_gb,
                           "vision_bits": a.vision_bits, "vision": a.vision, "kv_bits": a.kv_bits,
                           "ple": "" if a.ple == "auto" else a.ple})
    WORKER.start()
    WORKER.ready.wait()
    if WORKER.error is not None:
        raise SystemExit(f"model failed to load: {WORKER.error}")
    ThreadingHTTPServer.request_queue_size = 128   # default 5: a burst of 16 agents' connects was reset
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    log.info("listening on http://%s:%d (model id %s)", a.host, a.port, MODEL_ID)
    srv.serve_forever()


if __name__ == "__main__":
    main()
