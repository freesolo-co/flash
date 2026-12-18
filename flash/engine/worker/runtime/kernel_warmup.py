"""Pre-compile hot worker kernels on a GPU builder and persist their caches.

Import-safe without torch (every heavy import is inside a function). CLI: ``python -m flash.engine.worker.runtime.kernel_warmup --arch <sm> --out <dir>``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import tempfile
import time

DEFAULT_CACHE_DIR = "/opt/flash/kernelcache"
# Keep the metadata filename used by already-published worker images.
CACHE_META_FILENAME = "mega_cache.json"

# every env var that addresses the baked kernel cache, mapped to its subdirectory of the cache root.
# Dockerfile.worker sets these image-wide to the same layout; this module re-forces them so a stale
# image or a prior run cannot defeat the redirect. it is also the allowlist the verl child inherits
# (see sft_train._CHILD_ENV_EXACT) -- the child is the interpreter that actually trains, so a cache
# only the parent can see is no cache at all. one definition, so a var added here cannot be added
# without the child getting it too.
KERNEL_CACHE_ENV_SUBDIRS = {
    "TRITON_CACHE_DIR": "triton",
    "TORCHINDUCTOR_CACHE_DIR": "inductor",
    "TILELANG_CACHE_DIR": "tilelang",
    "TORCH_EXTENSIONS_DIR": "torch_extensions",
    # flashinfer downloads b200 attention cubins and builds a host wrapper on first use. redirect
    # both to distinct persistent-cache subdirs so cold workers do not depend on nvidia artifactory
    # or pay the first-step build repeatedly. it reads FLASHINFER_CUBIN_DIR for cubins and
    # FLASHINFER_WORKSPACE_BASE for the 0.6.x jit wrapper; FLASHINFER_CACHE_DIR is
    # forward-compatible only, and is set anyway so a future version cannot silently miss the cache.
    "FLASHINFER_CUBIN_DIR": "flashinfer_cubin",
    "FLASHINFER_CACHE_DIR": "flashinfer",
    "FLASHINFER_WORKSPACE_BASE": "flashinfer",
}


def _log(msg: str) -> None:
    print(f"[kernel-warmup] {msg}", flush=True)


def _point_backends_at(cache_dir: str) -> None:
    for var, subdir in KERNEL_CACHE_ENV_SUBDIRS.items():
        path = os.path.join(cache_dir, subdir)
        os.makedirs(path, exist_ok=True)
        os.environ[var] = path


def _torch_sm(torch) -> str:
    cap = torch.cuda.get_device_capability(0)
    return f"sm{cap[0]}{cap[1]}"


def _current_cuda_sm(torch) -> str | None:
    """Guarded arch probe for boot-time cache load; returns None if unavailable."""
    try:
        if not torch.cuda.is_available():
            return None
        cap = torch.cuda.get_device_capability(0)
        return f"sm{cap[0]}{cap[1]}"
    except Exception:
        return None


def _require_gpu():
    try:
        import torch

        if not torch.cuda.is_available():
            _log("no CUDA device visible — kernel warmup must run on a GPU builder; nothing baked")
            return None
        _log(
            f"GPU: {torch.cuda.get_device_name(0)} ({_torch_sm(torch)}), torch {torch.__version__}"
        )
        return torch
    except Exception as e:
        _log(f"torch unavailable ({e}); cannot warm kernels")
        return None


def warm_flash_attn(torch, *, head_dim: int = 256) -> bool:
    """Compile FlashAttention fwd + bwd with one tiny attention.

    FA2 only. The FA3 (``flash_attn_interface``) warm was removed with the wheel: it was installed
    into this interpreter while training runs in /opt/verl-venv, and nothing ever set
    ``attn_implementation``, so verl's "flash_attention_2" default meant FA3 never ran in a training
    forward on any arch. Warming a kernel the trainer cannot reach only added unused warmup work.
    """
    warmed = False
    try:
        from flash_attn import flash_attn_func

        q, k, v = (
            torch.randn(
                1, 256, 4, head_dim, device="cuda", dtype=torch.bfloat16, requires_grad=True
            )
            for _ in range(3)
        )
        out = flash_attn_func(q, k, v, causal=True)
        out.sum().backward()
        torch.cuda.synchronize()
        _log("flash-attn (FA2) fwd/bwd compiled")
        warmed = True
    except Exception as e:
        _log(f"flash-attn (FA2) warm skipped: {e}")
    return warmed


def _training_gdn_kernel():
    """Warm the native FLA dispatch used by the unmodified upstream trainer."""
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    return chunk_gated_delta_rule


def warm_fla_gdn(torch, *, heads: int = 32, head_dim: int = 128) -> bool:
    """Compile flash-linear-attention's Gated-DeltaNet chunk kernels (Qwen3.5/3.6 hybrid path)."""
    try:
        # sm100: tilelang's GDN bwd miscomputes grads — warm the Triton path the worker will run.
        try:
            from flash.engine.worker.perf import _force_fla_triton_gdn_on_sm100

            _force_fla_triton_gdn_on_sm100()
        except Exception as e:
            _log(f"sm100 fla tilelang opt-out skipped: {e}")
        # fla #640: GDN chunk_bwd needs tilelang on Hopper; Triton path miscomputes/raises there.
        try:
            from flash.engine.worker.perf import _ensure_fla_fastpath_on_hopper

            _ensure_fla_fastpath_on_hopper()
        except Exception as e:
            _log(f"hopper fla fast-path setup skipped: {e}")
        # fla #913: on Blackwell, warm the SAME restricted autotune space the worker boot will
        # run (grad-correct configs only) so the baked cache holds the config that actually runs.
        try:
            from flash.engine.worker.perf import _restrict_fla_gdn_autotune_on_blackwell

            _restrict_fla_gdn_autotune_on_blackwell()
        except Exception as e:
            _log(f"blackwell fla autotune restriction skipped: {e}")
        chunk_gated_delta_rule = _training_gdn_kernel()

        b, h, t, d = 1, heads, 256, head_dim
        q = torch.randn(b, t, h, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(b, t, h, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(b, t, h, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        g = torch.randn(b, t, h, device="cuda", dtype=torch.float32, requires_grad=True)
        beta = torch.rand(b, t, h, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        out = chunk_gated_delta_rule(q, k, v, g, beta, use_qk_l2norm_in_kernel=True)
        if isinstance(out, tuple):
            out = out[0]
        out.sum().backward()
        torch.cuda.synchronize()
        _log("flash-linear-attention GDN fwd/bwd compiled")
        # also warm varlen path (cu_seqlens) used by SFT token-packing; compiles different chunk kernels.
        try:
            tv = 128 + 96
            qv = torch.randn(1, tv, h, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            kv = torch.randn(1, tv, h, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            vv = torch.randn(1, tv, h, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            gv = torch.randn(1, tv, h, device="cuda", dtype=torch.float32, requires_grad=True)
            betav = torch.rand(1, tv, h, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            cu = torch.tensor([0, 128, tv], device="cuda", dtype=torch.int32)
            outv = chunk_gated_delta_rule(
                qv, kv, vv, gv, betav, use_qk_l2norm_in_kernel=True, cu_seqlens=cu
            )
            if isinstance(outv, tuple):
                outv = outv[0]
            outv.sum().backward()
            torch.cuda.synchronize()
            _log("flash-linear-attention GDN varlen (cu_seqlens) fwd/bwd compiled")
        except Exception as e:
            _log(f"fla GDN varlen warm skipped: {e}")
            return False
        return True
    except Exception as e:
        _log(f"fla GDN warm skipped: {e}")
        return False


def warm_flashinfer_gdn(torch) -> bool:
    """Compile FlashInfer's repaired native Hopper GDN prefill implementation."""
    try:
        from flashinfer.gdn_prefill import chunk_gated_delta_rule

        qk = torch.zeros((192, 8, 128), device="cuda", dtype=torch.bfloat16)
        output, state = chunk_gated_delta_rule(
            q=qk,
            k=qk,
            v=torch.zeros((192, 16, 128), device="cuda", dtype=torch.bfloat16),
            g=torch.ones((192, 16), device="cuda", dtype=torch.float32),
            beta=torch.full((192, 16), 0.5, device="cuda", dtype=torch.float32),
            initial_state=torch.zeros((5, 16, 128, 128), device="cuda", dtype=torch.float32),
            output_final_state=True,
            cu_seqlens=torch.tensor([0, 1, 32, 64, 128, 192], device="cuda", dtype=torch.int64),
        )
        torch.cuda.synchronize()
        if not torch.isfinite(output).all() or not torch.isfinite(state).all():
            raise RuntimeError("FlashInfer GDN warmup returned non-finite values")
        _log("FlashInfer native GDN prefill compiled and executed")
        return True
    except Exception as error:
        _log(f"flashinfer GDN prefill warm failed: {error}")
        return False


# chalk (core/child/kernels.py) JIT-compiles its Triton kernels on first use, and its Gated-DeltaNet
# glue calls fla's scan in a variant the fla group above never warms (un-expanded GVA q/k, no
# in-kernel l2norm), so fla compiles and autotunes it again: ~2 min of chalk install on a cold H100
# 9B worker, ~4 s once baked. kernels are keyed by layer GEOMETRY, never depth, so a 4-layer
# random-init copy of each catalog geometry compiles exactly what a full run needs. the group is
# best effort: a kernel it misses only costs a cold compile on the worker, so it never fails the
# bake.
CHALK_WARM_MODELS_ENV = "FLASH_CHALK_WARM_MODELS"
CHALK_WARM_LAYERS = 4
CHALK_WARM_LORA_RANK = 32  # TrainSpec's default rank; the LoRA kernels specialize on it
CHALK_WARM_TIMEOUT_S = 1800


def _chalk_geometry(text) -> tuple:
    keys = (
        "hidden_size", "intermediate_size", "moe_intermediate_size", "shared_expert_intermediate_size",
        "num_experts", "num_experts_per_tok", "num_attention_heads", "num_key_value_heads", "head_dim",
        "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim",
        "linear_value_head_dim", "linear_conv_kernel_dim", "vocab_size",
    )  # fmt: skip
    return tuple(getattr(text, key, None) for key in keys)


def chalk_warm_models() -> list[tuple[str, str | None]]:
    """(repo, revision) per distinct chalk-patched layer geometry in the training catalog."""
    import transformers

    from flash.core.catalog import MODELS
    from flash.engine.worker.train.entry.backend_common import chalk_kernels_for

    wanted = os.environ.get(CHALK_WARM_MODELS_ENV, "").strip()
    repos = [m.strip() for m in wanted.split(",") if m.strip()] if wanted else list(MODELS)
    chosen, seen = [], set()
    for repo in repos:
        info = MODELS.get(repo)
        revision = (info.managed_revision or None) if info else None
        try:
            config = transformers.AutoConfig.from_pretrained(repo, revision=revision)
        except Exception as error:
            _log(f"chalk warm: {repo} config unavailable ({type(error).__name__}); skipped")
            continue
        if not chalk_kernels_for(getattr(config, "model_type", None)):
            continue
        geometry = _chalk_geometry(config.get_text_config())
        if geometry not in seen:
            seen.add(geometry)
            chosen.append((repo, revision))
    return chosen


def _chalk_batches(torch, vocab: int, *, mrope: bool):
    """Two packed rows shaped like verl's no-padding batches: a token total divisible by 16 and
    one that is not (Triton specializes integer arguments on that), unequal example lengths."""
    for lengths in ((1000, 1500, 1596), (997, 1203, 1801)):
        total = sum(lengths)
        generator = torch.Generator().manual_seed(total)
        ids = torch.randint(16, vocab - 16, (1, total), generator=generator).cuda()
        positions = torch.cat([torch.arange(n) for n in lengths]).cuda()
        position_ids = positions.expand(4, 1, total).contiguous() if mrope else positions[None]
        cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.long).cuda()
        yield ids, position_ids, cu


def warm_chalk_model(repo: str, revision: str | None) -> dict:
    """Install chalk on a shallow random-init copy of ``repo`` exactly as the training engine does
    (verl remove-padding + fused-CE patch, reentrant checkpointing, chalk, PEFT LoRA), then run
    packed train steps and no-grad logprob passes. Runs in its own interpreter (see warm_chalk)."""
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model
    from triton.compiler.compiler import ASTSource
    from verl.models.transformers.monkey_patch import apply_monkey_patch

    from flash.adapters.fused_experts import lora_target_parameters
    from flash.core.catalog import MODELS
    from flash.engine.worker.train.core.child.kernels import engaged, install_chalk
    from flash.engine.worker.train.core.child.model import resolve_text_lora_target_modules
    from flash.engine.worker.train.entry.backend_common import _TRITON_FUSED_CE_MIN_CAPABILITY

    compiles = [0]
    make_ir = ASTSource.make_ir

    def counted(self, *args, **kwargs):
        compiles[0] += 1
        return make_ir(self, *args, **kwargs)

    ASTSource.make_ir = counted
    started = time.time()
    config = transformers.AutoConfig.from_pretrained(repo, revision=revision)
    text = config.get_text_config()
    layer_types = list(getattr(text, "layer_types", None) or [])[:CHALK_WARM_LAYERS]
    if layer_types and "full_attention" not in layer_types:
        layer_types[-1] = "full_attention"
    text.num_hidden_layers = len(layer_types) or CHALK_WARM_LAYERS
    if layer_types:
        text.layer_types = layer_types
    vision = getattr(config, "vision_config", None)
    if vision is not None and hasattr(vision, "depth"):
        vision.depth = 1
    with torch.device("cuda"):
        model = transformers.AutoModelForImageTextToText.from_config(
            config, dtype=torch.bfloat16, attn_implementation="flash_attention_2"
        )
    model.config.use_cache = False
    capability = torch.cuda.get_device_capability(0)
    backend = "triton" if capability >= _TRITON_FUSED_CE_MIN_CAPABILITY else "torch"
    apply_monkey_patch(
        model=model, use_remove_padding=True, use_fused_kernels=True, fused_kernels_backend=backend
    )
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    report = install_chalk(model)
    install_seconds = time.time() - started
    prefix = MODELS[repo].lora_language_prefix if repo in MODELS else "model.language_model"
    model = get_peft_model(
        model,
        LoraConfig(
            r=CHALK_WARM_LORA_RANK,
            lora_alpha=2 * CHALK_WARM_LORA_RANK,
            target_modules=resolve_text_lora_target_modules(model, prefix),
            target_parameters=lora_target_parameters(repo),
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    vocab = int(text.vocab_size)
    for mrope in (False, True):
        for ids, position_ids, cu in _chalk_batches(torch, vocab, mrope=mrope):
            inputs = {
                "input_ids": ids,
                "position_ids": position_ids,
                "attention_mask": None,
                "cu_seqlens": cu,
                "cu_seqlens_cpu": cu.cpu(),
                "temperature": 1.0,
                "return_dict": True,
                "shift_labels": torch.roll(ids, shifts=-1, dims=1),
                "use_cache": False,
            }
            model.train()
            out = model(**inputs)
            (-out.log_probs.float().mean()).backward()
            model.zero_grad(set_to_none=True)
            model.eval()
            with torch.no_grad():
                model(**inputs)
    torch.cuda.synchronize()
    return {
        "model": repo,
        "engaged": engaged(report),
        "install_seconds": round(install_seconds, 1),
        "seconds": round(time.time() - started, 1),
        "compiles": compiles[0],
    }


def warm_chalk(torch) -> dict:
    """Warm chalk for every catalog geometry, each in a fresh interpreter: chalk's installers patch
    classes and cache their self-test verdicts per process, so a second model in one process would
    not re-run them at its own geometry."""
    del torch  # the children own the GPU; this process keeps its context idle
    try:
        import chalk  # noqa: F401
    except ImportError as error:
        _log(f"chalk warm skipped: chalk not importable ({error})")
        return {"skipped": "chalk not importable"}
    results = {}
    for repo, revision in chalk_warm_models():
        cmd = [
            sys.executable,
            "-m",
            "flash.engine.worker.runtime.kernel_warmup",
            "--chalk-model",
            repo,
        ]
        if revision:
            cmd += ["--chalk-revision", revision]
        try:
            done = subprocess.run(
                cmd, capture_output=True, text=True, timeout=CHALK_WARM_TIMEOUT_S, check=False
            )
            line = next(
                (x for x in reversed(done.stdout.splitlines()) if x.startswith("CHALK_WARM ")), ""
            )
            results[repo] = (
                json.loads(line[len("CHALK_WARM ") :])
                if line
                else {"error": f"exit {done.returncode}: {(done.stderr or done.stdout)[-600:]}"}
            )
        except subprocess.TimeoutExpired:
            results[repo] = {"error": f"timed out after {CHALK_WARM_TIMEOUT_S}s"}
        _log(f"chalk warm {repo}: {results[repo]}")
    return results


def has_raw_kernel_cache(out_dir: str) -> bool:
    """Require compiled artifacts, not just empty directories or lock files."""
    return any(
        name.endswith((".cubin", ".ptx", ".so")) and os.path.getsize(os.path.join(root, name)) > 0
        for subdir in set(KERNEL_CACHE_ENV_SUBDIRS.values())
        for root, _, files in os.walk(os.path.join(out_dir, subdir))
        for name in files
    )


def save_cache_metadata(torch, out_dir: str, *, requested_arch: str | None, warmed: int) -> bool:
    try:
        meta = {
            "sm": _torch_sm(torch),
            "python": f"{sys.version_info.major}.{sys.version_info.minor}",
            "interpreter": sys.executable,
            "requested_arch": requested_arch,
            "torch": getattr(torch, "__version__", "unknown"),
            "cuda": getattr(getattr(torch, "version", None), "cuda", None),
            "device": torch.cuda.get_device_name(0),
            "warmed_groups": int(warmed),
            "created_at": int(time.time()),
        }
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, CACHE_META_FILENAME)
        with open(path, "w") as f:
            json.dump(meta, f, sort_keys=True)
        _log(f"cache metadata saved: {path} ({meta['sm']})")
        return True
    except Exception as e:
        _log(f"cache metadata save failed: {e}")
        return False


def configure_kernel_cache() -> bool:
    """Validate baked raw kernels and point backends at their cache directories."""
    meta_file = os.path.join(DEFAULT_CACHE_DIR, CACHE_META_FILENAME)

    def _reject(reason: str) -> bool:
        # Repoint triton/inductor off baked trees so JIT compiles fresh; wrong-arch entries would collide.
        print(f"[kernel-cache] {reason} -> first-run JIT fallback")
        scratch = os.path.join(tempfile.gettempdir(), "flash-kernelcache-jit")
        _point_backends_at(scratch)
        return False

    # An unbaked image may accumulate runtime JIT files; leave those alone without probing CUDA.
    if not os.path.isfile(meta_file):
        print("[kernel-cache] no baked metadata -> using runtime JIT caches")
        return False
    if not has_raw_kernel_cache(DEFAULT_CACHE_DIR):
        print("[kernel-cache] no baked raw kernels -> first-run JIT")
        return False
    try:
        import torch

        current_sm = _current_cuda_sm(torch)
        try:
            with open(meta_file) as f:
                meta = json.load(f)
        except Exception as e:
            return _reject(f"metadata unreadable ({e})")
        cached_sm = str(meta.get("sm") or "")
        if not current_sm:
            return _reject("worker GPU arch undetermined")
        if cached_sm != current_sm:
            return _reject(
                f"baked cache arch {cached_sm or 'unknown'} does not match worker arch {current_sm}"
            )
        for key, current in (
            ("torch", getattr(torch, "__version__", "unknown")),
            ("cuda", getattr(getattr(torch, "version", None), "cuda", None)),
            ("python", f"{sys.version_info.major}.{sys.version_info.minor}"),
        ):
            if meta.get(key) != current:
                return _reject(f"baked cache {key} does not match worker runtime")
        _point_backends_at(DEFAULT_CACHE_DIR)
        print(f"[kernel-cache] using baked raw kernel caches for {cached_sm}")
        return True
    except Exception as e:
        return _reject(f"cache setup failed ({e})")


@contextlib.contextmanager
def _cached_kernels_only(torch):
    """Reject cache misses at the pinned backends' compilation entrypoints."""
    from torch.utils import cpp_extension
    from triton.compiler.compiler import ASTSource, IRSource

    targets = [
        (ASTSource, "make_ir"),
        (IRSource, "make_ir"),
        (cpp_extension, "_run_ninja_build"),
    ]
    if torch.cuda.get_device_capability(0)[0] == 9:
        from flashinfer.jit.core import JitSpec
        from tilelang.jit import JITKernel

        targets.extend([(JITKernel, "_compile_and_create_adapter"), (JitSpec, "build")])
    originals = [(owner, name, getattr(owner, name)) for owner, name in targets]
    attempts = []

    def reject(*args, **kwargs):
        attempts.append(True)
        raise RuntimeError("kernel cache miss: compilation is forbidden during reload validation")

    try:
        for owner, name, _original in originals:
            setattr(owner, name, reject)
        yield attempts
    finally:
        for owner, name, original in originals:
            setattr(owner, name, original)


def warmup(
    out_dir: str = DEFAULT_CACHE_DIR, arch: str | None = None, *, verify_cache: bool = False
) -> int:
    """Warm real training kernels and persist raw caches plus architecture metadata."""
    t0 = time.time()
    _point_backends_at(out_dir)
    if arch:
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", arch)
        _log(f"target arch pinned: TORCH_CUDA_ARCH_LIST={arch}")
    torch = _require_gpu()
    if torch is None:
        return 1
    if arch:
        # Fail if --arch doesn't match the live GPU: a mislabeled cache (e.g. sm90 image with sm89
        # metadata) causes every matching worker to reject it and cold-JIT.
        want_sm = "sm" + arch.replace(".", "")
        live_sm = _torch_sm(torch)
        if want_sm != live_sm:
            _log(
                f"ERROR: --arch {arch} ({want_sm}) does not match live GPU {live_sm}; refusing to "
                f"bake a mislabeled cache (a {want_sm} image would carry {live_sm} metadata). "
                "re-run on a matching GPU."
            )
            return 1
    groups = [warm_flash_attn, warm_fla_gdn]
    # Native FlashInfer 0.6.14 uses cute.compile with an in-process cache only.
    # Exercise it in both passes, but do not claim its startup JIT is image-baked.
    startup_groups = [warm_flashinfer_gdn] if torch.cuda.get_device_capability(0)[0] == 9 else []
    startup_passed = all(group(torch) for group in startup_groups)
    guard = _cached_kernels_only(torch) if verify_cache else contextlib.nullcontext([])
    with guard as compile_attempts:
        warmed = sum(group(torch) for group in groups)
    _log(f"{warmed}/{len(groups)} kernel groups warmed in {time.time() - t0:.1f}s")
    # best effort (see CHALK_WARM_MODELS_ENV): reported, never part of `passed`. on the reload pass
    # its children run unguarded and report how many kernels they still had to compile.
    chalk = warm_chalk(torch)
    has_kernels = has_raw_kernel_cache(out_dir)
    meta_saved = (
        os.path.isfile(os.path.join(out_dir, CACHE_META_FILENAME))
        if verify_cache
        else (save_cache_metadata(torch, out_dir, requested_arch=arch, warmed=warmed))
    )
    passed = (
        warmed == len(groups)
        and startup_passed
        and meta_saved
        and has_kernels
        and not compile_attempts
    )
    if verify_cache:
        with open(os.path.join(out_dir, "cache_reload.json"), "w") as output:
            json.dump(
                {
                    "cached_groups_compilation_forbidden": True,
                    "cached_groups": ["flash_attn", "fla_gdn"],
                    "startup_jit_groups": ["flashinfer_gdn"] if startup_groups else [],
                    "compile_attempts": len(compile_attempts),
                    "chalk_compiles": {
                        repo: result.get("compiles")
                        for repo, result in chalk.items()
                        if isinstance(result, dict)
                    },
                    "passed": passed,
                },
                output,
            )
    _log(f"done in {time.time() - t0:.1f}s (raw_kernels={has_kernels}, metadata={meta_saved})")
    return 0 if passed else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="pre-compile hot worker kernels and bake their caches")
    ap.add_argument(
        "--arch",
        default=None,
        help="target TORCH_CUDA_ARCH_LIST (e.g. '9.0' for Hopper); default: probe the live GPU",
    )
    ap.add_argument(
        "--out",
        default=DEFAULT_CACHE_DIR,
        help=f"cache output dir (default: {DEFAULT_CACHE_DIR}); the bake produces raw kernel caches and architecture metadata",
    )
    ap.add_argument(
        "--verify-cache", action="store_true", help="reject compilation on cache reload"
    )
    ap.add_argument("--chalk-model", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--chalk-revision", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.chalk_model:
        # one chalk geometry in this fresh interpreter (warm_chalk); caches come from the parent env
        print("CHALK_WARM " + json.dumps(warm_chalk_model(args.chalk_model, args.chalk_revision)))
        return 0
    return warmup(out_dir=args.out, arch=args.arch, verify_cache=args.verify_cache)


if __name__ == "__main__":
    raise SystemExit(main())
