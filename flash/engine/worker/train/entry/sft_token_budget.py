"""How many planned SFT micro-batches one verl forward may pack (``max_token_len_per_gpu``)."""

from __future__ import annotations

# with gradient checkpointing on, activations per token are small, so verl's per-forward token
# budget can pack several planned micro-batches at once. measured 2026-12-03 on identical LoRA SFT
# jobs: 4x cut step time 20-24% on Qwen3.5-9B (H100) and 51% on Qwen3.6-35B-A3B (H200, whose
# per-forward expert-LoRA cost amortizes), with identical loss. the largest multiplier whose
# estimated peak fits SFT_TOKEN_BUDGET_HEADROOM of the card is used (the estimate ran ~9% low on
# the 35B MoE, 80.2 vs 88.1 GB measured, so the headroom leaves room for that error).
SFT_TOKEN_BUDGET_MULTIPLIERS = (4, 2)
SFT_TOKEN_BUDGET_HEADROOM = 0.8
# without checkpointing (short rows), a step of tiny micro-batches is launch-bound: measured
# 2026-12-04 on prod, 38-token rows ran 8 forwards of ~52 tokens at ~2.8 s/step on Qwen3.5-9B H100.
# the gc-off estimate is checked at the packed size, keeping the margin that let checkpointing off
# (SFT_GC_OFF_MARGIN_GB_* in flash.engine.plan.vram).


def sft_token_budget_multiplier(
    options,
    *,
    seq_len: int,
    micro_batch: int,
    gradient_checkpointing: bool,
    card_vram_gb: float,
    active_params_b: float | None,
    lora_rank: int,
    vocab: int,
    fused_ce: bool,
    model_revision: str = "",
    hidden: int | None = None,
    num_layers: int | None = None,
) -> int:
    """How many planned micro-batches one forward may pack; 1 whenever unsure. Never raises."""
    if card_vram_gb <= 0 or (not gradient_checkpointing and not (hidden and num_layers)):
        return 1
    try:
        from flash.core.catalog import MODELS
        from flash.engine.plan.vram import (
            SFT_GC_OFF_MARGIN_GB_DENSE,
            SFT_GC_OFF_MARGIN_GB_MOE,
            catalog_geometry_trusted,
            sft_gc_off_peak_gb,
            sft_gc_on_peak_gb,
        )

        # the catalog size, never a hub lookup: this runs on the billed gpu, and a guard estimate
        # does not need revision-exact parameter counts. non-catalog models keep one micro-batch.
        catalog_info = MODELS.get(options.model_id)
        params_b = float(getattr(catalog_info, "params_b", 0.0) or 0.0)
        if params_b <= 0:
            return 1
        # the catalog's adapter geometry counts every LoRA target (a fused-expert MoE adapts all
        # experts, ~30 GB more than its active-parameter fallback at rank 32). when the run loads
        # other weights than the catalog row describes, a MoE's adapter size is unknown: stay at 1.
        model_info = (
            catalog_info if catalog_geometry_trusted(catalog_info, model_revision) else None
        )
        if model_info is None and active_params_b:
            return 1
        margin = SFT_GC_OFF_MARGIN_GB_MOE if active_params_b else SFT_GC_OFF_MARGIN_GB_DENSE
        for multiplier in SFT_TOKEN_BUDGET_MULTIPLIERS:
            if gradient_checkpointing:
                peak = sft_gc_on_peak_gb(
                    params_b,
                    seq_len,
                    micro_batch * multiplier,
                    lora_rank=lora_rank,
                    vocab=vocab,
                    fused=fused_ce,
                    active_params_b=active_params_b,
                    model_info=model_info,
                )
                limit = SFT_TOKEN_BUDGET_HEADROOM * card_vram_gb
            else:
                peak = sft_gc_off_peak_gb(
                    params_b,
                    active_params_b=active_params_b,
                    seq_len=seq_len,
                    hidden=int(hidden),
                    num_layers=int(num_layers),
                    batch=micro_batch * multiplier,
                    lora_rank=lora_rank,
                    model_info=model_info,
                )
                limit = min(SFT_TOKEN_BUDGET_HEADROOM * card_vram_gb, card_vram_gb - margin)
            if peak <= limit:
                print(
                    f"[sft] token budget: {multiplier} micro-batches per forward "
                    f"(estimated peak {peak:.1f} of {card_vram_gb:g} GB)",
                    flush=True,
                )
                return multiplier
        print("[sft] token budget: 1 micro-batch per forward (no larger budget fits)", flush=True)
        return 1
    except Exception as e:
        print(f"[sft] token budget sizing failed ({e}); using the planned micro-batch", flush=True)
        return 1
