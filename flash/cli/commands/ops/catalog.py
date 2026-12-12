"""model and gpu catalog command handlers."""

from __future__ import annotations

from flash.cli.ui import render, tables
from flash.core.catalog import public_model_rows


def cmd_models(args) -> int:
    rows = public_model_rows()
    if render.styled():
        print(tables.models_table(rows))
        return 0
    for row in rows:
        print(row["id"])
    return 0


_LAMBDA_TIP = (
    '\nSet provider = "lambda" for Lambda Cloud on-demand (A10, A100 SXM 40GB, H100, B200; no '
    "H200) at Lambda's live list price."
)


def _plane_trains_on_lambda() -> bool:
    """Whether the logged-in plane can take `[gpu] provider = "lambda"` for training.

    Lambda is a self-hosting provider: a plane offers it only with Lambda credentials, and managed
    Flash has none, so advertising it there sent users to "requested gpu.provider 'lambda' is not
    configured". Managed Flash answers without a network call; a self-hosted plane is asked
    (`/v1/health` lists its `training_providers`), and one too old to say keeps the hint.
    """
    from flash.client.config import load_credentials
    from flash.serve.contract.urls import is_freesolo_hosted_url

    try:
        api_url, api_key = load_credentials()
    except Exception:
        return False
    if is_freesolo_hosted_url(api_url):
        return False
    try:
        from flash.client import ApiClient

        health = ApiClient(api_url, api_key or "", timeout=3.0)._request(
            "GET", "/v1/health", timeout=3.0
        )
    except Exception:
        return True
    providers = health.get("training_providers") if isinstance(health, dict) else None
    return "lambda" in providers if isinstance(providers, list) else True


def cmd_gpus(args) -> int:
    """List validated managed GPU classes, VRAM, and estimated $/hr."""
    from flash.providers.core.base import GPU_INFO
    from flash.providers.modal.pricing import static_rates as modal_static_rates
    from flash.providers.nebius.pricing import SPOT_GPUS, rate_usd

    modal_rates = modal_static_rates()
    infos = sorted(
        (info for info in GPU_INFO.values() if info.modal_name), key=lambda g: g.hourly_usd
    )
    tip = (
        "Tip: GPU allocation is automatic.\n"
        "The allocator picks the cheapest validated class that fits; GPU classes are not "
        "user-selectable.\n"
        'Set provider = "spot" (or spot = true) for Nebius Spot. The Spot rates listed are what '
        "a run is quoted and charged.\n"
        "Spot classes: H100, H200, B200, RTX Pro 6000 (a run takes the cheapest live Nebius price). "
        "One rate each, recomputed every 3 days as 1.7x the previous 3 days' median Nebius price "
        "(fallback $1.26, $2.06, $2.66 and $1.56 per GPU-hour); a run keeps the rate it was quoted. "
        "A queued run waits up to 90 minutes for a price near the last 3 days' low (never above a pool's "
        "7-day 90th-percentile price), then takes the "
        "fitting class with the lowest job cost; a run quoted under $1.00 expected skips that wait "
        "(set wait_for_low_price = true to keep it). A running VM keeps running through price swings."
    )
    if _plane_trains_on_lambda():
        tip += _LAMBDA_TIP
    if render.styled():
        rows = [(info.name, info.vram_gb, modal_rates.get(info.name)) for info in infos]
        rows += [
            (name + " (Spot)", GPU_INFO[name].vram_gb, float(rate_usd(name))) for name in SPOT_GPUS
        ]
        print(tables.gpus_table(rows, tip))
        return 0

    def fmt_rate(v: float | None) -> str:
        return f"{v:>10.2f}" if v else f"{'-':>10}"

    print(f"{'gpu':<16}{'vram':>6}{'$/hr':>11}")
    for info in infos:
        modal_rate = modal_rates.get(info.name)
        print(f"{info.name:<16}{info.vram_gb:>5}G{fmt_rate(modal_rate):>11}")
    for name in SPOT_GPUS:
        print(f"{name + ' (Spot)':<16}{GPU_INFO[name].vram_gb:>5}G{float(rate_usd(name)):>11.3f}")
    print(f"\n{tip}")
    return 0
