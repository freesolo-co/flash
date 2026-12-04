"""Serving GPU tiers and their engine idle windows (re-exported by modal_app)."""

# Hosted models use their qualified GPU tier from the catalog. The slowest measured
# cold boot is 1821s (27b); retain
# its 2100s idle window so warm replicas survive normal gaps between requests.
SCALEDOWN_WINDOW_SECONDS_BY_GPU: dict[str, int] = {
    "L4": 2100,
    "L40S": 2100,
    "H100": 2100,
    "H200": 2100,
    "A10G": 2100,
    "A100-80GB": 2100,
}
# The tiers this app is allowed to run an engine on. `gpu` in the serving catalog is a plain string,
# so a typo ("b200", "B2OO") or an unvalidated new card used to fall through `dict.get` to a default
# window and deploy anyway, at that card's real hourly rate. Membership here is the one gate.
SUPPORTED_GPUS: frozenset[str] = frozenset(SCALEDOWN_WINDOW_SECONDS_BY_GPU)

# A Lambda proxy is a CPU container, but its Lambda GPU VM lives exactly as long as it does, so its
# idle window bills at the H100 rate ($3.79-4.89/h). The table above is sized for Modal cold boots
# (up to 1821s), not for the Lambda pool: held 2100s, one request bought ~37 minutes of idle H100.
# Ten minutes still keeps a worker through ordinary gaps in sustained traffic, and a new Lambda VM is
# launched only for sustained demand (pool_capacity.SUSTAINED_DEMAND_SECONDS), so sporadic traffic is
# served by the Modal fallback, which scales down within a minute.
LAMBDA_PROXY_SCALEDOWN_SECONDS = 600


def scaledown_window_for(gpu: str) -> int:
    """Idle seconds before ``gpu``'s engine containers scale down (see the table above).

    Raises ``ValueError`` for a tier this app has no window for, rather than silently applying a
    default to an unrecognized card.
    """
    try:
        return SCALEDOWN_WINDOW_SECONDS_BY_GPU[gpu]
    except KeyError:
        supported = ", ".join(sorted(SUPPORTED_GPUS))
        raise ValueError(
            f"Unsupported serving GPU tier {gpu!r}; supported tiers: {supported}. "
            "Add the tier to SCALEDOWN_WINDOW_SECONDS_BY_GPU with its measured cold-boot window."
        ) from None


def engine_scaledown_window(provider: str, gpu: str | list[str]) -> int:
    """Idle seconds before an engine class's containers scale down.

    A Modal GPU engine (``provider == "modal"``) keeps its first GPU tier's cold-boot window. Every
    other engine is a CPU proxy for a Lambda VM, which releases after LAMBDA_PROXY_SCALEDOWN_SECONDS.
    """
    if provider != "modal":
        return LAMBDA_PROXY_SCALEDOWN_SECONDS
    return scaledown_window_for(gpu[0] if isinstance(gpu, list) else gpu)
