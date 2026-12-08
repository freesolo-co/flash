"""One fixed Spot rate per GPU class, in USD per GPU-hour: what Flash estimates and charges.

``rate_usd`` is the customer rate: ``market.tariff_usd`` (1.70 x the previous 3 days' median
cheapest price, recomputed every 3 days), else the catalog ``hourly_usd``. It does not limit what
Flash pays Nebius: the price a run
waits for and the max price its VM runs under follow the market (``flash.providers.nebius.market``).
``keep_running_usd`` is unset in the catalog; set, it is an explicit fixed cap (paid smoke tests
lower it to bound their spend): a VM is created only at or below it, and it is the VM's max price.
The queue takes the lowest estimated job cost (live price x step time on that class, or the live
price when the run cannot be priced) whatever the class; insertion order (H100, H200, B200,
RTX Pro 6000) only breaks a tie.
"""

from dataclasses import dataclass
from decimal import Decimal

from flash.providers.core.base import canonical_gpu


@dataclass(frozen=True)
class SpotGpu:
    # the Nebius compute platform and its per-GPU vCPU and memory (presets scale with the count)
    platform: str
    cpu: int
    memory_gib: int
    # the charged rate (fixed; unrelated to the market-following entry threshold and bid)
    hourly_usd: Decimal
    # Spot rents one card per VM, whatever the class: runs that need more are refused, not sharded.
    counts: tuple[int, ...] = (1,)
    # an explicit fixed cap and pricing-policy max price; unset (the default) follows the market
    keep_running_usd: Decimal | None = None
    # regions whose Nebius platform for this class has another name, as (region, platform)
    region_platforms: tuple[tuple[str, str], ...] = ()

    def platform_in(self, region: str) -> str:
        """The Nebius platform this class runs on in ``region``."""
        return dict(self.region_platforms).get(region, self.platform)

    def preset(self, count: int) -> str:
        if type(count) is not int or count not in self.counts:
            raise ValueError("unsupported Nebius GPU count")
        return f"{count}gpu-{self.cpu * count}vcpu-{self.memory_gib * count}gb"


# Each class's rate is what Flash charges. The queue takes the lowest estimated job cost among the
# classes a run fits; this order only breaks a tie.
SPOT_GPUS = {
    "H100": SpotGpu("gpu-h100-sxm", 16, 200, Decimal("1.26")),
    "H200": SpotGpu("gpu-h200-sxm", 16, 200, Decimal("2.06")),
    # me-west1 names its B200 platform gpu-b200-sxm-a.
    "B200": SpotGpu(
        "gpu-b200-sxm",
        20,
        224,
        Decimal("2.66"),
        region_platforms=(("me-west1", "gpu-b200-sxm-a"),),
    ),
    # Its Blackwell sm120 needs a CUDA 13 host image. eu-south1 and uk-south2 name the platform gpu-rtx6000-a.
    "RTX Pro 6000": SpotGpu(
        "gpu-rtx6000",
        24,
        218,
        Decimal("1.56"),
        region_platforms=(("eu-south1", "gpu-rtx6000-a"), ("uk-south2", "gpu-rtx6000-a")),
    ),
}


# The tariff every Spot run accepted before rates rose to the current table. Runs submitted before
# submit-time rates were recorded (``RunStatus.submitted_spot_rates`` absent) settle on these, so a
# rate change never reprices a quote that was already accepted.
LEGACY_SPOT_RATES = {"H100": Decimal("2.00"), "H200": Decimal("2.50")}


def rate_usd(gpu: str) -> Decimal:
    """The customer rate per GPU-hour now: the 3-day market rate, else the catalog rate."""
    name = canonical_gpu(gpu)
    try:
        from flash.providers.nebius.market import tariff_usd

        dynamic = tariff_usd(name)
    except Exception:
        dynamic = None
    return dynamic if dynamic is not None else SPOT_GPUS[name].hourly_usd


def tariff() -> dict[str, float]:
    """Current per-GPU-hour rate of every Spot class, as recorded on a run at submission."""
    return {gpu: float(rate_usd(gpu)) for gpu in SPOT_GPUS}


def hourly_rate(gpu: str) -> float:
    return float(rate_usd(gpu))


def accepts_price(gpu: str, value, *, currency: str, unit: str) -> bool:
    if currency.lower() != "usd" or unit.lower() != "gpu hour" or isinstance(value, bool):
        return False
    shape = SPOT_GPUS.get(canonical_gpu(gpu))
    if shape is None:
        return False  # not a Spot class
    try:
        price = Decimal(str(value))
        if not (price.is_finite() and price > 0):
            return False
        return shape.keep_running_usd is None or price <= shape.keep_running_usd
    except (ValueError, ArithmeticError):
        return False


MAX_SPOT_CARDS = max(count for shape in SPOT_GPUS.values() for count in shape.counts)


def shape_price(gpu: str, count: int) -> Decimal:
    """Fixed rental price of ``count`` cards of ``gpu`` per hour: what Spot allocation ranks on."""
    return rate_usd(gpu) * count


def priority(gpu: str) -> int:
    return tuple(SPOT_GPUS).index(canonical_gpu(gpu))


def quote_rate() -> float:
    """Per-GPU rate every Spot quote is priced at: the costliest Spot class.

    Any Spot run may end up on the costliest class (an H100 run may take an H200 that comes up
    first), so quotes are an upper bound; settlement bills each stretch at the class it actually
    ran on (``flash.runner.accounting.spot_usage``).
    """
    return max(float(rate_usd(gpu)) for gpu in SPOT_GPUS)


def interchangeable(gpu: str, count: int) -> tuple[str, ...]:
    """Spot classes a run allocated on ``gpu`` x ``count`` may take instead, in priority order.

    Every catalog class offering ``count`` cards with at least the allocated class's VRAM can host
    the same plan, so a queued run waits for all of them. Which one it takes is decided by the queue
    on estimated cost per step (live price x step time), so a cheaper but slower card only wins when
    it really finishes the job for less.
    """
    from flash.providers.core.base import get_gpu_info

    floor = get_gpu_info(gpu).vram_gb
    return tuple(
        name
        for name, shape in SPOT_GPUS.items()
        if count in shape.counts and get_gpu_info(name).vram_gb >= floor
    )


def spot_unsupported_message(model_id: str, algorithm: str, need: float) -> str:
    """Why a run no Spot shape can hold is refused: Spot rents only these classes and counts."""
    from flash.providers.core.base import get_gpu_info

    shapes = ", ".join(
        f"{count}x {name} ({count * get_gpu_info(name).vram_gb} GB)"
        for name, shape in SPOT_GPUS.items()
        for count in shape.counts
    )
    return (
        f"Spot is not supported for {model_id} with algorithm {algorithm!r}: it needs at least "
        f"{need} GB of GPU memory, which no Spot shape can hold (Spot rents only {shapes}). "
        "Lower max_context_tokens / max_completion_tokens / batch size, or pick a smaller model"
    )
