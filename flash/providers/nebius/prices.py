"""Read Nebius's public regional Spot prices; never admit using missing or stale data."""

from dataclasses import dataclass
from datetime import UTC, datetime

from flash.providers.core.base import CapacityLookupError
from flash.providers.nebius.config import regions
from flash.providers.nebius.pricing import SPOT_GPUS, accepts_price

URL = "https://api.nebius.cloud/billing/v1alpha1/spot-price"
# A price snapshot older than this is not evidence of the current market. Nebius serves snapshots
# that are routinely 250-300 s old (from replicas of differing age), so a 300 s limit failed about
# half the lookups and left runs queued. Admission on a slightly older price is safe: each VM runs
# under a pricing policy whose max price (``market.bid_usd``) sits well above recent prices.
MAX_SNAPSHOT_AGE_S = 900
# Tolerated clock skew between Nebius's snapshot timestamp and this host.
SNAPSHOT_CLOCK_SKEW_S = 60


@dataclass(frozen=True)
class Offer:
    gpu: str
    count: int
    hourly_usd: float  # per GPU, like Candidate.hourly_usd
    region: str  # the site key: the region, or "<account>/<region>" with several accounts


def affordable_offers(*, deadline_at=None) -> list[Offer]:
    """Every Spot class, count and configured region with a readable live price (and, for a class
    with an explicit fixed cap, a price at or below it)."""
    import httpx

    configured = regions()
    offers = []
    token = ""
    seen = set()
    try:
        with httpx.Client(timeout=10) as client:
            for _ in range(20):
                response = client.get(URL, params={"pageToken": token, "pageSize": 100})
                response.raise_for_status()
                data = response.json()
                snapshot = datetime.fromisoformat(data["snapshotTime"].replace("Z", "+00:00"))
                age = (datetime.now(UTC) - snapshot).total_seconds()
                if not -SNAPSHOT_CLOCK_SKEW_S <= age <= MAX_SNAPSHOT_AGE_S:
                    raise ValueError("stale spot prices")
                for item in data["items"]:
                    region = item["region"]
                    # every account configured in this Nebius region is its own site
                    sites = [
                        key for key, site in configured.items() if site.nebius_region == region
                    ]
                    for gpu, shape in SPOT_GPUS.items():
                        if not sites:
                            break
                        if item["computeInstance"]["platform"] != shape.platform_in(region):
                            continue
                        price = item["price"]
                        if accepts_price(
                            gpu, price["value"], currency=price["currency"], unit=price["unitTitle"]
                        ):
                            offers.extend(
                                Offer(gpu, count, float(price["value"]), site)
                                for site in sites
                                for count in shape.counts
                            )
                token = data.get("nextPageToken", "")
                if not token:
                    return offers
                if token in seen:
                    raise ValueError("repeated spot price page")
                seen.add(token)
            raise ValueError("too many spot price pages")
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
        raise CapacityLookupError("Nebius Spot prices unavailable; keeping job queued") from None
