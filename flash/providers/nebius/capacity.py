"""A region's preemptible-VM quota counts every preemptible VM there, including other owners'."""

from flash.providers.nebius.client import items
from flash.providers.nebius.config import regions


def preemptible_in_use(region, *, deadline_at=None) -> int:
    """Count preemptible VMs the region's quota currently charges, from any owner.

    `compute.instance.preemptible.count` covers every preemptible VM in the project (stopped ones
    included), not only Flash's, so do not filter by the flash-owner label.
    """
    site = regions()[region]
    rows = items(
        "compute",
        "instance",
        "list",
        "--parent-id",
        site.project_id,
        deadline_at=deadline_at,
        profile=site.profile,
    )
    return sum(
        1
        for item in rows
        if (item.get("spec") or {}).get("preemptible") is not None
        and str((item.get("status") or {}).get("state", "")).upper() != "DELETING"
    )


def slot_available(region, *, deadline_at=None) -> bool:
    """True when the region has a free preemptible-VM slot (always, with no limit configured).

    Two waiters may see the same free slot; the loser's create is refused for capacity and
    requeued (see api.create), so the race only costs a retry.
    """
    limit = regions()[region].preemptible_vm_limit
    return limit is None or preemptible_in_use(region, deadline_at=deadline_at) < limit
