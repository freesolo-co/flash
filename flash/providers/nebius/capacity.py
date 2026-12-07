"""A region's preemptible-VM quota counts every preemptible VM there, including other owners'."""

from flash.providers.nebius import api
from flash.providers.nebius.client import items
from flash.providers.nebius.config import regions


def preemptible_in_use(region, *, deadline_at=None) -> int:
    """Count preemptible VMs the region's quota currently charges, from any owner.

    `compute.instance.preemptible.count` covers every preemptible VM in the project (stopped ones
    included), not only Flash's, so do not filter by the flash-owner label. A Flash VM that settled
    in STOPPED (preempted) is deleted here first, so a queued run gets its slot without waiting for
    the preempted run's own cleanup; a VM whose delete request went out no longer counts.
    """
    site = regions()[region]
    rows = [
        {**item, api.PROFILE_KEY: site.profile}
        for item in items(
            "compute",
            "instance",
            "list",
            "--parent-id",
            site.project_id,
            deadline_at=deadline_at,
            profile=site.profile,
        )
    ]
    released = set(api.delete_stopped(rows, deadline_at=deadline_at))
    return sum(
        1
        for item in rows
        if (item.get("spec") or {}).get("preemptible") is not None
        and str((item.get("status") or {}).get("state", "")).upper() != "DELETING"
        and (item.get("metadata") or {}).get("id") not in released
    )


def slot_available(region, *, deadline_at=None) -> bool:
    """True when the region has a free preemptible-VM slot (always, with no limit configured).

    Two waiters may see the same free slot; the loser's create is refused for capacity and
    requeued (see api.create), so the race only costs a retry.
    """
    limit = regions()[region].preemptible_vm_limit
    return limit is None or preemptible_in_use(region, deadline_at=deadline_at) < limit
