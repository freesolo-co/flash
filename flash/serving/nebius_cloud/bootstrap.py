"""Cloud-init for a Nebius serving worker: the Lambda worker's, with the site's cache mount."""

from flash.serving.lambda_cloud.bootstrap import CACHE_MOUNT_TAG, user_data

__all__ = ["CACHE_MOUNT_TAG", "cache_mount", "worker_user_data"]


def cache_mount(site):
    """The site's shared cache filesystem over virtiofs, else a directory on the boot disk."""
    return "virtiofs" if site.filesystem_id else "local"


def worker_user_data(model, revision, credentials, tls, site, *, canary_lane=False):
    return user_data(
        model, revision, credentials, tls, canary_lane=canary_lane, cache_mount=cache_mount(site)
    )
