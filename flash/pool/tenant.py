"""One pool session's private training state and its GPU / pinned-CPU / disk paging.

Everything a session owns lives here: its adapter tensors, optimizer (and its state), pending
gradients, its own RNG, step/version counters and algorithm state. Paging moves exactly these
tensors and nothing else, bit for bit, so a paged-in session continues as if it never left.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

GPU, CPU, DISK = "gpu", "cpu", "disk"


@dataclass
class Tenant:
    session_id: str
    org_id: str
    lora_rank: int
    lora_alpha: float
    optimizer_name: str
    seed: int
    adapter: object
    optimizer: object
    generator: object  # torch.Generator on CPU: per-session sampling seeds
    location: str = GPU
    step: int = 0
    version: int = 0
    pending_backward: int = 0
    algorithm_state: dict = field(default_factory=dict)
    closed: bool = False
    last_used: float = field(default_factory=time.monotonic)
    disk_path: Path | None = None
    # sampler bookkeeping: the adapter version vLLM last loaded for this session.
    sampler_version: int | None = None
    sampler_lora_id: int | None = None

    def parameters(self):
        return list(self.adapter.parameters())

    def state_tensors(self):
        """Every tensor the session owns besides its parameters: grads and optimizer state."""
        for parameter in self.parameters():
            if parameter.grad is not None:
                yield parameter.grad
        for state in self.optimizer.state.values():
            for value in state.values():
                if hasattr(value, "is_cuda") and value.dim() > 0:
                    yield value

    def __post_init__(self):
        # AdamW keeps two moments; grads appear on the first backward. Budget for all of them
        # up front so admission never discovers a session's real size mid-cycle. Fixed at
        # creation: a disk-paged tenant's tensors are empty, but it needs this much to return.
        self._budget = self.adapter.nbytes() * 4

    def nbytes(self):
        """Budgeted resident bytes: parameters, their grads and optimizer state."""
        return self._budget


def _move(tensor, device, pin):
    import torch

    if device == "cpu":
        pin = pin and torch.cuda.is_available()
        out = torch.empty(tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=pin)
        out.copy_(tensor, non_blocking=pin)
        return out
    return tensor.to(device, non_blocking=True)


def move_tenant(tenant, device, *, pin=True):
    """Move parameters, grads and optimizer state in place (same Python objects)."""
    import torch

    for parameter in tenant.parameters():
        grad = parameter.grad
        parameter.data = _move(parameter.data, device, pin)
        if grad is not None:
            parameter.grad = _move(grad, device, pin)
    for state in tenant.optimizer.state.values():
        for key, value in list(state.items()):
            # AdamW's scalar "step" tensor stays on CPU, as torch keeps it (capturable=False).
            if isinstance(value, torch.Tensor) and value.dim() > 0:
                state[key] = _move(value, device, pin)
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def page_to_disk(tenant, directory):
    """Write the session's tensors to one file and release them; CPU or GPU source."""
    import torch

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{tenant.session_id}.pt"
    staging = path.with_suffix(".tmp")
    params = tenant.parameters()
    torch.save(
        {
            "parameters": [p.detach().cpu() for p in params],
            "grads": [None if p.grad is None else p.grad.cpu() for p in params],
            "optimizer": tenant.optimizer.state_dict(),
        },
        staging,
    )
    staging.replace(path)
    for parameter in params:
        parameter.grad = None
        parameter.data = torch.empty(0, dtype=parameter.dtype)
    tenant.optimizer.state.clear()
    tenant.disk_path = path
    tenant.location = DISK


def page_from_disk(tenant, device):
    import torch

    saved = torch.load(tenant.disk_path, map_location="cpu", weights_only=True)
    params = tenant.parameters()
    for parameter, value, grad in zip(params, saved["parameters"], saved["grads"], strict=True):
        parameter.data = value.to(device)
        parameter.grad = None if grad is None else grad.to(device)
    # load_state_dict casts state onto each parameter's (now restored) device.
    tenant.optimizer.load_state_dict(saved["optimizer"])
    tenant.disk_path.unlink(missing_ok=True)
    tenant.disk_path = None
    tenant.location = GPU if str(device).startswith("cuda") else CPU


class Pager:
    """LRU residency: GPU up to ``gpu_bytes``, pinned CPU up to ``cpu_bytes``, then disk."""

    def __init__(self, *, device, gpu_bytes, cpu_bytes, directory):
        self.device = device
        self.gpu_bytes = gpu_bytes
        self.cpu_bytes = cpu_bytes
        self.directory = Path(directory)
        self.page_seconds = []

    def _used(self, tenants, location):
        return sum(t.nbytes() for t in tenants if t.location == location)

    def fits(self, tenant):
        return tenant.nbytes() <= self.gpu_bytes

    def admit(self, needed, tenants):
        """Make ``needed`` resident on the GPU, paging others out LRU-first.

        Returns the subset of ``needed`` (in order) that fit; the rest wait for a later cycle.
        """
        admitted, budget = [], self.gpu_bytes
        for tenant in needed:
            if tenant.nbytes() <= budget:
                admitted.append(tenant)
                budget -= tenant.nbytes()
        keep = {id(t) for t in admitted}
        resident = sorted(
            (t for t in tenants if t.location == GPU and id(t) not in keep),
            key=lambda t: t.last_used,
        )
        in_use = self._used(tenants, GPU) - sum(t.nbytes() for t in admitted if t.location == GPU)
        for victim in resident:
            if in_use <= budget:
                break
            self.page_out(victim, tenants)
            in_use -= victim.nbytes()
        for tenant in admitted:
            self.page_in(tenant)
        return admitted

    def page_out(self, tenant, tenants):
        start = time.monotonic()
        cpu_used = self._used(tenants, CPU)
        if cpu_used + tenant.nbytes() <= self.cpu_bytes:
            move_tenant(tenant, "cpu")
            tenant.location = CPU
        else:
            page_to_disk(tenant, self.directory)
        self.page_seconds.append(time.monotonic() - start)
        self._spill(tenants)

    def _spill(self, tenants):
        """Keep pinned CPU within budget by moving the least recently used to disk."""
        on_cpu = sorted((t for t in tenants if t.location == CPU), key=lambda t: t.last_used)
        used = sum(t.nbytes() for t in on_cpu)
        for tenant in on_cpu:
            if used <= self.cpu_bytes:
                break
            page_to_disk(tenant, self.directory)
            used -= tenant.nbytes()

    def page_in(self, tenant):
        if tenant.location == GPU:
            return
        start = time.monotonic()
        if tenant.location == DISK:
            page_from_disk(tenant, self.device)
        else:
            move_tenant(tenant, self.device)
        tenant.location = GPU
        self.page_seconds.append(time.monotonic() - start)
