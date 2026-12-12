"""Bounded in-memory sliding-window rate limiter and client IP extraction."""

from __future__ import annotations

import ipaddress
import math
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Sequence

from fastapi import Request

from documind.core.logging import get_logger

logger = get_logger(__name__)

Network = ipaddress.IPv4Network | ipaddress.IPv6Network
_missing_trusted_cidrs_warned = False


def _normalize_ip(raw: str | None) -> str | None:
    if not raw:
        return None
    candidate = raw.strip()
    if not candidate:
        return None
    try:
        return str(ipaddress.ip_address(candidate))
    except ValueError:
        return None


def _parse_trusted_networks(cidrs: Sequence[str]) -> tuple[Network, ...]:
    networks: list[Network] = []
    for cidr in cidrs:
        try:
            networks.append(ipaddress.ip_network(cidr, strict=False))
        except ValueError:
            continue
    return tuple(networks)


def _is_trusted_proxy(ip: str | None, networks: Sequence[Network]) -> bool:
    if ip is None:
        return False
    try:
        address = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return any(network.version == address.version and address in network for network in networks)


def _resolve_forwarded_for(request: Request, networks: Sequence[Network]) -> str | None:
    """Resolve X-Forwarded-For right-to-left, skipping trusted proxy hops.

    The rightmost entry is the peer seen by the nearest proxy. Walking leftwards
    means attacker-prepended values are only considered after the real client hop.
    """
    raw = request.headers.get("x-forwarded-for")
    if not raw:
        return None
    hops = raw.split(",")
    for hop in reversed(hops):
        parsed = _normalize_ip(hop)
        if parsed is None:
            # Do not trust anything further left of a malformed hop.
            return None
        if not _is_trusted_proxy(parsed, networks):
            return parsed
    # Every hop is a trusted proxy; the leftmost entry is the original peer.
    return _normalize_ip(hops[0]) if hops else None


def extract_client_ip(
    request: Request,
    *,
    trust_proxy_headers: bool = False,
    trusted_proxy_cidrs: Sequence[str] = (),
) -> str:
    """Return validated client IP, trusting proxy headers only from configured proxies."""
    peer_ip = _normalize_ip(request.client.host if request.client is not None else None)
    if trust_proxy_headers:
        networks = _parse_trusted_networks(trusted_proxy_cidrs)
        if not networks:
            global _missing_trusted_cidrs_warned
            if not _missing_trusted_cidrs_warned:
                logger.warning(
                    "trust_proxy_headers_enabled_without_trusted_proxy_cidrs",
                    detail="proxy headers ignored; configure TRUSTED_PROXY_CIDRS",
                )
                _missing_trusted_cidrs_warned = True
        elif _is_trusted_proxy(peer_ip, networks):
            forwarded = _resolve_forwarded_for(request, networks)
            if forwarded is not None:
                return forwarded
            real_ip = _normalize_ip(request.headers.get("x-real-ip"))
            if real_ip is not None:
                return real_ip

    return peer_ip or "unknown"


class BoundedSlidingWindowLimiter:
    """Thread-safe, LRU-bounded in-memory sliding-window rate limiter."""

    def __init__(
        self,
        *,
        max_keys: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_keys < 1:
            msg = "max_keys must be >= 1"
            raise ValueError(msg)
        self._max_keys = max_keys
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: OrderedDict[str, deque[float]] = OrderedDict()

    def __len__(self) -> int:
        with self._lock:
            return len(self._buckets)

    def _prune_bucket(self, bucket: deque[float], cutoff: float) -> None:
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

    def _evict_for_new_key(self, now: float, window_seconds: int) -> None:
        if len(self._buckets) < self._max_keys:
            return
        cutoff = now - window_seconds
        expired_keys: list[str] = []
        for k, dq in self._buckets.items():
            self._prune_bucket(dq, cutoff)
            if not dq:
                expired_keys.append(k)
            if len(self._buckets) - len(expired_keys) < self._max_keys:
                break
        for k in expired_keys:
            self._buckets.pop(k, None)
        while len(self._buckets) >= self._max_keys:
            self._buckets.popitem(last=False)

    def check_and_consume(
        self,
        rules: Sequence[tuple[str, int, int]],
    ) -> int | None:
        """Atomically evaluate `(key, limit, window_seconds)` rules.

        Returns `None` when allowed (recording one hit per active rule), or a positive
        `retry_after` seconds integer when any rule is exceeded (recording no new hits).
        Rules with `limit <= 0` are treated as disabled.
        """
        active_rules = [(k, limit, win) for k, limit, win in rules if limit > 0 and win > 0]
        if not active_rules:
            return None

        now = self._clock()
        with self._lock:
            max_retry_after: int | None = None
            for key, limit, window_seconds in active_rules:
                bucket = self._buckets.get(key)
                if bucket is None:
                    continue
                self._prune_bucket(bucket, now - window_seconds)
                if not bucket:
                    self._buckets.pop(key, None)
                    continue
                if len(bucket) >= limit:
                    wait_secs = max(1, math.ceil(bucket[0] + window_seconds - now))
                    max_retry_after = (
                        wait_secs if max_retry_after is None else max(max_retry_after, wait_secs)
                    )
                    self._buckets.move_to_end(key)

            if max_retry_after is not None:
                return max_retry_after

            for key, _limit, window_seconds in active_rules:
                bucket = self._buckets.get(key)
                if bucket is None:
                    self._evict_for_new_key(now, window_seconds)
                    bucket = deque()
                    self._buckets[key] = bucket
                else:
                    self._buckets.move_to_end(key)
                bucket.append(now)

            return None
