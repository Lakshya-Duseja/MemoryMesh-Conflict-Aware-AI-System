"""Technology release and end-of-life (EOL) registry for MemoryMesh."""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from pydantic import BaseModel

from memorymesh.models import _ensure_utc
from memorymesh.storage import MemoryStore

_PRODUCT_ALIASES: dict[str, str] = {
    "py": "python",
    "python3": "python",
    "cpython": "python",
    "postgres": "postgresql",
    "postgre sql": "postgresql",
    "pg": "postgresql",
    "nodejs": "node.js",
    "node": "node.js",
    "golang": "go",
    "k8s": "kubernetes",
    "nextjs": "next.js",
}

_ENDOFLIFE_SLUG: dict[str, str] = {
    "python": "python",
    "postgresql": "postgresql",
    "node.js": "nodejs",
    "go": "go",
    "java": "oracle-jdk",
    "redis": "redis",
    "django": "django",
    "react": "react",
    "kubernetes": "kubernetes",
    "ubuntu": "ubuntu",
    "ruby": "ruby",
    "php": "php",
}

# Offline seed release & EOL calendar fallback when offline or endoflife.date is unreachable.
_OFFLINE_SEED: dict[str, list[dict[str, Any]]] = {
    "python": [
        {"cycle": "3.15", "releaseDate": "2026-10-01", "eol": "2031-10-31"},
        {"cycle": "3.14", "releaseDate": "2025-10-07", "eol": "2030-10-31"},
        {"cycle": "3.13", "releaseDate": "2024-10-07", "eol": "2029-10-31"},
        {"cycle": "3.12", "releaseDate": "2023-10-02", "eol": "2028-10-31"},
        {"cycle": "3.11", "releaseDate": "2022-10-24", "eol": "2027-10-31"},
        {"cycle": "3.10", "releaseDate": "2021-10-04", "eol": "2026-10-31"},
        {"cycle": "3.9", "releaseDate": "2020-10-05", "eol": "2025-10-31"},
        {"cycle": "3.8", "releaseDate": "2019-10-14", "eol": "2024-10-07"},
        {"cycle": "3.7", "releaseDate": "2018-06-27", "eol": "2023-06-27"},
        {"cycle": "2.7", "releaseDate": "2010-07-03", "eol": "2020-01-01"},
    ],
    "postgresql": [
        {"cycle": "19", "releaseDate": "2026-09-24", "eol": "2031-11-13"},
        {"cycle": "18", "releaseDate": "2025-09-25", "eol": "2030-11-14"},
        {"cycle": "17", "releaseDate": "2024-09-26", "eol": "2029-11-08"},
        {"cycle": "16", "releaseDate": "2023-09-14", "eol": "2028-11-09"},
        {"cycle": "15", "releaseDate": "2022-10-13", "eol": "2027-11-11"},
        {"cycle": "14", "releaseDate": "2021-09-30", "eol": "2026-11-12"},
        {"cycle": "13", "releaseDate": "2020-09-24", "eol": "2025-11-13"},
        {"cycle": "12", "releaseDate": "2019-10-03", "eol": "2024-11-14"},
    ],
    "node.js": [
        {"cycle": "26", "releaseDate": "2026-04-21", "eol": "2029-04-30"},
        {"cycle": "24", "releaseDate": "2025-05-06", "eol": "2028-04-30"},
        {"cycle": "22", "releaseDate": "2024-04-24", "eol": "2027-04-30"},
        {"cycle": "20", "releaseDate": "2023-04-18", "eol": "2026-04-30"},
        {"cycle": "18", "releaseDate": "2022-04-19", "eol": "2025-04-30"},
        {"cycle": "16", "releaseDate": "2021-04-20", "eol": "2023-09-11"},
    ],
    "go": [
        {"cycle": "1.26", "releaseDate": "2026-02-10", "eol": "2027-02-01"},
        {"cycle": "1.25", "releaseDate": "2025-08-12", "eol": "2026-08-01"},
        {"cycle": "1.24", "releaseDate": "2025-02-11", "eol": "2026-02-01"},
        {"cycle": "1.23", "releaseDate": "2024-08-13", "eol": "2025-08-01"},
        {"cycle": "1.22", "releaseDate": "2024-02-06", "eol": "2025-02-01"},
        {"cycle": "1.21", "releaseDate": "2023-08-08", "eol": "2024-08-01"},
        {"cycle": "1.20", "releaseDate": "2023-02-01", "eol": "2024-02-01"},
    ],
    "java": [
        {"cycle": "27", "releaseDate": "2026-09-15", "eol": "2027-03-01"},
        {"cycle": "25", "releaseDate": "2025-09-16", "eol": "2033-09-01"},
        {"cycle": "21", "releaseDate": "2023-09-19", "eol": "2031-09-01"},
        {"cycle": "17", "releaseDate": "2021-09-14", "eol": "2029-09-01"},
        {"cycle": "11", "releaseDate": "2018-09-25", "eol": "2026-01-01"},
    ],
    "redis": [
        {"cycle": "9", "releaseDate": "2026-05-01", "eol": "2029-05-01"},
        {"cycle": "8", "releaseDate": "2025-05-01", "eol": "2028-05-01"},
        {"cycle": "7.4", "releaseDate": "2024-07-29", "eol": "2027-07-29"},
        {"cycle": "7.2", "releaseDate": "2023-08-15", "eol": "2026-08-15"},
        {"cycle": "6.2", "releaseDate": "2021-02-22", "eol": "2024-02-22"},
    ],
    "django": [
        {"cycle": "6.0", "releaseDate": "2025-12-03", "eol": "2027-04-01"},
        {"cycle": "5.2", "releaseDate": "2025-04-02", "eol": "2028-04-01"},
        {"cycle": "5.1", "releaseDate": "2024-08-07", "eol": "2025-12-01"},
        {"cycle": "4.2", "releaseDate": "2023-04-03", "eol": "2026-04-01"},
        {"cycle": "3.2", "releaseDate": "2021-04-06", "eol": "2024-04-01"},
    ],
    "react": [
        {"cycle": "20", "releaseDate": "2026-01-15", "eol": False},
        {"cycle": "19", "releaseDate": "2024-12-05", "eol": False},
        {"cycle": "18", "releaseDate": "2022-03-29", "eol": False},
        {"cycle": "17", "releaseDate": "2020-10-20", "eol": "2022-03-29"},
    ],
    "typescript": [
        {"cycle": "6", "releaseDate": "2026-03-01", "eol": False},
        {"cycle": "5", "releaseDate": "2023-03-16", "eol": False},
        {"cycle": "4", "releaseDate": "2020-08-20", "eol": "2023-03-16"},
    ],
    "kubernetes": [
        {"cycle": "1.35", "releaseDate": "2026-04-15", "eol": "2027-06-28"},
        {"cycle": "1.34", "releaseDate": "2025-12-10", "eol": "2027-02-28"},
        {"cycle": "1.32", "releaseDate": "2024-12-11", "eol": "2026-02-28"},
        {"cycle": "1.31", "releaseDate": "2024-08-13", "eol": "2025-10-28"},
        {"cycle": "1.28", "releaseDate": "2023-08-15", "eol": "2024-10-28"},
    ],
    "kafka": [
        {"cycle": "4.1", "releaseDate": "2025-09-01", "eol": False},
        {"cycle": "4.0", "releaseDate": "2025-03-18", "eol": False},
        {"cycle": "3.8", "releaseDate": "2024-07-29", "eol": False},
        {"cycle": "3.7", "releaseDate": "2024-02-27", "eol": False},
    ],
    "ubuntu": [
        {"cycle": "26.04", "releaseDate": "2026-04-23", "eol": "2031-04-01"},
        {"cycle": "24.04", "releaseDate": "2024-04-25", "eol": "2029-05-31"},
        {"cycle": "22.04", "releaseDate": "2022-04-21", "eol": "2027-06-01"},
        {"cycle": "20.04", "releaseDate": "2020-04-23", "eol": "2025-05-31"},
    ],
}


def parse_version_tuple(raw: str) -> tuple[int, ...]:
    """Extract numeric version segments for comparison (e.g. '3.12.4' -> (3, 12, 4))."""
    nums = [int(p) for p in re.findall(r"\d+", str(raw))]
    return tuple(nums) if nums else (0,)


def _parse_iso_date(raw: Any) -> Optional[datetime]:
    if not raw or not isinstance(raw, str):
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


class RegistryCheckResult(BaseModel):
    """Result of checking a product/version against the TechRegistry."""

    product: str
    canonical_product: str
    version: str
    known_product: bool
    status: str  # valid | eol_warning | future_version_not_released | temporal_impossibility | unknown_product
    latest_version: Optional[str] = None
    release_date: Optional[str] = None
    eol_date: Optional[str] = None
    is_eol: bool = False
    source: str = "offline_seed"
    message: str = ""


class TechRegistry:
    """Release & EOL verification registry backed by endoflife.date + 24h SQLite cache + offline seed."""

    CACHE_TTL = timedelta(hours=24)

    def __init__(self, store: Optional[MemoryStore] = None, allow_network_sync: Optional[bool] = None) -> None:
        self.store = store
        self._mem_cache: dict[str, tuple[datetime, list[dict[str, Any]]]] = {}
        self._last_live_sync_at: Optional[datetime] = None
        if allow_network_sync is None:
            offline_flag = os.getenv("MEMORYMESH_OFFLINE_REGISTRY", "").lower() in ("1", "true", "yes")
            in_tests = "pytest" in sys.modules
            self.allow_network_sync = not offline_flag and not in_tests
        else:
            self.allow_network_sync = allow_network_sync

    @staticmethod
    def canonicalize_product(product: str) -> str:
        norm = re.sub(r"\s+", " ", product.strip().lower())
        return _PRODUCT_ALIASES.get(norm, norm)

    def get_cycles(self, product: str) -> tuple[list[dict[str, Any]], str]:
        """Return (cycles, source_label) with 24h cache and endoflife.date sync when enabled."""
        canon = self.canonicalize_product(product)
        now = datetime.now(timezone.utc)

        # 1. Check SQLite 24h cache if store exists
        if self.store is not None:
            cached = self.store.get_cached_registry(canon)
            if cached is not None:
                synced_iso, cycles = cached
                synced_dt = _parse_iso_date(synced_iso)
                if synced_dt and (now - synced_dt) < self.CACHE_TTL:
                    return self._merge_seed(canon, cycles), "sqlite_cache"

        # 2. Check in-memory 24h cache
        if canon in self._mem_cache:
            synced_dt, cycles = self._mem_cache[canon]
            if (now - synced_dt) < self.CACHE_TTL:
                return self._merge_seed(canon, cycles), "memory_cache"

        # 3. Try live endoflife.date sync if allowed & slug known
        slug = _ENDOFLIFE_SLUG.get(canon)
        if self.allow_network_sync and slug:
            fetched = self._fetch_endoflife(slug)
            if fetched:
                self._last_live_sync_at = now
                self._mem_cache[canon] = (now, fetched)
                if self.store is not None:
                    self.store.save_cached_registry(canon, now.isoformat(), fetched)
                return self._merge_seed(canon, fetched), "live"

        # 4. Offline seed fallback
        seed = _OFFLINE_SEED.get(canon, [])
        if seed:
            self._mem_cache[canon] = (now, seed)
        return list(seed), "offline_seed"

    @staticmethod
    def _merge_seed(canon: str, live_cycles: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Merge offline seed cycles so known baseline cycles are never missing even offline."""
        seed = _OFFLINE_SEED.get(canon, [])
        by_cycle: dict[str, dict[str, Any]] = {str(c.get("cycle", "")): c for c in seed}
        for c in live_cycles:
            cyc = str(c.get("cycle", ""))
            if cyc:
                by_cycle[cyc] = c
        return sorted(by_cycle.values(), key=lambda c: parse_version_tuple(str(c.get("cycle", "0"))), reverse=True)

    @staticmethod
    def _fetch_endoflife(slug: str) -> Optional[list[dict[str, Any]]]:
        url = f"https://endoflife.date/api/{slug}.json"
        req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "MemoryMesh/0.1"})
        try:
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if isinstance(data, list) and data:
                        return data
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            return None
        return None

    def last_synced_info(self) -> tuple[Optional[str], str]:
        """Return (last_live_sync_iso_or_none, source_label) cleanly without claiming offline seed is synced."""
        if "python" not in self._mem_cache and self.allow_network_sync:
            self.get_cycles("python")
        if self._last_live_sync_at is not None:
            return self._last_live_sync_at.isoformat(), "live"
        if self.store is not None:
            cached = self.store.get_cached_registry("python")
            if cached is not None:
                return cached[0], "live"
        return None, "offline_seed"

    def get_latest_released_version(
        self,
        product: str,
        as_of: Optional[datetime] = None,
    ) -> Optional[tuple[str, Optional[str], str]]:
        """Return (cycle_version, release_date_str, source_label) for the latest released version as of server date."""
        canon = self.canonicalize_product(product)
        cycles, source_label = self.get_cycles(canon)
        if not cycles:
            return None
        ref_dt = _ensure_utc(as_of) if as_of else datetime.now(timezone.utc)
        for c in cycles:
            rel_str = str(c.get("releaseDate")) if c.get("releaseDate") else None
            rel_dt = _parse_iso_date(rel_str)
            if rel_dt is None or rel_dt <= ref_dt:
                cyc = str(c.get("cycle", "")).strip()
                if cyc:
                    return cyc, rel_str, source_label
        top = cycles[0]
        cyc = str(top.get("cycle", "")).strip()
        return (cyc, str(top.get("releaseDate")) if top.get("releaseDate") else None, source_label) if cyc else None

    def check_version(
        self,
        product: str,
        version: str,
        event_time: Optional[datetime] = None,
        is_planned: bool = False,
    ) -> RegistryCheckResult:
        """Validate a product + version against known releases, release dates, and EOL status."""
        canon = self.canonicalize_product(product)
        cycles, source_label = self.get_cycles(canon)
        if not cycles:
            return RegistryCheckResult(
                product=product,
                canonical_product=canon,
                version=version,
                known_product=False,
                status="unknown_product",
                source=source_label,
                message=f"Product '{canon}' is not in TechRegistry; release history could not be verified.",
            )

        ver_nums = parse_version_tuple(version)
        # Compare using (major, minor) cycle precision
        ver_cycle = ver_nums[:2] if len(ver_nums) >= 2 else ver_nums[:1]
        latest_entry = cycles[0]
        latest_str = str(latest_entry.get("cycle", ""))
        latest_nums = parse_version_tuple(latest_str)
        latest_cycle = latest_nums[:2] if len(latest_nums) >= 2 else latest_nums[:1]

        # Match 2-part cycle first, fallback to major-only cycle (for products keyed by major e.g. Node 22, PostgreSQL 16)
        matched = next(
            (c for c in cycles if parse_version_tuple(str(c.get("cycle", ""))) == ver_cycle),
            None,
        )
        if matched is None:
            matched = next(
                (c for c in cycles if parse_version_tuple(str(c.get("cycle", "")))[:1] == ver_nums[:1]),
                None,
            )

        # 1. Exceeds latest known release
        if ver_cycle[: len(latest_cycle)] > latest_cycle and not (
            is_planned and ver_cycle[0] == latest_cycle[0] and (len(ver_cycle) == 1 or ver_cycle[1] <= latest_cycle[1] + 1)
        ):
            return RegistryCheckResult(
                product=product,
                canonical_product=canon,
                version=version,
                known_product=True,
                status="future_version_not_released",
                latest_version=latest_str,
                source=source_label,
                message=(
                    f"{canon.title()} {version} does not exist (exceeds latest known version {latest_str})."
                ),
            )

        ref_dt = _ensure_utc(event_time) if event_time else datetime.now(timezone.utc)
        rel_str = str(matched.get("releaseDate")) if matched and matched.get("releaseDate") else None
        eol_raw = matched.get("eol") if matched else None
        eol_str = str(eol_raw) if isinstance(eol_raw, str) else None
        rel_dt = _parse_iso_date(rel_str)
        eol_dt = _parse_iso_date(eol_str)

        # 2. Temporal impossibility: claimed event_time precedes actual release date by >30 days
        if rel_dt is not None and not is_planned and ref_dt < (rel_dt - timedelta(days=30)):
            return RegistryCheckResult(
                product=product,
                canonical_product=canon,
                version=version,
                known_product=True,
                status="temporal_impossibility",
                latest_version=latest_str,
                release_date=rel_str,
                eol_date=eol_str,
                source=source_label,
                message=(
                    f"Temporal impossibility: {canon.title()} {version} was released on {rel_str}, "
                    f"after claimed date {ref_dt.date().isoformat()}."
                ),
            )

        # 3. End-of-life warning
        is_eol = (eol_raw is True) or (eol_dt is not None and ref_dt > eol_dt)
        if is_eol:
            return RegistryCheckResult(
                product=product,
                canonical_product=canon,
                version=version,
                known_product=True,
                status="eol_warning",
                latest_version=latest_str,
                release_date=rel_str,
                eol_date=eol_str,
                is_eol=True,
                source=source_label,
                message=(
                    f"EOL warning: {canon.title()} {version} reached end-of-life"
                    + (f" on {eol_str}." if eol_str else ".")
                ),
            )

        return RegistryCheckResult(
            product=product,
            canonical_product=canon,
            version=version,
            known_product=True,
            status="valid",
            latest_version=latest_str,
            release_date=rel_str,
            eol_date=eol_str,
            is_eol=False,
            source=source_label,
            message=f"{canon.title()} {version} verified (latest known: {latest_str}).",
        )
