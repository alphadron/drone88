"""저장소 추상화.

MVP 는 in-memory 구현이며, 운영 단계에서 PostgreSQL/PostGIS(대지·지질·보링),
Time-series DB(강우·계측), Object Storage(보고서) 구현체로 교체한다
(API 연동 상세 설계 §7).
"""

from __future__ import annotations

from collections import defaultdict
from itertools import count
from typing import Any, Generic, TypeVar

T = TypeVar("T")


class Repository(Generic[T]):
    def __init__(self) -> None:
        self._items: dict[str, T] = {}

    def put(self, key: str, item: T) -> T:
        self._items[key] = item
        return item

    def get(self, key: str) -> T | None:
        return self._items.get(key)

    def list(self) -> list[T]:
        return list(self._items.values())

    def __contains__(self, key: str) -> bool:
        return key in self._items


class Store:
    """모듈들이 공유하는 저장소 묶음. 모듈은 자신의 컬렉션 이름을 사용한다."""

    def __init__(self) -> None:
        self._repos: dict[str, Repository[Any]] = defaultdict(Repository)
        self._seq: dict[str, count] = defaultdict(lambda: count(1))
        # 시계열 (site_id -> list)
        self.timeseries: dict[str, list[Any]] = defaultdict(list)
        # 감사로그
        self.audit: list[dict[str, Any]] = []

    def repo(self, name: str) -> Repository[Any]:
        return self._repos[name]

    def next_id(self, prefix: str, year: int) -> str:
        return f"{prefix}-{year}-{next(self._seq[prefix]):03d}"

    def log(self, action: str, **detail: Any) -> None:
        from .schemas import utcnow

        self.audit.append({"action": action, "at": utcnow().isoformat(), **detail})
