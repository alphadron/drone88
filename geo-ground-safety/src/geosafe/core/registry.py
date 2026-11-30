"""기능 모듈 레지스트리 — 플러그인 구조의 핵심.

새 기능을 추가하려면 ``geosafe/modules/<name>/__init__.py`` 에 ``MODULE`` 객체
(``FeatureModule`` 하위 클래스 인스턴스)를 노출하고 ``GEOSAFE_MODULES`` 에 이름을 추가한다.
삭제는 목록에서 이름을 빼거나 폴더를 지우면 된다. 다른 모듈은 서비스를
``ctx.services`` 에서 이름으로 조회하므로 직접 import 결합이 없다.
"""

from __future__ import annotations

import importlib
import logging
from abc import ABC
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from fastapi import APIRouter

from .config import Settings
from .events import EventBus
from .store import Store

log = logging.getLogger("geosafe.registry")


@dataclass
class PlatformContext:
    settings: Settings
    bus: EventBus = field(default_factory=EventBus)
    store: Store = field(default_factory=Store)
    services: dict[str, Any] = field(default_factory=dict)
    modules: dict[str, "FeatureModule"] = field(default_factory=dict)

    def service(self, name: str) -> Any:
        try:
            return self.services[name]
        except KeyError as e:  # pragma: no cover - 메시지 명확화
            raise LookupError(
                f"서비스 '{name}' 가 없습니다. 해당 모듈이 GEOSAFE_MODULES 에 활성화되어 있는지 확인하세요."
            ) from e

    def has(self, name: str) -> bool:
        return name in self.services


class FeatureModule(ABC):
    """모든 기능 모듈의 기반 클래스."""

    name: str = ""
    title: str = ""
    version: str = "0.1.0"
    depends: tuple[str, ...] = ()

    def setup(self, ctx: PlatformContext) -> None:
        """서비스 객체 생성 및 ``ctx.services`` 등록."""

    def router(self, ctx: PlatformContext) -> "APIRouter | None":
        return None

    def agent_tools(self, ctx: PlatformContext) -> dict[str, Callable[..., Any]]:
        """Agent 가 호출할 수 있는 도구(함수) 목록."""
        return {}

    async def startup(self, ctx: PlatformContext) -> None:
        """백그라운드 작업(실시간 폴링 등) 시작."""

    async def shutdown(self, ctx: PlatformContext) -> None:
        """자원 해제."""

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "title": self.title, "version": self.version, "depends": list(self.depends)}


class ModuleLoadError(RuntimeError):
    pass


def load_modules(ctx: PlatformContext, names: tuple[str, ...] | None = None) -> list[FeatureModule]:
    """설정된 모듈을 import → 의존성 위상정렬 → setup 순으로 적재한다.

    목록 순서와 무관하게 ``depends`` 에 따라 자동 정렬되며, 비활성 모듈에 의존하면 명확한 오류를 낸다.
    """
    names = tuple(dict.fromkeys(names or ctx.settings.modules))
    found: dict[str, FeatureModule] = {}
    for name in names:
        try:
            pkg = importlib.import_module(f"geosafe.modules.{name}")
        except ModuleNotFoundError as e:
            raise ModuleLoadError(f"모듈 '{name}' 를 찾을 수 없습니다: {e}") from e
        mod: FeatureModule | None = getattr(pkg, "MODULE", None)
        if not isinstance(mod, FeatureModule):
            raise ModuleLoadError(f"geosafe.modules.{name} 에 MODULE(FeatureModule) 이 없습니다.")
        missing = [d for d in mod.depends if d not in names]
        if missing:
            raise ModuleLoadError(f"모듈 '{name}' 는 {missing} 모듈이 필요합니다. GEOSAFE_MODULES 에 추가하세요.")
        found[name] = type(mod)()  # 앱 인스턴스마다 새 모듈 객체 (상태 격리)

    loaded: list[FeatureModule] = []
    visiting: set[str] = set()

    def visit(n: str) -> None:
        if n in ctx.modules:
            return
        if n in visiting:
            raise ModuleLoadError(f"모듈 순환 의존: {n}")
        visiting.add(n)
        for d in found[n].depends:
            visit(d)
        found[n].setup(ctx)
        ctx.modules[n] = found[n]
        loaded.append(found[n])
        log.info("module loaded: %s v%s", n, found[n].version)

    for n in names:
        visit(n)
    return loaded
