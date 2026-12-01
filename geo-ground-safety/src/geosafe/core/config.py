"""플랫폼 설정.

모든 비밀값(API Key)은 서버 환경변수에서만 읽는다. 프런트엔드로 키를 내보내지 않으며,
KIGAM WMS 타일도 백엔드 프록시(/api/v1/geology/wms)를 통해 제공한다.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache

DEFAULT_MODULES = (
    "sites",
    "coords",
    "kigam",
    "weather",
    "monitoring",
    "risk",
    "boring",
    "viz",
    "report",
    # AI 기능 모듈 (KIGAM AI 활용사례 전수조사 즉시 활용 4건)
    "joints",
    "landslide",
    "rockid",
    "geoprops",
)


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


@dataclass(frozen=True)
class Settings:
    # 외부 API
    kigam_api_key: str = ""
    kigam_base_url: str = "https://data.kigam.re.kr/openapi"
    kma_api_key: str = ""
    kma_base_url: str = "https://apis.data.go.kr/1360000/VilageFcstInfoService_2.0"

    # 모듈 토글
    modules: tuple[str, ...] = DEFAULT_MODULES

    # 좌표체계
    internal_crs: str = "EPSG:5186"  # Korea 2000 / Central Belt 2010 (m)
    display_crs: str = "EPSG:4326"  # WGS84 (lon, lat)

    # 신뢰성 (API 연동 상세 설계 §8)
    timeout_geology_s: float = 5.0
    timeout_weather_s: float = 3.0
    timeout_sensor_s: float = 2.0
    max_retries: int = 3
    cache_ttl_geology_s: int = 6 * 3600
    cache_ttl_weather_s: int = 600

    # 실시간
    rain_poll_seconds: int = 600

    # LLM 보조
    llm_provider: str = "none"
    llm_model: str = ""

    extra: dict[str, str] = field(default_factory=dict)

    @property
    def use_mock_kigam(self) -> bool:
        return not self.kigam_api_key

    @property
    def use_mock_kma(self) -> bool:
        return not self.kma_api_key

    @classmethod
    def from_env(cls) -> "Settings":
        mods = _env("GEOSAFE_MODULES")
        return cls(
            kigam_api_key=_env("GEOSAFE_KIGAM_API_KEY"),
            kigam_base_url=_env("GEOSAFE_KIGAM_BASE_URL", cls.kigam_base_url),
            kma_api_key=_env("GEOSAFE_KMA_API_KEY"),
            modules=tuple(m.strip() for m in mods.split(",") if m.strip()) if mods else DEFAULT_MODULES,
            internal_crs=_env("GEOSAFE_INTERNAL_CRS", cls.internal_crs),
            display_crs=_env("GEOSAFE_DISPLAY_CRS", cls.display_crs),
            rain_poll_seconds=int(_env("GEOSAFE_RAIN_POLL_SECONDS", "600") or 0),
            llm_provider=_env("GEOSAFE_LLM_PROVIDER", "none"),
            llm_model=_env("GEOSAFE_LLM_MODEL"),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()
