"""기상청 단기예보 조회서비스(VilageFcstInfoService_2.0) 연동.

* 위경도(EPSG:4326) → 기상청 DFS 격자(nx, ny) 변환 (Lambert Conformal Conic, 5 km)
* 초단기실황(getUltraSrtNcst) RN1: 1시간 강수량
* 단기예보(getVilageFcst) PCP: 시간당 예상 강수량 → 향후 6시간 합산
"""

from __future__ import annotations

import math
import re
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

KST = timezone(timedelta(hours=9))

# DFS 격자 상수 (기상청 공식)
_RE, _GRID, _SLAT1, _SLAT2, _OLON, _OLAT, _XO, _YO = 6371.00877, 5.0, 30.0, 60.0, 126.0, 38.0, 43, 136


def latlon_to_grid(lat: float, lon: float) -> tuple[int, int]:
    d = math.pi / 180.0
    re = _RE / _GRID
    slat1, slat2, olon, olat = _SLAT1 * d, _SLAT2 * d, _OLON * d, _OLAT * d
    sn = math.log(math.cos(slat1) / math.cos(slat2)) / math.log(
        math.tan(math.pi * 0.25 + slat2 * 0.5) / math.tan(math.pi * 0.25 + slat1 * 0.5)
    )
    sf = math.tan(math.pi * 0.25 + slat1 * 0.5) ** sn * math.cos(slat1) / sn
    ro = re * sf / math.tan(math.pi * 0.25 + olat * 0.5) ** sn
    ra = re * sf / math.tan(math.pi * 0.25 + lat * d * 0.5) ** sn
    theta = lon * d - olon
    if theta > math.pi:
        theta -= 2 * math.pi
    if theta < -math.pi:
        theta += 2 * math.pi
    theta *= sn
    return int(ra * math.sin(theta) + _XO + 0.5), int(ro - ra * math.cos(theta) + _YO + 0.5)


def parse_pcp(v: str | float | None) -> float:
    """'강수없음', '1mm 미만', '30.0~50.0mm', '50.0mm 이상', '6.5' 등 → mm."""
    if v is None:
        return 0.0
    if isinstance(v, (int, float)):
        return max(float(v), 0.0)
    s = str(v).strip()
    if s in ("", "강수없음", "-", "0"):
        return 0.0
    if "미만" in s:
        return 0.5
    nums = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", s)]
    if not nums:
        return 0.0
    return nums[-1] if "~" in s else nums[0]


def nowcast_base(now: datetime) -> tuple[str, str]:
    """초단기실황: 매시 정각 자료가 HH:40 이후 제공."""
    t = now.astimezone(KST)
    if t.minute < 40:
        t -= timedelta(hours=1)
    return t.strftime("%Y%m%d"), t.strftime("%H00")


def village_base(now: datetime) -> tuple[str, str]:
    """단기예보 발표시각 02,05,08,11,14,17,20,23시 (+10분 후 제공)."""
    t = now.astimezone(KST) - timedelta(minutes=10)
    hours = [2, 5, 8, 11, 14, 17, 20, 23]
    cand = [h for h in hours if h <= t.hour]
    if not cand:
        t -= timedelta(days=1)
        h = 23
    else:
        h = cand[-1]
    return t.strftime("%Y%m%d"), f"{h:02d}00"


class KmaClient:
    def __init__(self, service_key: str, base_url: str, timeout_s: float = 3.0,
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.key = service_key
        self.base = base_url.rstrip("/")
        self.timeout = timeout_s
        self._transport = transport

    async def _items(self, op: str, base_date: str, base_time: str, nx: int, ny: int, rows: int) -> list[dict[str, Any]]:
        params = {"serviceKey": self.key, "pageNo": 1, "numOfRows": rows, "dataType": "JSON",
                  "base_date": base_date, "base_time": base_time, "nx": nx, "ny": ny}
        async with httpx.AsyncClient(timeout=self.timeout, transport=self._transport) as c:
            r = await c.get(f"{self.base}/{op}", params=params)
            r.raise_for_status()
            body = r.json()["response"]
        if body["header"]["resultCode"] != "00":
            raise RuntimeError(f"KMA {op} 오류: {body['header']}")
        return body["body"]["items"]["item"]

    async def hourly_observed_mm(self, lat: float, lon: float, now: datetime) -> float:
        nx, ny = latlon_to_grid(lat, lon)
        items = await self._items("getUltraSrtNcst", *nowcast_base(now), nx, ny, 10)
        return next((parse_pcp(i["obsrValue"]) for i in items if i["category"] == "RN1"), 0.0)

    async def forecast_6h_mm(self, lat: float, lon: float, now: datetime) -> float:
        nx, ny = latlon_to_grid(lat, lon)
        items = await self._items("getVilageFcst", *village_base(now), nx, ny, 400)
        t0 = now.astimezone(KST)
        total = 0.0
        for i in items:
            if i["category"] != "PCP":
                continue
            ft = datetime.strptime(i["fcstDate"] + i["fcstTime"], "%Y%m%d%H%M").replace(tzinfo=KST)
            if t0 < ft <= t0 + timedelta(hours=6):
                total += parse_pcp(i["fcstValue"])
        return total
