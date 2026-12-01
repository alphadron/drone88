"""GeoSafe — KIGAM 지오빅데이터 오픈플랫폼 기반 지반안전 기본계획 플랫폼.

패키지 구성
-----------
- ``geosafe.core``     : 설정, 공통 스키마, 모듈 레지스트리, 실시간 이벤트 버스, 저장소
- ``geosafe.modules``  : 기능별 독립 모듈 (sites, coords, kigam, weather, monitoring,
                         risk, boring, viz, report, + AI: joints, landslide, rockid, geoprops).
                         각 모듈은 ``MODULE`` 객체를 노출하며
                         설정(GEOSAFE_MODULES)으로 켜고 끌 수 있다.
- ``geosafe.ml``       : AI 모듈 공용 도구 (영상 입출력, 절대좌표 래스터, 성능지표, 모델 백엔드)
- ``geosafe.agents``   : AI Agent 인터페이스와 오케스트레이터
- ``geosafe.api``      : FastAPI 애플리케이션 조립
"""

__version__ = "0.2.0"
