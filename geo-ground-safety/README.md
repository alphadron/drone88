# GeoSafe: 지반안전 기본계획 플랫폼

> **KIGAM 지오빅데이터 오픈플랫폼**의 지질도·지질주제도 Open API를 원천 데이터로 삼아
> **지질 분석 → 터파기·절토사면·강우 리스크 → 보링·토질조사 계획 → 안전관리계획 보고서**까지
> 하나의 흐름으로 처리하는 플랫폼의 기능별 모듈 뼈대입니다.

| 항목 | 내용 |
|---|---|
| 버전 | 0.2.0 (MVP 뼈대 + AI 기능 모듈 4종) |
| 언어·프레임워크 | Python 3.11+, FastAPI, pyproj, Shapely, folium(Leaflet) |
| 좌표 원칙 | 모든 입력은 CRS 명시 절대좌표, 분석은 **EPSG:5186**(m), 표출은 **EPSG:4326** |
| 실행 모드 | API Key가 없으면 mock 공급자로 동작하고, 키를 등록하면 실데이터로 자동 전환 |
| AI 모델 | 학습 가중치가 없으면 baseline(규칙·물리모델·반자동)으로 동작하고, `models/` 에 ONNX 를 두면 학습모델로 자동 전환 |
| 테스트 | `pytest` 47건 통과 (AI 모듈 18건 포함) |

---

## 1. 화면 예시

| 지반 리스크 맵 (`GET /api/v1/sites/{id}/map`) | 조사·안전관리계획 보고서 (`POST /reports?format=html`) |
|---|---|
| ![map](docs/images/demo_map.png) | ![report](docs/images/demo_report.png) |

지도에는 암종별 지질 폴리곤, 단층(적색 점선), 위험등급 색상의 대지 경계, 우선순위별 보링 위치가 표시되고,
우측 패널에 종합 위험도와 구성요소별 점수, 데이터 출처 경고가 요약됩니다.
보링 마커를 누르면 심도, 시험항목, 선정 사유, TM 좌표가 나타납니다.
(위 캡처는 배경지도 타일을 불러올 수 없는 환경에서 찍은 것이라 배경이 회색입니다.)

---

## 2. 아키텍처

```
┌──────────────────────── 사용자 (웹·모바일·드론 GCS) ────────────────────────┐
│ 대지 등록 · 지도 열람 · 리스크 분석 · 계획서 생성 · 실시간 알림(WebSocket)     │
└───────────────────────────────┬──────────────────────────────────────────────┘
                     FastAPI BFF (인증·캐시·오류처리 · API Key 서버 보관)
        ┌──────────────┬─────────┴────────┬───────────────┬──────────────┐
   [coords]        [kigam]            [weather]       [monitoring]     [sites]
   EPSG 변환·검증   WMS 프록시·WFS     기상청 실황·예보  IoT 계측·임계치  대지·공사개요
        └──────────────┴─────────┬────────┴───────────────┴──────────────┘
                   PlatformContext (services · EventBus · Store)
        ┌──────────────┬─────────┴────────┬───────────────┐
     [risk]         [boring]            [viz]          [report]
   터파기·사면·강우   보링 위치·심도·시험   리스크 맵       MD·HTML·GeoJSON
        └──────────────┴─────────┬────────┴───────────────┘
                         AI Agent 계층 (agents/)
   site_analysis · rain_watch · market_watch(월간) · rnd_agenda(주간)
```

### 설계 원칙

1. **기능별 모듈 분리.** 각 기능은 `src/geosafe/modules/<이름>/`에 독립 패키지로 두고 `MODULE` 객체 하나만 노출합니다.
   `GEOSAFE_MODULES` 환경변수로 켜고 끄며, 모듈끼리는 `ctx.services["이름"]`으로만 서로를 참조합니다(직접 import 결합 없음).
   모듈 순서는 `depends`로 자동 정렬되고, 필요한 모듈이 빠져 있으면 기동할 때 원인을 알려 줍니다.
2. **절대좌표.** 입력 도형은 반드시 `crs`를 가지며, 대한민국 범위를 벗어나거나 x/y 순서가 바뀐 입력은 거부합니다.
   거리·면적·버퍼 계산은 미터 단위 TM(EPSG:5186)에서만 하고, EPSG:3857은 타일 요청 용도로만 씁니다.
3. **실시간.** `EventBus`가 `rain.alert`, `sensor.alert`, `risk.updated` 이벤트를 발행하고 WebSocket으로 내보냅니다.
   강우는 백그라운드 폴러(기본 10분)가 등록된 모든 대지를 주기적으로 재평가합니다.
4. **설명 가능성과 검토.** 모든 분석 결과에 `provenance`(출처, 가정, 신뢰도, 모델버전, `review_required`)를 붙여
   자동 결과는 지반기술자 검토 전까지 "참고용 초안" 상태로 둡니다.
5. **신뢰성.** 외부 API는 타임아웃(지질 5초, 기상 3초), 지수 백오프 재시도(최대 3회), TTL 캐시를 거칩니다.
   KIGAM 장애 시에는 만료된 캐시를 `stale=true`로 제공하고 화면과 보고서에 "데이터 최신성 미확인"을 표시합니다.

---

## 3. 디렉터리 구조

```
geo-ground-safety/
├── src/geosafe/
│   ├── core/            config · schemas(정규화 스키마) · registry(플러그인) · events · store · geoterms
│   ├── modules/
│   │   ├── coords/      좌표계 카탈로그(4326·3857·5179·5185~5188), 변환·검증·TM 원점 추천
│   │   ├── sites/       대지 등록 (경계 → 내부 TM + WGS84 동시 저장, 면적·중심)
│   │   ├── kigam/       KIGAM 클라이언트(WMS URL·프록시, WFS), 레이어 카탈로그, 속성 정규화, mock
│   │   ├── weather/     기상청 DFS 격자 변환, 초단기실황·단기예보, 강우 경보·조치, 실시간 폴러
│   │   ├── monitoring/  계측 수집·임계치(warning/action) 판정·알림
│   │   ├── risk/        터파기·절토사면·강우 리스크 엔진 (요인별 가중합, 근거 노출)
│   │   ├── boring/      보링 계획 생성 (리스크 지점 우선 + 최원점 배치 + 기존 공 재사용)
│   │   ├── viz/         Leaflet 지반 리스크 맵
│   │   ├── report/      조사·안전관리계획 초안 (Markdown·HTML·GeoJSON)
│   │   ├── joints/      [AI] 암반 사진 절리선 자동 추출, 방향군·간격·RQD, 평면/쐐기/전도 운동학, SMR, 평사투영 (C31)
│   │   ├── landslide/   [AI] 산사태·절토사면 취약성 격자 (U-Net/가중지수 + 강우 무한사면 FS, 실시간 재평가) (G12)
│   │   ├── rockid/      [AI] 현장 사진 암석 판별 (YOLO ONNX / 반자동 + 확정 라벨 학습데이터 축적) (C30)
│   │   └── geoprops/    [AI] 결측 N값·Vs 추정 (RF 단계 추론), Vs30·KDS 지반분류, 추가 시추 권장 (C21)
│   ├── ml/              AI 공용: 영상 입출력(EXIF GPS), 절대좌표 래스터, 성능지표(IoU·AUC·R²), 모델 백엔드 탐색
│   ├── agents/          Agent 인터페이스, LLM 공급자(선택), 오케스트레이터, Agent 4종
│   └── api/app.py       FastAPI 조립 (create_app 팩토리)
├── tools/                 U-Net 학습·ONNX 내보내기(train_unet.py), 암석 YOLO 학습 절차(train_rockid_yolo.md)
├── examples/demo_site.py  엔드투엔드 시연
├── tests/                 단위·API·WebSocket·모듈 토글 테스트
└── docs/                  설계 문서, 화면 캡처
```

---

## 4. 빠른 시작

```bash
cd geo-ground-safety
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env            # 키가 없으면 mock 모드로 동작

# 시연: out/ 에 지도, 보고서, GeoJSON, 주간회의 안건 생성
python examples/demo_site.py

# API 서버 (Swagger: http://localhost:8000/docs)
uvicorn geosafe.api.app:create_app --factory --reload

# 테스트
pytest -q
```

### 실데이터로 전환

| 환경변수 | 발급처 | 효과 |
|---|---|---|
| `GEOSAFE_KIGAM_API_KEY` | KIGAM 지오빅데이터 오픈플랫폼, My데이터 → 오픈API 신청 | 지질도 WFS 조회, WMS 타일 프록시 활성화 |
| `GEOSAFE_KMA_API_KEY` | 공공데이터포털, 기상청 단기예보 조회서비스 | 실시간 강우 경보, 백그라운드 폴링 |

> ⚠️ KIGAM 레이어명과 속성 필드명은 API 승인 후 매뉴얼로 확정해야 합니다. `modules/kigam/layers.py` 한 파일만
> 고치면 되도록 분리해 두었고(`confirmed=False` 표시), 미확정 항목은 주간회의 안건 Agent가 자동으로 안건에 올립니다.

---

## 5. 주요 API

| API | Method | 목적 |
|---|---|---|
| `/api/v1/sites` | POST | 대지 등록 (경계 GeoJSON + `crs`, 공사개요) |
| `/api/v1/sites/{id}/geology?buffer_m=300` | GET | KIGAM 지질 조회와 요약 (주 암종, 지질경계 통과, 최근접 단층) |
| `/api/v1/geology/wms` | GET | KIGAM WMS 타일 프록시 (브라우저에 키를 노출하지 않음) |
| `/api/v1/sites/{id}/risk` | POST | 터파기·절토사면·강우 리스크 점수, 등급, 요인, 조치 |
| `/api/v1/sites/{id}/borings/plan` | POST | 보링 위치(TM·WGS84), 심도, 시험항목 초안 |
| `/api/v1/sites/{id}/rain/alerts` | GET | 강우 경보 (GREEN·YELLOW·ORANGE·RED)와 현장 조치 |
| `/api/v1/sites/{id}/monitoring` | POST | 계측값 등록, 임계치 판정, 알림 |
| `/api/v1/sites/{id}/map` | GET | 지반 리스크 맵 (HTML) |
| `/api/v1/sites/{id}/reports?format=html\|md\|geojson` | POST | 조사·안전관리계획 보고서 |
| `/ws/sites/{id}/events` | WS | 실시간 이벤트 스트림 |
| `/api/v1/agents`, `/api/v1/agents/{name}/run` | GET/POST | Agent 목록과 실행 |
| `/api/v1/coords/transform` | POST | 좌표 일괄 변환 |
| `/api/v1/joints/extract` | POST | [AI] 암반 사진 → 절리 트레이스·방향군·간격·P21·RQD·오버레이 (정사영상이면 EPSG:5186 선형) |
| `/api/v1/joints/kinematics` | POST | [AI] 사면·절리 방향 → 평면/쐐기/전도 판정, SMR, 평사투영 SVG |
| `/api/v1/joints/plane-fit` | POST | [AI] 드론 점군에서 고른 절리면 점(EPSG:5186+표고) → 경사/경사방향 |
| `/api/v1/sites/{id}/landslide` | POST/GET | [AI] 사면 취약성 격자·등급 분포·최소 FS·취약 지점(절대좌표), AUC 검증 |
| `/api/v1/sites/{id}/landslide/overlay.png` | GET | [AI] 취약성 컬러 오버레이 (헤더에 WGS84 범위) |
| `/api/v1/rockid/classify` · `/feedback` · `/dataset` | POST/GET | [AI] 암석 판별(상위 3 후보·지질도 대조) → 확정 → 학습데이터 축적 |
| `/api/v1/sites/{id}/geoprops/impute` | POST | [AI] 결측 N값·Vs·φ 추정, 공별 Vs30·지반분류, 추가 시추 권장 위치 |

---

## 6. 분석 로직 요약

### 6.1 리스크 엔진 (`modules/risk/engine.py`)
점수는 `100 × Σ(가중치 × 요인값[0‥1]) / Σ가중치`로 계산하고, 등급은 LOW(<40), MEDIUM(<65), HIGH(<85), VERY_HIGH로 나눕니다.

| 위험 유형 | 요인 (가중치) |
|---|---|
| 터파기 붕괴 | 굴착심도 (0.30), 지하수위와 굴착저면 관계 (0.20), 지질경계·연약층 (0.20), 단층 근접 50~500 m (0.15), 인접 구조물·매설물 (0.15) |
| 절토사면 붕괴 | 사면고 (0.25), 경사각 30~60° (0.25), 불연속면 (0.20), 풍화층 (0.15), 배수·지하수 (0.15) |
| 강우 유발 붕괴 | 설계강우 빈도 (0.30), 실시간 경보 (0.15), 사면 노출 (0.20), 침투 취약 지층 (0.15), 개착면 (0.10), 배수 미확정 (0.10) |

종합 점수는 `0.6 × 최대 + 0.4 × 평균`입니다. 가중치는 초기 가정값이며, `Scorer` 인터페이스를 그대로 유지한 채
보링·계측 데이터로 학습한 ML 모델로 바꿀 수 있습니다. 절토사면이 1:1.5보다 급하고 높이가 1 m 이상이면
옹벽 등 구조 안전검토 대상으로 자동 표시합니다.

### 6.2 보링 계획 (`modules/boring/planner.py`)
* 공수는 `ceil(면적 / 격자간격²)`(기본 30 m)에서 출발해 리스크 지점만큼 보정하고, 최소·최대 공수 안에서 정합니다.
* 지질경계 통과 구간, 단층 최근접점, 사면 상단을 HIGH로, 대지 모서리를 MEDIUM으로, 격자점을 LOW로 두고 최원점 방식으로 배치합니다.
* 심도는 `굴착심도 + max(5 m, 0.5 × 굴착심도)`이며 최소 10 m입니다. 풍화·연약층이면 +2 m, 단층 인접이면 +3 m를 더하고, 사면 상단은 사면고의 1.5배 이상으로 잡습니다.
* 재사용 반경(기본 15 m) 안에 심도가 충분한 기존 보링이 있으면 신규 공을 생략합니다.

### 6.3 강우 경보 (`modules/weather/alerts.py`)
| 경보 | 시간강우 / 24h 누적 / 6h 예보 (mm) | 주요 조치 |
|---|---|---|
| YELLOW | 10 / 60 / 30 | 배수로·집수정 점검, 비닐보양 확인 |
| ORANGE | 30 / 120 / 60 | 사면·굴착면 출입통제, 계측 주기 단축 |
| RED | 50 / 200 / 100 | 작업 중지·대피, 강우 후 점검 전 재작업 금지 |

세 값 중 하나라도 기준을 넘으면 해당 등급이 됩니다. 기준값은 현장 또는 지자체 기준으로 보정해야 합니다.

---

## 7. AI Agent

| Agent | 주기 | 역할 |
|---|---|---|
| `site_analysis` | 수동 | 지질 조회, (AI) 사면 취약성·물성 추정, 리스크, 보링계획, 보고서를 순서대로 실행. 비활성 모듈 단계는 `skipped`로 표시 |
| `geotech_ai` | 수동·현장 업로드 시 | **현장 AI 판독**: 사면 취약성 → 절리 추출·운동학 → 암석 판별 → 결측 물성 → 리스크 재평가, 확인 필요 항목 목록화 |
| `rain_watch` | 10분 | 전체 대지 강우 경보를 평가하고 ORANGE 이상 대지를 보고 |
| `market_watch` | 매월 1일 09:00 | 국내외 유사 플랫폼 8곳(국토지반정보, JIS, BGS, USGS, GSJ, GA, OpenGround, HoleBASE) 동향 보고 양식. 웹 조사는 주입형 `fetcher`로 연결 |
| `rnd_agenda` | 매주 월 09:00 | 플랫폼 상태(mock 사용, 미확정 레이어, 비활성 모듈)를 점검해 주간회의 안건 자동 작성 |

LLM은 선택 사항입니다. 기본값은 `NullLLM`(템플릿 기반, 결정론적)이고, `GEOSAFE_LLM_PROVIDER=anthropic`과
`GEOSAFE_LLM_MODEL`을 지정하면 요약과 초안 작성에 LLM을 씁니다. 새 Agent는 `Agent`를 상속해
`agents/__init__.py`의 `AGENT_CLASSES`에 추가하면 됩니다.

---

## 7A. AI 기능 모듈 (KIGAM AI 활용사례 전수조사 즉시 활용 4건)

| 화면 | |
|---|---|
| ![ai map](docs/images/demo_map_ai.png) | ![ai report](docs/images/demo_report_ai.png) |

지도에는 사면 취약성 오버레이와 취약 지점(▲), 절리 촬영 지점(J), 암석 판별 지점(R), 물성 추정 시추공(회색), 추가 시추 권장(+)이
표시되고 우측 패널에 'AI 현장판독' 요약이 붙습니다. 보고서에는 6장(6.1~6.4)으로 결과표, 절리 오버레이, 평사투영이 들어갑니다.

| 기능 (원 사례) | 모듈 | 학습 가중치 없을 때 (1차) | 학습모델 전환 | 자체 검증 (합성 데이터) | 원 사례 기준선 |
|---|---|---|---|---|---|
| 절리선 자동 추출 (C31 R-DoGAN) | `joints` | Hessian 능선 + DoG + 반복 Hough | `models/joints_seg.onnx` | IoU 0.73, 정밀도 1.00, 재현율 0.98 | IoU 0.453 |
| 산사태 취약성 (G12 Modified U-Net) | `landslide` | 퍼지 가중지수(AHP 가정) + 무한사면 FS×강우 | `models/landslide_unet.onnx` | 단순 DEM AUC > 0.7 (검증 경로 확인용) | 미공개 |
| 현장 암석 판별 (C30 YOLOv5) | `rockid` | 설명형 특징 규칙 + 확인 라벨 kNN (반자동) | `models/rockid_yolo.onnx` / `.pt` / Roboflow | 6종 합성 29/30 (실사진 성능 아님) | mAP 0.81 |
| 결측 지반물성 (C21 S파 추론) | `geoprops` | RandomForest(절대표고 특성) + 경험식 | (같은 모듈, 자료 축적 시 자동) | N값 공 단위 CV R² 0.71 | DT R² 0.98 |

> 합성 데이터 수치는 알고리즘·코드 경로 검증용이며 실제 현장 성능이 아닙니다. 실제 검증은 KIGAM 암반·암석 사진 DOI 데이터셋과
> 자체 드론·코어 사진으로 하고, 결과는 주간회의 안건(`rnd_agenda`)으로 자동 보고됩니다. 세부 설계·한계·일정은
> [docs/ai-modules.md](docs/ai-modules.md)를 참고하세요.

---

## 8. 모듈 추가·삭제 방법

```python
# src/geosafe/modules/drone_dem/__init__.py  (예: 드론 DEM 기반 사면경사 분석)
from geosafe.core.registry import FeatureModule, PlatformContext

class DroneDemModule(FeatureModule):
    name = "drone_dem"
    title = "드론 DEM 사면경사·배수 분석"
    depends = ("coords", "sites")

    def setup(self, ctx: PlatformContext) -> None:
        ctx.services["dem"] = ...          # 서비스 등록 → 다른 모듈·Agent 가 사용

    def router(self, ctx): ...             # 선택: REST 엔드포인트

MODULE = DroneDemModule()
```
`GEOSAFE_MODULES=...,drone_dem`처럼 이름을 추가하면 끝입니다. 삭제는 목록에서 이름을 빼면 됩니다.

---

## 9. 로드맵

| 단계 | 내용 |
|---|---|
| v0.1 | 모듈 뼈대, mock 기반 엔드투엔드, 규칙 기반 리스크와 보링 계획, 지도와 보고서, Agent 4종 |
| **v0.2 (현재)** | AI 기능 모듈 4종(절리·산사태·암석·물성), 현장 AI 판독 Agent, 학습모델 자동 전환(ONNX), 강우 실시간 취약성 재평가 |
| v0.2 | KIGAM 키 연동과 레이어·필드 확정, 기상청 실연동, PostGIS 및 시계열 DB 저장소, 인증(JWT·RBAC) |
| v0.3 | 드론 정사영상·DEM 모듈(사면경사·집수구역·배수경로), 국토지반정보 시추공 연계, DOCX·PDF 보고서 |
| v0.4 | 계측 데이터 기반 ML 리스크 모델, 강우 임계 학습, 3D 지반모델과 디지털트윈 연계 |

사업화 연계 방안은 [docs/business.md](docs/business.md)에 정리했습니다.

---

> **면책.** 이 플랫폼의 자동 분석 결과는 참고용 초안입니다. 최종 보링 위치·심도·시험항목·안전대책은
> 지반기술자와 안전관리자의 검토와 승인을 거쳐야 합니다. KIGAM 데이터는 이용약관에 따라 출처를 표기하고 재배포 제한을 지킵니다.
