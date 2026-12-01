---
name: geology-site-report
description: Use when asked to write a Korean ground/geology report (지반·지질 분석 보고서, 착수 전 지질검토) for a construction site from KIGAM geological map data, including lithology, faults, weathering profile, groundwater, geotechnical parameters, hazards and site-investigation recommendations, using the GeoSafe platform's geo_expert module.
---

# 지질도 기반 지반·지질 보고서 작성 (GeoSafe geo_expert)

이 스킬은 GeoSafe 플랫폼(`alphadron/drone88` 의 `geo-ground-safety/`)의 `geo_expert` 모듈을 써서
30년 경력 지질기술자 수준의 착수 전 지질검토 보고서를 만든다. 숫자는 엔진이 만들고, Claude는 검토·서술·질의응답을 맡는다.

## 1. 입력 확인
다음이 없으면 사용자에게 한 번에 묻는다.
- 대지 경계 좌표와 좌표계(EPSG). 반드시 절대좌표. 주소만 있으면 좌표 확보부터 한다.
- 공사 개요: 굴착심도, 지하층수, 절토사면(높이·구배·경사방향), 인접 구조물·매설물 유무
- (있으면) 불연속면 자료(경사/경사방향), 실측 지하수위, 기존 시추자료

## 2. 실행
```bash
cd geo-ground-safety && pip install -e ".[dev]"
uvicorn geosafe.api.app:create_app --factory --port 8000 &
# 대지 등록 → 해석 → 보고서
curl -s -X POST localhost:8000/api/v1/sites -H 'content-type: application/json' -d @site.json
curl -s -X POST "localhost:8000/api/v1/sites/$SID/geology/report?format=html" \
     -H 'content-type: application/json' -d @geo_request.json > report.html
# 또는 Agent: POST /api/v1/agents/geology_report/run {"site_id": SID, "params": {...}}
```
`GEOSAFE_KIGAM_API_KEY` 가 없으면 합성(mock) 지질자료로 돈다. 이 경우 결과를 실제 현장 판단에 쓰지 말고 사용자에게 분명히 알린다.

## 3. 엔진 결과 검토 (보고 전에 반드시)
1. `dominant.kb_key` 가 `unknown` 이면 지질도 암종명이 지식베이스에 없는 것이다. `knowledge.py` 의 `aliases` 보강 안건으로 기록한다.
2. `structure.nearest_fault_m` 이 지질도 위치오차(1:5만 ±25 m)보다 작으면 "단층 위치 현장 확인 필요"를 요약에 넣는다.
3. `profile` 은 문헌 중앙값 추정이다. 보고서 문장에서 단정형("~이다")으로 바꾸지 않는다.
4. 위험요인 상위 3개와 `investigations` 의 "필수" 항목이 서로 대응하는지 확인한다(대응 조사 없는 위험이 있으면 추가 권고).
5. `data_gaps` 를 요약 끝에 반드시 남긴다.

## 4. 서술 규칙
- 사실 묶음(`narrative.fact_pack`)에 없는 수치·지명·층명을 만들지 않는다.
- 위험은 원인 → 영향 → 대응 순서로 쓴다.
- 마지막 문장은 조사 권고로 끝낸다.
- 보고서 말미 서명란(작성·검토·승인)은 비워 두고, 자동 초안이라는 면책 문구를 유지한다.

## 5. 산출물
- HTML 단독 보고서(인쇄용 A4 서식, 예상 주상도·위험 매트릭스 포함), Markdown, JSON
- 통합 보고서(`/reports`)에는 2-1~2-3 지질 섹션이 자동 삽입된다.
