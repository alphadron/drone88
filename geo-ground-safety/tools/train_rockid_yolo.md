# 암석 판별 YOLO 학습·배포 절차 (C30 대응)

1차 프로토타입은 반자동(규칙 특징 + 확인 라벨 kNN)으로 동작합니다. 아래 절차로 학습한 모델을
`models/rockid_yolo.onnx` 에 두면 플랫폼이 재기동 시 자동으로 학습모델을 사용합니다.

## 1. 학습 데이터
| 출처 | 내용 | 비고 |
|---|---|---|
| KIGAM 지오빅데이터 암석 사진 DOI 데이터셋 | 역암·사암·이암·현무암·화강암·편마암 (C30 은 935장 사용) | 데이터 활용지원 신청·출처 표기 |
| 플랫폼 누적 라벨 | `/api/v1/rockid/feedback` 확정분이 `data/rockid/{images,labels}` 에 YOLO 형식으로 저장 | 현장·코어 사진 |
| 자체 촬영 | 드론·현장 태블릿·코어 상자 | 다중 시점(정면·45°·근접) 표준화 권장 |

공개 사전학습 모델은 2026-12-01 Roboflow Universe 검색 기준 6종 암종 분류에 쓸 만한 것이 없었습니다
(가장 가까운 "Rock Detection" 3클래스 모델 mAP 0.18). 따라서 사전학습은 COCO 가중치(yolov8n)에서 시작해 미세조정합니다.

## 2. 데이터셋 구성 (`rock.yaml`)
```yaml
path: data/rockid_yolo
train: images/train
val: images/val
names: [conglomerate, sandstone, mudstone, basalt, granite, gneiss]   # 순서 고정 (플랫폼 CLASSES 와 동일)
```

## 3. 학습·내보내기
```bash
pip install ultralytics
yolo detect train data=rock.yaml model=yolov8n.pt imgsz=640 epochs=100 batch=16   # C30 과 같은 epoch·batch
yolo export model=runs/detect/train/weights/best.pt format=onnx opset=17           # → best.onnx
cp runs/detect/train/weights/best.onnx models/rockid_yolo.onnx
echo '{"names": ["conglomerate","sandstone","mudstone","basalt","granite","gneiss"], "version": "rockid-yolov8n-v1"}' > models/rockid_yolo.json
```
목표 성능(전수조사 §4.1): mAP@.5 ≥ 0.85, 엣지 추론 ≤ 1초/프레임.

## 4. 엣지(드론·현장) 배포
같은 ONNX 를 Jetson Orin/Nano 에서 TensorRT 로 변환(`yolo export format=engine`)해 통신 없이 현장 판정하고,
결과(클래스·신뢰도·촬영 절대좌표)만 플랫폼 `/api/v1/rockid/classify` 와 같은 스키마로 업로드합니다.
