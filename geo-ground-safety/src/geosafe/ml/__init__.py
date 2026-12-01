"""AI 기능 모듈이 공유하는 공용 도구 (영상 입출력·래스터·성능지표·모델 백엔드).

기능 모듈(joints·landslide·rockid·geoprops)은 서로를 import 하지 않고 이 패키지만 공유한다.
무거운 의존성(onnxruntime, ultralytics, torch, scikit-learn)은 모두 지연 import 하며,
없으면 각 모듈이 사전정의 규칙·반자동(baseline) 방식으로 동작한다.
"""
