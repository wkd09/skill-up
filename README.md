# Qwen3-Omni Voice Lab

RTX A4000 16GB 환경에서 Qwen3-Omni-30B-A3B-Instruct의 한국어 음성 입력과 음성 출력을 실험하는 프로젝트입니다.

## 구현

- Qwen3-Omni 자체 음성 인식, Thinker 및 Talker를 사용한 음성 응답 생성
- 음성 전용 모드에서 영상 인코더 가중치 로딩 제외
- GPU/CPU 혼합 메모리 배치와 상주 모델 웹 서버
- 브라우저 마이크 또는 음성 파일 입력, WAV 응답 및 재생
- 환경 변수로 설정하는 접근 코드

## 실험 결과

동일한 한국어 음성 질문을 RTX A4000 16GB 환경에서 실행한 결과입니다.

| 구성 | 모델 로딩 | 음성 생성 |
| --- | ---: | ---: |
| 최초 실험 | 123.8초 | 58.8초 |
| 음성 전용, Thinker GPU 10개 층 | 53.3초 | 56.2초 |

음성 전용 구성에서 영상 인코더 파라미터는 0개였으며, 최대 GPU 메모리 사용량은 16,125MiB였습니다. 사용한 체크포인트는 Thinker 4비트 AutoRound이고 Talker는 BF16입니다. Thinker 2비트 및 Talker 4비트 구성은 아직 검증되지 않았습니다.

## 파일

- `qwen3_omni_audio_only_web.py` — 음성 전용 웹 서버
- `deploy_qwen3_omni_audio_only.sh` — 기존 Docker 실험 환경에서 음성 전용 배포 및 검증
- `qwen3_omni_web.py` — 기본 멀티모달 웹 서버
- `deploy_qwen3_omni_web.sh` — 기존 Docker 실험 환경의 기본 서버 배포
- `qwen3_omni_probe.py` — 최초 추론 및 성능 측정

## 실행 환경

NVIDIA CUDA GPU, Linux 또는 WSL2, Docker GPU 지원 및 아래 모델이 필요합니다.

[Intel/Qwen3-Omni-30B-A3B-Instruct-int4-AutoRound](https://huggingface.co/Intel/Qwen3-Omni-30B-A3B-Instruct-int4-AutoRound)

검증한 Python 환경은 PyTorch 2.9.1, Transformers 5.5.1, Accelerate 1.16.0, AutoRound 0.15.1과 qwen-omni-utils, librosa, soundfile, psutil을 사용했습니다.

배포 스크립트는 준비된 Docker 실험 환경과 모델 경로를 전제로 합니다. 실행 시 서버의 소스 경로 및 환경 변수를 해당 환경에 맞게 설정해야 합니다. 모델 가중치는 별도로 다운로드해야 합니다.
