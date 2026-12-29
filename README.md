# 🎙️ Qwen3-Omni 로컬 GPU 음성 비서 구축기

Windows GPU 서버에서 Qwen3-Omni의 한국어 음성 입력과 음성 출력을 실행하고 브라우저에서 대화하는 실험 기록입니다. RTX A4000 16GB에서 모델을 GPU와 CPU에 나눠 배치하고, 영상 인코더를 제외한 음성 전용 구성을 시험했습니다.

## 프로젝트 목표

- Qwen3-Omni의 음성 이해와 음성 생성 기능을 이용해 한국어 질문에 답하기
- 모델을 서버에 상주시켜 매 요청마다 다시 로딩하는 시간 줄이기
- 브라우저의 마이크 또는 음성 파일로 질문하고 생성된 답변 듣기
- 16GB GPU 환경에서 메모리 사용량과 응답 시간 확인하기

```text
브라우저 마이크 / 음성 파일
            ↓
Qwen3-Omni 오디오 인코더 → Thinker → Talker → Code2Wav
                                                    ↓
                                  브라우저에서 텍스트와 WAV 재생
```

현재 구현은 음성을 녹음한 뒤 요청을 전송하고, 답변 음성 전체가 생성된 후 재생합니다. 연속적인 양방향 동시 대화나 스트리밍 음성 출력은 구현되어 있지 않습니다.

## 실험 환경과 구성

| 구성 | 실험 내용 |
| --- | --- |
| 운영체제 | Windows 11, WSL2, Docker |
| 프로세서 | Intel Xeon w5-2455X, 12코어 24스레드 |
| 메모리 | 호스트 RAM 128GB, WSL에 약 62GiB 할당 |
| GPU | NVIDIA RTX A4000, VRAM 16GB |
| 모델 | Qwen3-Omni-30B-A3B-Instruct, Intel AutoRound 체크포인트 |
| 양자화 | Thinker 4비트, Talker BF16 |
| 인터페이스 | Python HTTP 서버, 브라우저 마이크와 음성 파일 |

[Intel Qwen3-Omni AutoRound 모델](https://huggingface.co/Intel/Qwen3-Omni-30B-A3B-Instruct-int4-AutoRound) · [Qwen3-Omni 프로젝트](https://github.com/QwenLM/Qwen3-Omni)

## 음성 전용 구성

- 입력 음성은 최대 12초까지 처리합니다.
- 음성 전용 모드에서는 이미지 요청을 거부하고 영상 인코더 가중치를 로딩하지 않습니다.
- Talker와 Code2Wav를 GPU에 배치하고, Thinker 일부를 GPU에 올립니다. 나머지 층은 CPU에서 처리합니다.
- 모델을 서버에 유지하고 접근 코드로 대화 요청을 제한합니다.
- 생성된 음성은 24kHz WAV로 반환하며 브라우저에서 재생합니다.

## 실험 과정과 결과

1. **기본 음성 실험**에서 AutoRound 체크포인트를 GPU와 CPU에 나눠 로드하고 한국어 질문에 대한 텍스트와 음성 답변을 생성했습니다.
2. **상주 웹 서버**를 구성해 모델 재로딩 없이 후속 요청을 처리했습니다.
3. **음성 전용 실험**에서 영상 인코더를 제외하고 Thinker GPU 배치를 2개 층에서 10개 층으로 늘렸습니다.

동일한 한국어 질문 한 건을 사용한 기록입니다. 반복 측정과 다양한 입력에 대한 통계는 아직 없습니다.

| 구성 | 모델 로딩 | 음성 생성 시간 | 결과 |
| --- | ---: | ---: | --- |
| 최초 실험 | 123.8초 | 58.8초 | 한국어 텍스트와 WAV 생성 |
| 음성 전용, Thinker GPU 10개 층 | 53.3초 | 56.2초 | 한국어 텍스트와 WAV 생성 |

음성 전용 실험에서 영상 인코더 파라미터는 0개였고, 관측된 최대 GPU 메모리 사용량은 16,125MiB였습니다. 영상 기능을 제외해도 음성 생성은 약 56초가 걸려 실시간 대화에는 추가 최적화가 필요합니다. 로딩 시간은 실행 당시의 환경과 캐시 상태에 영향을 받을 수 있습니다.

**Thinker 2비트와 Talker 4비트 조합은 구현하거나 검증하지 않았습니다.** 현재 실행한 체크포인트는 Thinker 4비트, Talker BF16입니다.

## 파일 안내

| 파일 | 역할 |
| --- | --- |
| [qwen3_omni_audio_only_web.py](qwen3_omni_audio_only_web.py) | 음성 전용 모드를 지원하는 웹 서버 |
| [deploy_qwen3_omni_audio_only.sh](deploy_qwen3_omni_audio_only.sh) | 기존 Docker 환경에서 음성 전용 서버 실행과 시험 |
| [qwen3_omni_web.py](qwen3_omni_web.py) | 이미지 입력을 포함한 기본 웹 서버 |
| [deploy_qwen3_omni_web.sh](deploy_qwen3_omni_web.sh) | 기본 서버 배포와 음성 요청 시험 |
| [qwen3_omni_probe.py](qwen3_omni_probe.py) | 모델 로딩과 음성 추론 시간 측정 |

## 실행 환경과 접근

실험에 사용한 환경은 PyTorch 2.9.1, Transformers 5.5.1, Accelerate 1.16.0, AutoRound 0.15.1이며 qwen-omni-utils, librosa, soundfile, psutil도 사용했습니다. NVIDIA 드라이버와 Docker GPU 지원, 모델 가중치가 필요합니다.

배포 스크립트는 **이미 준비된 실험 환경**을 전제로 합니다. 음성 전용 스크립트는 `/home/pc/qwen3-omni-lab` 경로, 기존 `qwen3-omni-web` 컨테이너와 `qwen3-omni-web:local` 이미지, 기존 접근 코드 및 시험용 오디오를 사용합니다. 기본 스크립트는 기존 `qwen3-omni-lab-runtime` 컨테이너와 모델·시험 결과 파일을 요구합니다. 새 PC에서는 경로와 환경을 먼저 구성해야 합니다.

기존 환경에서 음성 전용 스크립트를 실행할 때는 WSL 셸에서 다음 명령을 사용합니다.

```bash
bash /home/pc/qwen3-omni-lab/scripts/deploy_qwen3_omni_audio_only.sh
```

서버 준비 후 **원격 Windows PC의 브라우저**에서 [http://127.0.0.1:18081](http://127.0.0.1:18081)을 열고 접근 코드를 입력합니다. 마이크 권한을 허용해 녹음하거나 음성 파일을 선택한 뒤 질문을 전송합니다. 브라우저 자동 재생이 제한되면 오디오 재생 버튼을 누릅니다.

이 주소는 서버 PC의 로컬 주소입니다. 이번 실험에서 Cloudflare 터널 연결은 네트워크의 ePrism 필터로 차단됐고 외부 공개 주소는 확보하지 못했습니다. 외부 접속은 네트워크 관리자와 허용 여부를 확인해야 합니다.

## 확인할 사항

- 여러 질문과 녹음 길이에서 응답 시간, 음성 품질, GPU 메모리 반복 측정
- Thinker 2비트와 Talker 4비트 가중치 및 추론 엔진의 호환성 검증
- 마이크 입력부터 재생까지의 전체 지연과 동시 요청 안정성 측정
- 새 환경에서 설치 및 실행 절차 재현
- 외부 공개 시 접근 제어와 서비스 운영 방식 검증
