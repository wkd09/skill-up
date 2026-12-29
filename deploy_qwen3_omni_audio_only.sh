#!/usr/bin/env bash
set -euo pipefail

lab=/home/pc/qwen3-omni-lab
original=qwen3-omni-web
candidate=qwen3-omni-audio-only
image=qwen3-omni-web:local
port=18081
script=$lab/scripts/qwen3_omni_audio_only_web.py
logs=$lab/logs/web-audio-only

test -f "$script"
python3 -m py_compile "$script"
docker image inspect "$image" >/dev/null
docker container inspect "$original" >/dev/null
if docker container inspect "$candidate" >/dev/null 2>&1; then
    printf '%s already exists; inspect it before replacing it.\n' "$candidate" >&2
    exit 1
fi
OMNI_ACCESS_CODE=$(docker exec "$original" printenv OMNI_ACCESS_CODE)
test "${#OMNI_ACCESS_CODE}" -ge 12
export OMNI_ACCESS_CODE
mkdir -p "$logs"

success=false
sampler_pid=
rollback() {
    if [[ -n "$sampler_pid" ]]; then kill "$sampler_pid" 2>/dev/null || true; fi
    if [[ "$success" != true ]]; then
        docker rm -f "$candidate" >/dev/null 2>&1 || true
        docker start "$original" >/dev/null || true
        printf 'Previous web service restored.\n' >&2
    fi
}
trap rollback EXIT
docker stop "$original" >/dev/null

for layers in 10 6 2; do
    printf 'Starting audio-only Omni with %s GPU Thinker layers\n' "$layers"
    docker run -d --name "$candidate" --gpus all --shm-size 8g \
        --publish "127.0.0.1:$port:$port" \
        --mount "type=bind,source=$lab,target=/lab" \
        -e OMNI_ACCESS_CODE -e HF_HUB_OFFLINE=1 -e OMP_NUM_THREADS=12 -e MKL_NUM_THREADS=12 \
        --entrypoint python "$image" -u /lab/scripts/qwen3_omni_audio_only_web.py \
        --host 0.0.0.0 --port "$port" --profile speech-resident --audio-only \
        --thinker-gpu-layers "$layers" --gpu-gib 14

    nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -l 1 > "$logs/gpu-$layers.csv" &
    sampler_pid=$!
    ready=false
    for ((attempt=1; attempt<=160; attempt++)); do
        if curl -fsS --max-time 2 "http://127.0.0.1:$port/api/status" > "$logs/status-$layers.json" 2>/dev/null; then
            cat "$logs/status-$layers.json"
            printf '\n'
            ready=true
            break
        fi
        if [[ $(docker inspect -f '{{.State.Running}}' "$candidate") != true ]]; then break; fi
        sleep 3
    done
    if [[ "$ready" == true ]] && python3 - "$lab" "$port" "$layers" <<'PY'
import base64
import io
import json
import os
import sys
import urllib.error
import urllib.request
import wave
from pathlib import Path

root, port, layers = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
out = root / 'logs' / 'web-audio-only'
url = f'http://127.0.0.1:{port}'
with urllib.request.urlopen(url + '/api/status') as response:
    status = json.load(response)
assert status['audio_only'] and status['vision_parameters'] == 0
assert status['thinker_gpu_layers'] == int(layers)
with urllib.request.urlopen(url) as response:
    page = response.read().decode()
assert 'id="imageFile"' not in page and 'id="speech"' not in page

payload = {'audio': {'mime': 'audio/wav', 'data': base64.b64encode((root / 'input-ko.wav').read_bytes()).decode()}, 'speech': True}
headers = {'Content-Type': 'application/json', 'X-Access-Code': os.environ['OMNI_ACCESS_CODE']}
def request(value):
    return urllib.request.urlopen(urllib.request.Request(url + '/api/chat', data=json.dumps(value).encode(), headers=headers), timeout=300)
for invalid in (dict(payload, speech=False), dict(payload, image={'mime': 'image/png', 'data': 'AA=='})):
    try:
        request(invalid).close()
    except urllib.error.HTTPError as exc:
        assert exc.code == 400
    else:
        raise RuntimeError('Audio-only endpoint accepted a disabled mode')
with request(payload) as response:
    result = json.load(response)
audio = base64.b64decode(result.pop('audio'))
with wave.open(io.BytesIO(audio)) as wav:
    assert wav.getnframes() > 0 and wav.getframerate() == 24000
assert result['text'].strip(), 'Model generated empty text'
(out / f'answer-{layers}.wav').write_bytes(audio)
(out / f'result-{layers}.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(result, ensure_ascii=False, indent=2))
PY
    then
        success=true
        kill "$sampler_pid" 2>/dev/null || true
        sampler_pid=
        docker logs "$candidate" > "$logs/server-$layers.log" 2>&1
        awk -F, '($2+0)>max{max=$2+0} END{printf "Peak GPU memory: %d MiB\n",max}' "$logs/gpu-$layers.csv"
        printf 'Audio-only web server ready: http://127.0.0.1:%s\n' "$port"
        exit 0
    fi
    kill "$sampler_pid" 2>/dev/null || true
    sampler_pid=
    docker logs "$candidate" > "$logs/server-$layers.log" 2>&1 || true
    tail -n 15 "$logs/server-$layers.log" >&2
    docker rm -f "$candidate" >/dev/null
done
exit 1
