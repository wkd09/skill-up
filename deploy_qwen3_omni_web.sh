#!/usr/bin/env bash
set -euo pipefail

lab_dir=${OMNI_LAB_DIR:-/home/pc/qwen3-omni-lab}
profile=${OMNI_PROFILE:-speech-resident}
port=${OMNI_WEB_PORT:-18081}
gpu_layers=${OMNI_THINKER_GPU_LAYERS:-2}
runtime=qwen3-omni-lab-runtime
image=qwen3-omni-web:local
container=qwen3-omni-web
source_file=$(dirname -- "$(realpath "$0")")/qwen3_omni_web.py
target_file=$lab_dir/scripts/qwen3_omni_web.py

case "$profile" in
    auto|speech-resident) ;;
    *) printf 'Invalid OMNI_PROFILE: %s\n' "$profile" >&2; exit 2 ;;
esac

test -f "$lab_dir/models/intel-autoround/model.safetensors.index.json"
test -f "$lab_dir/input-ko.wav"
test -f "$lab_dir/logs/transformers-probe/result.json"
docker container inspect "$runtime" >/dev/null

if docker container inspect "$container" >/dev/null 2>&1; then
    printf '%s already exists. Inspect its status before creating a replacement.\n' "$container" >&2
    exit 1
fi

mkdir -p "$lab_dir/scripts" "$lab_dir/logs"
if [[ $(realpath "$source_file") != $(realpath -m "$target_file") ]]; then
    install -m 0644 "$source_file" "$target_file"
fi

if ! docker image inspect "$image" >/dev/null 2>&1; then
    docker commit "$runtime" "$image"
fi

OMNI_ACCESS_CODE=${OMNI_ACCESS_CODE:-$(openssl rand -hex 12)}
export OMNI_ACCESS_CODE
if [[ ${#OMNI_ACCESS_CODE} -lt 12 ]]; then
    printf 'OMNI_ACCESS_CODE must contain at least 12 characters.\n' >&2
    exit 2
fi

docker run -d --name "$container" --gpus all --shm-size 8g \
    --publish "127.0.0.1:$port:$port" \
    --mount "type=bind,source=$lab_dir,target=/lab" \
    -e OMNI_ACCESS_CODE -e HF_HUB_OFFLINE=1 -e OMP_NUM_THREADS=12 -e MKL_NUM_THREADS=12 \
    --entrypoint python "$image" -u /lab/scripts/qwen3_omni_web.py \
    --host 0.0.0.0 --port "$port" --profile "$profile" --thinker-gpu-layers "$gpu_layers"

printf 'Local demo URL: http://127.0.0.1:%s\n' "$port"
printf 'Access code: %s\n' "$OMNI_ACCESS_CODE"

for ((attempt=1; attempt<=200; attempt++)); do
    if curl -fsS --max-time 3 "http://127.0.0.1:$port/api/status"; then
        printf '\nModel ready.\n'
        break
    fi
    if [[ $(docker inspect -f '{{.State.Running}}' "$container") != true ]]; then
        docker logs --tail 50 "$container" >&2
        exit 1
    fi
    sleep 3
done

curl -fsS --max-time 5 "http://127.0.0.1:$port/api/status" >/dev/null
python3 - "$lab_dir" "$port" "$profile" <<'PY'
import base64
import json
import os
import sys
import urllib.request
from pathlib import Path

root, port, profile = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
payload = {"audio": {"mime": "audio/wav", "data": base64.b64encode((root / "input-ko.wav").read_bytes()).decode()},
           "speech": True}
request = urllib.request.Request(f"http://127.0.0.1:{port}/api/chat", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json", "X-Access-Code": os.environ["OMNI_ACCESS_CODE"]})
with urllib.request.urlopen(request, timeout=600) as response:
    result = json.load(response)
out = root / "logs" / f"web-{profile}"
out.mkdir(exist_ok=True)
audio = result.pop("audio", None)
if not audio:
    raise RuntimeError("The API did not generate speech audio")
(out / "answer.wav").write_bytes(base64.b64decode(audio))
(out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
print(f"Saved: {out / 'answer.wav'}")
PY
