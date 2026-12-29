#!/usr/bin/env python3
import argparse
import base64
import binascii
import hmac
import io
import json
import os
import tempfile
import threading
import time
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

MAX_BODY = 14 * 1024 * 1024
MAX_AUDIO = 8 * 1024 * 1024
MAX_IMAGE = 4 * 1024 * 1024
AUDIO_TYPES = {"audio/wav": ".wav", "audio/x-wav": ".wav", "audio/webm": ".webm",
               "audio/ogg": ".ogg", "audio/mpeg": ".mp3", "audio/mp4": ".m4a",
               "audio/x-m4a": ".m4a", "audio/flac": ".flac"}
IMAGE_TYPES = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}


def media(data, allowed, maximum):
    if not isinstance(data, dict) or not isinstance(data.get("mime"), str) or not isinstance(data.get("data"), str):
        raise ValueError("파일 형식이 올바르지 않습니다.")
    kind = data["mime"].split(";", 1)[0].lower()
    if kind not in allowed:
        raise ValueError("지원하지 않는 파일 형식입니다.")
    try:
        blob = base64.b64decode(data["data"], validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("파일 인코딩이 올바르지 않습니다.") from exc
    if not blob or len(blob) > maximum:
        raise ValueError("파일이 비어 있거나 크기 제한을 초과했습니다.")
    return blob, allowed[kind]


def speech_resident_map(baseline_path, thinker_gpu_layers, audio_only=False):
    baseline = json.loads(Path(baseline_path).read_text(encoding="utf-8"))["device_map"]
    placement = {}
    for name, device in baseline.items():
        if name.startswith("thinker.model.layers."):
            layer = int(name.split(".")[3])
            placement[name] = 0 if layer < thinker_gpu_layers else "cpu"
        elif name.startswith(("talker", "code2wav")):
            placement[name] = 0
        elif name == "thinker.visual":
            if not audio_only:
                placement[name] = "cpu"
        elif name in {"thinker.audio_tower", "thinker.model.embed_tokens", "thinker.model.norm",
                      "thinker.model.rotary_emb", "thinker.lm_head"}:
            placement[name] = 0
        else:
            placement[name] = int(device) if str(device).isdecimal() else device
    if placement.get("talker") != 0 or placement.get("code2wav") != 0:
        raise ValueError("Baseline device map is missing speech stages")
    return placement


class OmniEngine:
    def __init__(self, args):
        import librosa
        import numpy as np
        import soundfile as sf
        import torch
        from PIL import Image
        from qwen_omni_utils import process_mm_info
        from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor

        self.librosa, self.np, self.sf, self.torch = librosa, np, sf, torch
        self.image, self.process_mm_info = Image, process_mm_info
        self.profile = args.profile
        self.audio_only = args.audio_only
        self.thinker_gpu_layers = args.thinker_gpu_layers
        self.max_seconds = args.max_seconds
        self.text_tokens = args.text_tokens
        self.speech_tokens = args.speech_tokens
        self.lock = threading.Lock()
        self.processor = Qwen3OmniMoeProcessor.from_pretrained(args.model, local_files_only=True)
        placement = (speech_resident_map(args.baseline, args.thinker_gpu_layers, args.audio_only)
                     if args.profile == "speech-resident" else "auto")
        vision_context = nullcontext()
        if self.audio_only:
            from transformers.models.qwen3_omni_moe import modeling_qwen3_omni_moe

            class DisabledVision(torch.nn.Module):
                @classmethod
                def _from_config(cls, config, **kwargs):
                    return cls()

                def forward(self, *args, **kwargs):
                    raise RuntimeError("Vision is disabled in audio-only mode")

            vision_context = patch.object(modeling_qwen3_omni_moe, "Qwen3OmniMoeVisionEncoder", DisabledVision)
        start = time.perf_counter()
        with vision_context:
            self.model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
                args.model, local_files_only=True, dtype=torch.bfloat16, device_map=placement,
                max_memory={0: f"{args.gpu_gib}GiB", "cpu": f"{args.cpu_gib}GiB"},
                attn_implementation="sdpa", offload_buffers=args.profile == "speech-resident",
                offload_folder=args.offload_dir,
            ).eval()
        self.vision_parameters = sum(parameter.numel() for parameter in self.model.thinker.visual.parameters())
        if self.audio_only and self.vision_parameters:
            raise RuntimeError("Vision weights were unexpectedly loaded")
        self.load_seconds = round(time.perf_counter() - start, 3)
        print(json.dumps({"profile": self.profile, "load_seconds": self.load_seconds,
                          "audio_only": self.audio_only, "vision_parameters": self.vision_parameters,
                          "device_map": self.model.hf_device_map}, default=str), flush=True)

    def respond(self, audio, image, speech):
        if self.audio_only and (image is not None or not speech):
            raise ValueError("음성 전용 모드는 음성 입력과 음성 답변만 지원합니다.")
        if not self.lock.acquire(blocking=False):
            raise BlockingIOError("현재 다른 음성 요청을 처리하고 있습니다.")
        try:
            return self._respond(audio, image, speech)
        finally:
            self.lock.release()

    def _respond(self, audio, image, speech):
        start = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="omni-request-") as directory:
            work = Path(directory)
            raw = work / f"input{audio[1]}"
            raw.write_bytes(audio[0])
            try:
                samples, _ = self.librosa.load(raw, sr=16000, mono=True, duration=self.max_seconds + 0.2)
            except Exception as exc:
                raise ValueError("음성 파일을 읽을 수 없습니다.") from exc
            if not len(samples) or len(samples) > self.max_seconds * 16000:
                raise ValueError(f"음성은 비어 있지 않아야 하고 최대 {self.max_seconds}초까지 지원합니다.")
            audio_path = work / "input.wav"
            self.sf.write(audio_path, samples, 16000)
            content = [{"type": "audio", "audio": str(audio_path)}]
            if image is not None:
                try:
                    pict = self.image.open(io.BytesIO(image[0]))
                    if pict.width * pict.height > 10_000_000:
                        raise ValueError("이미지가 너무 큽니다.")
                    pict = pict.convert("RGB")
                    pict.thumbnail((512, 512))
                    image_path = work / "image.jpg"
                    pict.save(image_path, "JPEG")
                except Exception as exc:
                    raise ValueError("이미지를 읽을 수 없거나 너무 큽니다.") from exc
                content.append({"type": "image", "image": str(image_path)})
            content.append({"type": "text", "text": "Answer the spoken question in Korean, briefly."})
            system_prompt = ("You are Qwen, a Korean voice assistant. Answer the spoken question in one brief Korean sentence."
                             if self.audio_only else "You are Qwen, a multimodal assistant that understands audio and images and generates text and speech.")
            messages = [{"role": "system", "content": system_prompt},
                        {"role": "user", "content": content}]
            prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            audios, images, videos = self.process_mm_info(messages, use_audio_in_video=False)
            inputs = self.processor(text=prompt, audio=audios, images=images, videos=videos,
                                    return_tensors="pt", padding=True, use_audio_in_video=False)
            inputs = inputs.to(self.model.thinker.get_input_embeddings().weight.device).to(self.model.dtype)
            generation_start = time.perf_counter()
            with self.torch.inference_mode():
                generated = self.model.generate(**inputs, speaker="Ethan", return_audio=speech,
                                                thinker_return_dict_in_generate=True,
                                                thinker_max_new_tokens=self.text_tokens,
                                                talker_max_new_tokens=self.speech_tokens,
                                                use_audio_in_video=False)
            text_result, waveform = generated if isinstance(generated, tuple) else (generated, None)
            sequences = getattr(text_result, "sequences", text_result)
            text = self.processor.batch_decode(sequences[:, inputs["input_ids"].shape[1]:],
                                               skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
            response = {"text": text, "profile": self.profile}
            if speech:
                if waveform is None:
                    raise RuntimeError("Speech requested but no waveform was generated")
                wave = waveform.reshape(-1).detach().float().cpu().numpy()
                if not wave.size or not self.np.isfinite(wave).all():
                    raise RuntimeError("Generated waveform is invalid")
                buffer = io.BytesIO()
                self.sf.write(buffer, wave, 24000, format="WAV", subtype="PCM_16")
                response.update(audio=base64.b64encode(buffer.getvalue()).decode("ascii"),
                                audio_seconds=round(len(wave) / 24000, 3))
            response["generation_seconds"] = round(time.perf_counter() - generation_start, 3)
            response["total_seconds"] = round(time.perf_counter() - start, 3)
            return response


class DemoServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, engine, access_code):
        super().__init__(address, DemoHandler)
        self.engine = engine
        self.access_code = access_code


class DemoHandler(BaseHTTPRequestHandler):
    def send_data(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; img-src blob: data:; media-src blob: data:; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status, item):
        self.send_data(status, json.dumps(item, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        if self.path == "/":
            self.send_data(200, render_page(self.server.engine.audio_only).encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/api/status":
            self.send_json(200, {"ready": True, "profile": self.server.engine.profile,
                                 "audio_only": self.server.engine.audio_only,
                                 "vision_parameters": self.server.engine.vision_parameters,
                                 "thinker_gpu_layers": self.server.engine.thinker_gpu_layers,
                                 "load_seconds": self.server.engine.load_seconds})
        else:
            self.send_json(404, {"error": "페이지를 찾을 수 없습니다."})

    def do_POST(self):
        if self.path != "/api/chat":
            self.send_json(404, {"error": "페이지를 찾을 수 없습니다."})
            return
        supplied = self.headers.get("X-Access-Code", "")
        if not hmac.compare_digest(supplied.encode("utf-8"), self.server.access_code.encode("utf-8")):
            self.send_json(401, {"error": "접근 코드를 확인해주세요."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                self.send_json(413, {"error": "요청 크기 제한을 초과했습니다."})
                return
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("요청 형식이 올바르지 않습니다.")
            if self.server.engine.audio_only and (payload.get("image") is not None or payload.get("speech", True) is not True):
                raise ValueError("음성 전용 모드는 음성 입력과 음성 답변만 지원합니다.")
            audio = media(payload.get("audio"), AUDIO_TYPES, MAX_AUDIO)
            image = media(payload["image"], IMAGE_TYPES, MAX_IMAGE) if payload.get("image") else None
            speech = payload.get("speech", True)
            if not isinstance(speech, bool):
                raise ValueError("응답 형식 설정이 올바르지 않습니다.")
            response = self.server.engine.respond(audio, image, speech)
        except (ValueError, UnicodeError) as exc:
            self.send_json(400, {"error": str(exc)})
            return
        except BlockingIOError as exc:
            self.send_json(429, {"error": str(exc)})
            return
        except Exception as exc:
            print(f"Inference failed: {type(exc).__name__}: {exc}", flush=True)
            self.send_json(500, {"error": "모델이 응답을 생성하지 못했습니다."})
            return
        self.send_json(200, response)


PAGE = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Qwen3-Omni Voice Lab</title>
<style>
:root{font-family:system-ui,-apple-system,sans-serif;color:#202c3b;background:#edf0f3;font-size:16px}*{box-sizing:border-box}body{margin:0}main{max-width:950px;margin:0 auto;padding:48px 24px}header{display:flex;justify-content:space-between;gap:20px;align-items:center;margin-bottom:28px}h1{font-size:clamp(26px,5vw,38px);margin:0 0 6px;letter-spacing:-.045em}header p{margin:0;color:#647287}.state{white-space:nowrap;font-size:13px;color:#205e43;background:#dcece2;padding:8px 12px;border-radius:20px}.grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:18px}.card{background:#fff;border:1px solid #d9dfe5;border-radius:20px;padding:25px;box-shadow:0 8px 25px #20364d09}h2{font-size:20px;margin:0 0 20px}label{display:block;font-size:14px;font-weight:650;margin:16px 0 7px}input[type=file],input[type=password]{width:100%;border:1px solid #d9dfe5;border-radius:10px;padding:12px;min-height:45px;background:#fafbfc;color:#203040}button{font:inherit;font-weight:650;border:none;border-radius:11px;cursor:pointer;padding:12px 15px;background:#e6ecf3;color:#273d54}button:disabled{opacity:.45;cursor:not-allowed}.buttons{display:flex;gap:8px;flex-wrap:wrap}#submit{background:#265acf;color:#fff;width:100%;margin-top:20px;padding:15px}.small{font-size:13px;color:#69788a;line-height:1.6}#recording{margin-top:10px;color:#254e81;font-size:14px}audio{width:100%;margin-top:12px}#answer{min-height:150px;padding:18px;background:#f4f6f9;border-radius:13px;line-height:1.8;white-space:pre-wrap}#outputMetrics{font-size:13px;margin-top:16px;color:#52647a;white-space:pre-wrap}#error{color:#ad3131;font-size:14px;white-space:pre-wrap}footer{color:#68778a;font-size:13px;padding:24px 0}@media(max-width:700px){main{padding:24px 16px}header{align-items:flex-start;flex-direction:column}.grid{grid-template-columns:1fr}.card{padding:20px}}
</style></head><body><main>
<header><div><h1>Qwen3-Omni Voice Lab</h1><p>{{DESCRIPTION}}</p></div><span class="state" id="status">연결 확인 중</span></header>
<div class="grid"><section class="card"><h2>질문 보내기</h2><label>마이크 녹음</label><div class="buttons"><button id="record">녹음 시작</button><button id="stop" disabled>녹음 종료</button></div><div id="recording" aria-live="polite"></div><label for="audioFile">또는 음성 파일</label><input id="audioFile" type="file" accept="audio/*"><audio id="previewAudio" controls hidden></audio>{{IMAGE_CONTROL}}<label for="code">접근 코드</label><input type="password" id="code" autocomplete="off">{{SPEECH_CONTROL}}<p class="small">짧은 질문을 사용하면 응답 시간이 줄어듭니다. 처리 중에는 다음 요청을 기다려 주세요.</p><button id="submit">질문 전송</button><p id="error" role="alert"></p></section>
<section class="card"><h2>모델 답변</h2><div id="answer" aria-live="polite">음성 질문을 입력하면 답변이 여기에 표시됩니다.</div><audio id="answerAudio" controls hidden></audio><div id="outputMetrics"></div></section></div>
<footer>Qwen3-Omni · 로컬 GPU/CPU 추론</footer>
</main><script>
const $=id=>document.getElementById(id);let recorder,stream,recorded,parts=[],previewUrl,answerUrl,recordTimer;
const status=$('status'), error=$('error'), answer=$('answer'), submit=$('submit');
fetch('/api/status').then(r=>r.json()).then(s=>{status.textContent=s.ready?'모델 준비됨 · '+s.profile:'초기화 중'}).catch(()=>status.textContent='연결 오류');
function preview(file){if(previewUrl)URL.revokeObjectURL(previewUrl);previewUrl=URL.createObjectURL(file);$('previewAudio').src=previewUrl;$('previewAudio').hidden=false}
$('audioFile').onchange=()=>{recorded=null;const f=$('audioFile').files[0];if(f)preview(f)};
$('record').onclick=async()=>{error.textContent='';try{stream=await navigator.mediaDevices.getUserMedia({audio:true});recorder=new MediaRecorder(stream);parts=[];recorder.ondataavailable=e=>{if(e.data.size)parts.push(e.data)};recorder.onstop=()=>{clearTimeout(recordTimer);recorded=new Blob(parts,{type:recorder.mimeType||'audio/webm'});stream.getTracks().forEach(t=>t.stop());preview(recorded);$('audioFile').value='';$('record').disabled=false;$('stop').disabled=true;$('recording').textContent='녹음 완료'};recorder.start();$('record').disabled=true;$('stop').disabled=false;$('recording').textContent='녹음 중… (최대 12초)';recordTimer=setTimeout(()=>{if(recorder.state==='recording')recorder.stop()},12000)}catch(e){error.textContent='마이크를 사용할 수 없습니다.';if(stream)stream.getTracks().forEach(t=>t.stop())}};
$('stop').onclick=()=>{if(recorder&&recorder.state==='recording')recorder.stop()};
function encode(file){return new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve({mime:file.type||'audio/wav',data:String(reader.result).split(',')[1]});reader.onerror=reject;reader.readAsDataURL(file)})}
submit.onclick=async()=>{error.textContent='';const input=recorded||$('audioFile').files[0],image=$('imageFile')?.files[0],code=$('code').value;if(!input||!code){error.textContent='음성 파일과 접근 코드를 입력해주세요.';return}if(input.size>8*1024*1024||image&&image.size>4*1024*1024){error.textContent='음성 또는 이미지 크기 제한을 초과했습니다.';return}submit.disabled=true;$('outputMetrics').textContent='';$('answerAudio').hidden=true;const start=performance.now();const elapsed=setInterval(()=>{answer.textContent='모델 응답 생성 중… '+((performance.now()-start)/1000).toFixed(1)+'초'},250);try{const payload={audio:await encode(input),speech:$('speech')?.checked??true};if(image)payload.image=await encode(image);const response=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json','X-Access-Code':code},body:JSON.stringify(payload)});const data=await response.json();clearInterval(elapsed);if(!response.ok)throw new Error(data.error||'요청 실패');answer.textContent=data.text||'답변 없음';if(data.audio){const binary=atob(data.audio);const bytes=Uint8Array.from(binary,c=>c.charCodeAt(0));if(answerUrl)URL.revokeObjectURL(answerUrl);answerUrl=URL.createObjectURL(new Blob([bytes],{type:'audio/wav'}));$('answerAudio').src=answerUrl;$('answerAudio').hidden=false;$('answerAudio').play().catch(()=>{})}const metrics=['생성 '+data.generation_seconds+'초','전체 '+data.total_seconds+'초'];if(data.audio_seconds)metrics.push('음성 '+data.audio_seconds+'초');$('outputMetrics').textContent=metrics.join(' · ')}catch(e){error.textContent=e.message;answer.textContent='요청을 완료하지 못했습니다.'}finally{clearInterval(elapsed);submit.disabled=false}};
</script></body></html>"""


def render_page(audio_only):
    image_control = '<label for="imageFile">이미지 (선택)</label><input id="imageFile" type="file" accept="image/png,image/jpeg,image/webp">'
    speech_control = '<label><input id="speech" type="checkbox" checked> 음성 답변 생성</label>'
    return (PAGE.replace("{{DESCRIPTION}}", "한국어 음성 질문과 음성 응답" if audio_only else "한국어 음성 질문과 이미지 이해")
            .replace("{{IMAGE_CONTROL}}", "" if audio_only else image_control)
            .replace("{{SPEECH_CONTROL}}", "" if audio_only else speech_control))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/lab/models/intel-autoround")
    parser.add_argument("--baseline", default="/lab/logs/transformers-probe/result.json")
    parser.add_argument("--profile", choices=["auto", "speech-resident"], default="auto")
    parser.add_argument("--audio-only", action="store_true", help="Load audio input and speech output only")
    parser.add_argument("--thinker-gpu-layers", type=int, default=2)
    parser.add_argument("--gpu-gib", type=int, default=11)
    parser.add_argument("--cpu-gib", type=int, default=48)
    parser.add_argument("--max-seconds", type=int, default=12)
    parser.add_argument("--text-tokens", type=int, default=48)
    parser.add_argument("--speech-tokens", type=int, default=192)
    parser.add_argument("--offload-dir", default="/lab/logs/web-offload")
    parser.add_argument("--host", choices=["127.0.0.1", "0.0.0.0"], default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18081)
    args = parser.parse_args()
    code = os.environ.get("OMNI_ACCESS_CODE", "")
    if len(code) < 12:
        parser.error("OMNI_ACCESS_CODE must contain at least 12 characters")
    engine = OmniEngine(args)
    server = DemoServer((args.host, args.port), engine, code)
    print(f"Qwen3-Omni web demo ready: http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
