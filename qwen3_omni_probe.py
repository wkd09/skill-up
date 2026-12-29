#!/usr/bin/env python3
import argparse
import json
import subprocess
import threading
import time
import traceback
from pathlib import Path

import psutil
import soundfile as sf
import torch
from qwen_omni_utils import process_mm_info
from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor


def probe(args):
    results = {"model": args.model, "input": args.audio, "image": args.image,
               "gpu_budget_gib": args.gpu_gib, "cpu_budget_gib": args.cpu_gib,
               "stages": []}
    peak = {"gpu_used_mib": 0, "system_used_mib": 0, "process_rss_mib": 0}
    stop = threading.Event()

    def sample():
        process = psutil.Process()
        while not stop.is_set():
            peak["system_used_mib"] = max(peak["system_used_mib"], psutil.virtual_memory().used // 2**20)
            peak["process_rss_mib"] = max(peak["process_rss_mib"], process.memory_info().rss // 2**20)
            if torch.cuda.is_available():
                try:
                    output = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used",
                                                      "--format=csv,noheader,nounits"], text=True, timeout=3)
                    peak["gpu_used_mib"] = max(peak["gpu_used_mib"], int(output.splitlines()[0]))
                except (subprocess.SubprocessError, ValueError, IndexError):
                    pass
            stop.wait(0.5)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    begin = time.perf_counter()
    results["phase"] = "load"
    try:
        processor = Qwen3OmniMoeProcessor.from_pretrained(args.model, local_files_only=True)
        model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
            args.model, local_files_only=True, dtype=torch.bfloat16,
            device_map="auto", max_memory={0: f"{args.gpu_gib}GiB", "cpu": f"{args.cpu_gib}GiB"},
            attn_implementation="sdpa", offload_folder=str(out / "offload"),
        ).eval()
        results["load_seconds"] = round(time.perf_counter() - begin, 3)
        results["device_map"] = {name: str(device) for name, device in model.hf_device_map.items()}
        print(json.dumps({"load_seconds": results["load_seconds"], "device_map": results["device_map"]}), flush=True)

        content = [{"type": "audio", "audio": args.audio}]
        if args.image:
            content.append({"type": "image", "image": args.image})
        content.append({"type": "text", "text": "Answer the spoken question in Korean, briefly."})
        messages = [{"role": "system", "content": "You are Qwen, a multimodal assistant that understands audio and images and generates text and speech."},
                    {"role": "user", "content": content}]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        audios, images, videos = process_mm_info(messages, use_audio_in_video=False)
        inputs = processor(text=prompt, audio=audios, images=images, videos=videos,
                           return_tensors="pt", padding=True, use_audio_in_video=False)
        inputs = inputs.to(model.device).to(model.dtype)

        for return_audio in ([False] if args.text_only else [False, True]):
            phase = "speech" if return_audio else "text"
            results["phase"] = phase
            tick = time.perf_counter()
            with torch.inference_mode():
                generated = model.generate(**inputs, speaker="Ethan", return_audio=return_audio,
                                           thinker_return_dict_in_generate=True,
                                           thinker_max_new_tokens=64, talker_max_new_tokens=384,
                                           use_audio_in_video=False)
            text_ids, audio = generated if isinstance(generated, tuple) else (generated, None)
            sequences = getattr(text_ids, "sequences", text_ids)
            text = processor.batch_decode(sequences[:, inputs["input_ids"].shape[1]:],
                                          skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
            stage = {"phase": phase, "text": text, "seconds": round(time.perf_counter() - tick, 3)}
            if return_audio:
                if audio is None:
                    raise RuntimeError("Speech was requested but no audio waveform was returned")
                waveform = audio.reshape(-1).detach().float().cpu().numpy()
                if not waveform.size or not torch.isfinite(torch.from_numpy(waveform)).all():
                    raise RuntimeError("Generated waveform was empty or non-finite")
                wav_path = out / "answer.wav"
                sf.write(wav_path, waveform, 24000)
                stage.update(wav=str(wav_path), audio_seconds=round(len(waveform) / 24000, 3),
                             end_to_end_rtf=round(stage["seconds"] / (len(waveform) / 24000), 3))
            results["stages"].append(stage)
            print(json.dumps(stage, ensure_ascii=False), flush=True)
        results["status"] = "ok"
    except Exception as exc:
        results.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
    finally:
        stop.set()
        monitor.join(timeout=4)
        results.update(peak=peak, total_seconds=round(time.perf_counter() - begin, 3))
        if torch.cuda.is_available():
            results["torch_peak_allocated_mib"] = torch.cuda.max_memory_allocated() // 2**20
        (out / "result.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({"status": results.get("status"), "phase": results.get("phase"), "peak": peak}), flush=True)
    return 0 if results.get("status") == "ok" else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/lab/models/intel-autoround")
    parser.add_argument("--audio", default="/lab/input-ko.wav")
    parser.add_argument("--image")
    parser.add_argument("--output", default="/lab/logs/transformers-probe")
    parser.add_argument("--gpu-gib", type=int, default=11)
    parser.add_argument("--cpu-gib", type=int, default=48)
    parser.add_argument("--text-only", action="store_true")
    raise SystemExit(probe(parser.parse_args()))
