"""Zero-cost local multimodal indexer for dataset/media/ -> code/cache/media_index.json.

Processes every unique image (.jpg) and video (.mp4) referenced by ads.sqlite ONCE
using FFmpeg + faster-whisper (CPU int8) + local Ollama vision model (`qwen3-vl:4b`,
fallback `qwen3-vl:2b`), saving incrementally after every file for resumability.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
import wave
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
from PIL import Image

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = CODE_DIR.parent
DATASET_DIR = REPO_DIR / "dataset"
CACHE_PATH = CODE_DIR / "cache" / "media_index.json"
AUDIO_CACHE_PATH = CODE_DIR / "cache" / "audio_transcripts.json"

sys.path.insert(0, str(CODE_DIR))
from telemetry import log_usage


def format_ts(sec: float) -> str:
    """Format seconds as MM:SS or MM:SS.d measured from 00:00 of the linked original video."""
    m = int(sec // 60)
    s = sec - m * 60
    if abs(s - round(s)) < 0.05:
        return f"{m:02d}:{int(round(s)):02d}"
    return f"{m:02d}:{s:04.1f}"


def encode_image_resized(img_path: Path, max_edge: int = 768) -> Tuple[str, int, int]:
    """Load an image, resize copy in memory to max_edge, return (base64_jpeg, orig_w, orig_h)."""
    with Image.open(img_path) as im:
        orig_w, orig_h = im.size
        rgb = im.convert("RGB")
        w, h = rgb.size
        if max(w, h) > max_edge:
            scale = max_edge / float(max(w, h))
            rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=88)
        return base64.b64encode(buf.getvalue()).decode("ascii"), orig_w, orig_h


def _extract_json_block(text: str) -> Any:
    """Robustly parse JSON returned by a local VLM."""
    text = text.strip()
    # Strip <think>...</think> blocks if present
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    # Strip markdown code fences if present
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"(\{.*\}|\[.*\])", text, flags=re.DOTALL)
        if m:
            try:
                return json.loads(m.group(1))
            except json.JSONDecodeError:
                pass
    return {"raw_text": text}


def call_ollama_vision(
    *,
    base_url: str,
    model: str,
    prompt: str,
    images_b64: List[str],
    stage: str,
    asset_id: str,
    num_predict: int = 420,
    timeout: int = 180,
) -> Tuple[Any, Dict[str, Any]]:
    """Query local Ollama /api/chat with images and log zero-cost telemetry."""
    url = f"{base_url.rstrip('/')}/api/chat"
    payload: Dict[str, Any] = {
        "model": model,
        "stream": False,
        "keep_alive": "15m",
        "think": False,
        "format": "json",
        "options": {
            "num_ctx": 4096,
            "temperature": 0.1,
            "num_predict": num_predict,
        },
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": images_b64,
            }
        ],
    }
    t0 = time.time()
    resp = requests.post(url, json=payload, timeout=timeout)
    if resp.status_code == 400 and "think" in resp.text.lower():
        payload.pop("think", None)
        resp = requests.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    elapsed = time.time() - t0
    data = resp.json()

    in_tok = int(data.get("prompt_eval_count") or 0)
    out_tok = int(data.get("eval_count") or 0)
    content = (data.get("message") or {}).get("content", "")

    log_usage(
        provider="ollama",
        model=model,
        stage=stage,
        case_id=asset_id,
        input_tokens=in_tok,
        output_tokens=out_tok,
        calls=1,
        duration_sec=elapsed,
    )
    return _extract_json_block(content), {"input_tokens": in_tok, "output_tokens": out_tok, "duration_sec": round(elapsed, 2)}


def get_video_segment_windows_by_media(dataset_dir: Path) -> Dict[str, List[Tuple[int, int]]]:
    """Join video_segment_metrics -> delivery_report -> ads to collect every measured [start_ms, end_ms] per video."""
    ads_conn = sqlite3.connect(str(dataset_dir / "ads.sqlite"))
    ad_to_media = dict(ads_conn.execute("SELECT ad_id, media_path FROM ads").fetchall())
    ads_conn.close()

    del_conn = sqlite3.connect(str(dataset_dir / "delivery_report.sqlite"))
    del_to_ad = dict(del_conn.execute("SELECT delivery_id, ad_id FROM delivery_report").fetchall())
    del_conn.close()

    seg_conn = sqlite3.connect(str(dataset_dir / "video_segment_metrics.sqlite"))
    seg_rows = seg_conn.execute(
        "SELECT delivery_id, segment_start_ms, segment_end_ms FROM video_segment_metrics"
    ).fetchall()
    seg_conn.close()

    windows: Dict[str, set] = defaultdict(set)
    for did, s_ms, e_ms in seg_rows:
        aid = del_to_ad.get(did)
        mp = ad_to_media.get(aid, "") if aid else ""
        for p in mp.splitlines():
            p = p.strip()
            if p.endswith(".mp4"):
                windows[p].add((int(s_ms), int(e_ms)))

    return {k: sorted(v) for k, v in windows.items()}


def probe_video(video_path: Path) -> Dict[str, Any]:
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(res.stdout)
    dur = float(info["format"].get("duration", 0.0))
    streams = info.get("streams", [])
    vstreams = [s for s in streams if s.get("codec_type") == "video"]
    astreams = [s for s in streams if s.get("codec_type") == "audio"]
    return {
        "duration_sec": round(dur, 2),
        "width": vstreams[0].get("width") if vstreams else None,
        "height": vstreams[0].get("height") if vstreams else None,
        "has_audio": len(astreams) > 0,
    }


def extract_wav(video_path: Path, wav_path: Path) -> bool:
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", str(video_path),
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        str(wav_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return res.returncode == 0 and wav_path.exists() and wav_path.stat().st_size > 100


def extract_frame_at_ts(video_path: Path, ts_sec: float, out_jpg: Path, max_edge: int = 768) -> bool:
    vf = f"scale='if(gt(iw,ih),min({max_edge},iw),-2)':'if(gt(iw,ih),-2,min({max_edge},ih))'"
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{ts_sec:.3f}",
        "-i", str(video_path),
        "-frames:v", "1",
        "-vf", vf,
        "-q:v", "3",
        str(out_jpg),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return res.returncode == 0 and out_jpg.exists() and out_jpg.stat().st_size > 100


def compute_sample_timestamps(duration_sec: float, segment_windows_ms: List[Tuple[int, int]]) -> List[float]:
    """Dense opening + every 2s (<=20s) or 3s (>20s) PLUS exact midpoints of every measured segment window."""
    step = 2.0 if duration_sec <= 20.0 else 3.0
    raw: List[float] = [0.5 if duration_sec > 1.0 else max(0.0, duration_sec * 0.2)]
    if duration_sec > 2.5:
        raw.append(2.0)
    t = 4.0 if duration_sec > 4.5 else step
    while t < duration_sec - 0.35:
        raw.append(round(t, 2))
        t += step
    if duration_sec > 2.5:
        raw.append(round(max(0.5, duration_sec - 0.5), 2))

    # Always include exact midpoint of every video_segment_metrics window
    for s_ms, e_ms in segment_windows_ms:
        mid = ((s_ms + e_ms) / 2.0) / 1000.0
        if 0.0 <= mid < duration_sec:
            raw.append(round(mid, 2))

    raw.sort()
    mid_set = {round(((s + e) / 2.0) / 1000.0, 2) for s, e in segment_windows_ms}
    dedup: List[float] = []
    for ts in raw:
        if not dedup or (ts - dedup[-1]) >= 0.45 or ts in mid_set:
            if dedup and abs(ts - dedup[-1]) < 0.15:
                continue
            dedup.append(ts)
    return dedup


def index_image(rel_path: str, abs_path: Path, base_url: str, model: str) -> Dict[str, Any]:
    b64, w, h = encode_image_resized(abs_path, max_edge=640)
    prompt = (
        "Analyze this ad image and return ONLY a compact flat JSON object with these 6 string/list keys:\n"
        "- \"subjects\": concise 1-2 sentence string of people, objects, exact product type/SKU/color, and item count (e.g., 1 cup vs 2 cups, over-ear headphones vs open-ear earbuds).\n"
        "- \"background_setting\": short string.\n"
        "- \"on_image_text_verbatim\": list of ALL visible text strings copied verbatim (headlines, prices, offers, store addresses, CTAs, disclaimers).\n"
        "- \"language_of_text\": short string (e.g., \"English\", \"Telugu\", \"Spanish\", \"none\").\n"
        "- \"layout_and_crop_notes\": short string describing framing and what is in the bottom quarter vs top three-quarters.\n"
        "- \"notable_details\": short string of logos, bundled offers/discounts, QR codes, or badges.\n"
        "Keep values concise (no nested objects). Do not invent text."
    )
    parsed, meta = call_ollama_vision(
        base_url=base_url,
        model=model,
        prompt=prompt,
        images_b64=[b64],
        stage="media_indexing_image",
        asset_id=rel_path,
        num_predict=380,
    )
    return {
        "media_path": rel_path,
        "media_type": "image",
        "width": w,
        "height": h,
        "model": model,
        "analysis": parsed,
        "meta": meta,
    }


def transcribe_video_audio(rel_path: str, abs_path: Path, whisper_model: Any) -> Dict[str, Any]:
    """Extract 16kHz mono WAV and transcribe with faster-whisper (CPU int8)."""
    transcript_segments: List[Dict[str, Any]] = []
    audio_language: Optional[str] = None
    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "audio.wav"
        if extract_wav(abs_path, wav_path):
            t0 = time.time()
            with wave.open(str(wav_path), "rb") as wf:
                raw_pcm = wf.readframes(wf.getnframes())
            audio_np = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0
            segs, info = whisper_model.transcribe(audio_np, beam_size=3, vad_filter=True)
            audio_language = getattr(info, "language", None)
            for seg in segs:
                txt = seg.text.strip()
                if txt:
                    transcript_segments.append({
                        "start_sec": round(seg.start, 2),
                        "end_sec": round(seg.end, 2),
                        "timestamp": f"{format_ts(seg.start)}–{format_ts(seg.end)}",
                        "text": txt,
                    })
            log_usage(
                provider="local",
                model="faster-whisper-base-int8",
                stage="media_indexing_audio",
                case_id=rel_path,
                input_tokens=0,
                output_tokens=0,
                calls=1,
                duration_sec=time.time() - t0,
            )
    return {
        "audio_language": audio_language,
        "transcript_segments": transcript_segments,
        "full_transcript": " ".join(t["text"] for t in transcript_segments).strip(),
    }


def index_video(
    rel_path: str,
    abs_path: Path,
    segment_windows_ms: List[Tuple[int, int]],
    whisper_model: Any,
    base_url: str,
    model: str,
    audio_cache: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    probe = probe_video(abs_path)
    duration = probe["duration_sec"]

    transcript_segments: List[Dict[str, Any]] = []
    audio_language: Optional[str] = None

    if audio_cache and rel_path in audio_cache:
        cached_a = audio_cache[rel_path]
        audio_language = cached_a.get("audio_language")
        transcript_segments = cached_a.get("transcript_segments", [])
    elif probe["has_audio"] and whisper_model is not None:
        a_res = transcribe_video_audio(rel_path, abs_path, whisper_model)
        audio_language = a_res["audio_language"]
        transcript_segments = a_res["transcript_segments"]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        # 2. Extract keyframes at 2s intervals + measured segment midpoints
        sample_ts = compute_sample_timestamps(duration, segment_windows_ms)
        frames: List[Tuple[float, str]] = []
        for idx, ts in enumerate(sample_ts):
            fjpg = tmp / f"frame_{idx:03d}.jpg"
            if extract_frame_at_ts(abs_path, ts, fjpg, max_edge=512):
                b64 = base64.b64encode(fjpg.read_bytes()).decode("ascii")
                frames.append((ts, b64))

        # 3. Describe keyframes in compact chronological batches of 3
        timeline: List[Dict[str, Any]] = []
        batch_size = 3
        total_vlm_calls = 0
        for i in range(0, len(frames), batch_size):
            batch = frames[i : i + batch_size]
            ts_labels = ", ".join(f"Image {j+1} = {format_ts(ts)} ({ts:.2f}s)" for j, (ts, _) in enumerate(batch))
            prompt = (
                f"These {len(batch)} sequential frames are from a {duration:.1f}s ad video ({ts_labels}). "
                f"Return ONLY compact JSON {{\"frames\": [...]}} with exactly {len(batch)} objects in order, each having:\n"
                "- \"timestamp_sec\": number\n"
                "- \"scene\": short 1-sentence description (people, product, app UI screen, action)\n"
                "- \"on_screen_text\": exact verbatim on-screen text/CTA/offer (\"\" if none)\n"
                "- \"is_product_or_ui_demo\": boolean\n"
                "Be concise and accurate."
            )
            parsed, _ = call_ollama_vision(
                base_url=base_url,
                model=model,
                prompt=prompt,
                images_b64=[b64 for _, b64 in batch],
                stage="media_indexing_video",
                asset_id=f"{rel_path}@{format_ts(batch[0][0])}",
                num_predict=450,
            )
            total_vlm_calls += 1
            frame_items = parsed.get("frames") if isinstance(parsed, dict) else None
            if isinstance(frame_items, list) and len(frame_items) == len(batch):
                for (ts, _), item in zip(batch, frame_items):
                    if isinstance(item, dict):
                        timeline.append({
                            "timestamp_sec": ts,
                            "timestamp": format_ts(ts),
                            "scene": item.get("scene", ""),
                            "on_screen_text": item.get("on_screen_text", ""),
                            "is_product_or_ui_demo": bool(item.get("is_product_or_ui_demo", False)),
                        })
                    else:
                        timeline.append({"timestamp_sec": ts, "timestamp": format_ts(ts), "scene": str(item), "on_screen_text": ""})
            else:
                # Fallback if model didn't return exact array length
                raw_desc = json.dumps(parsed, ensure_ascii=False)[:600]
                for ts, _ in batch:
                    timeline.append({
                        "timestamp_sec": ts,
                        "timestamp": format_ts(ts),
                        "scene": raw_desc,
                        "on_screen_text": "",
                    })

    # 4. Align measured video_segment_metrics windows with timeline + transcript
    measured_windows: List[Dict[str, Any]] = []
    for s_ms, e_ms in segment_windows_ms:
        s_sec = round(s_ms / 1000.0, 2)
        e_sec = round(e_ms / 1000.0, 2)
        frames_in = [
            f for f in timeline
            if (s_sec - 0.6) <= f["timestamp_sec"] <= (e_sec + 0.6)
        ]
        speech_in = [
            t["text"] for t in transcript_segments
            if t["end_sec"] >= s_sec and t["start_sec"] <= e_sec
        ]
        measured_windows.append({
            "segment_start_ms": s_ms,
            "segment_end_ms": e_ms,
            "window_label": f"{format_ts(s_sec)}–{format_ts(e_sec)}",
            "visual_frames": frames_in,
            "spoken_audio": " ".join(speech_in).strip(),
        })

    return {
        "media_path": rel_path,
        "media_type": "video",
        "duration_sec": duration,
        "width": probe["width"],
        "height": probe["height"],
        "has_audio": probe["has_audio"],
        "audio_language": audio_language,
        "transcript_segments": transcript_segments,
        "full_transcript": " ".join(t["text"] for t in transcript_segments).strip(),
        "timeline": timeline,
        "measured_segment_windows": measured_windows,
        "model": model,
        "vlm_batch_calls": total_vlm_calls,
    }


def load_cache(cache_path: Path) -> Dict[str, Any]:
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    return {"version": 1, "items": {}}


def save_cache(cache_path: Path, data: Dict[str, Any]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(cache_path)


def collect_unique_media(dataset_dir: Path) -> Tuple[List[str], List[str]]:
    """Collect all unique physical image & video paths referenced by ads.sqlite (plus any on disk)."""
    conn = sqlite3.connect(str(dataset_dir / "ads.sqlite"))
    rows = conn.execute("SELECT media_path FROM ads").fetchall()
    conn.close()
    paths = set()
    for (mp,) in rows:
        if mp:
            for p in mp.splitlines():
                p = p.strip()
                if p:
                    paths.add(p)
    images = sorted(p for p in paths if p.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
    videos = sorted(p for p in paths if p.lower().endswith((".mp4", ".mov", ".mkv")))
    return images, videos


def main() -> int:
    parser = argparse.ArgumentParser(description="Zero-cost local multimodal media indexer.")
    parser.add_argument("--model", default=os.getenv("OLLAMA_VISION_MODEL", "qwen3.5:4b"))
    parser.add_argument("--base-url", default=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    parser.add_argument("--only-images", action="store_true")
    parser.add_argument("--only-videos", action="store_true")
    parser.add_argument("--only-audio", action="store_true", help="Pre-transcribe all 28 videos with faster-whisper")
    parser.add_argument("--limit", type=int, default=0, help="Max new files to process (0 = all)")
    parser.add_argument("--smoke-test", action="store_true", help="Process 1 image and print output")
    parser.add_argument("--force", action="store_true", help="Re-index already cached items")
    args = parser.parse_args()

    images, videos = collect_unique_media(DATASET_DIR)
    seg_windows = get_video_segment_windows_by_media(DATASET_DIR)
    audio_cache_doc = load_cache(AUDIO_CACHE_PATH)
    audio_items: Dict[str, Any] = audio_cache_doc.setdefault("items", {})

    if args.only_audio:
        todo_audio = [v for v in videos if args.force or v not in audio_items]
        print(f"Transcribing audio for {len(todo_audio)} / {len(videos)} videos...", flush=True)
        if todo_audio:
            from faster_whisper import WhisperModel
            wm = WhisperModel("base", device="cpu", compute_type="int8")
            for idx, rel in enumerate(todo_audio, 1):
                t0 = time.time()
                res = transcribe_video_audio(rel, DATASET_DIR / rel, wm)
                audio_items[rel] = res
                save_cache(AUDIO_CACHE_PATH, audio_cache_doc)
                print(f"  [AUDIO {idx}/{len(todo_audio)}] {rel} -> lang={res['audio_language']}, segs={len(res['transcript_segments'])}, {time.time()-t0:.1f}s", flush=True)
        print(f"Audio transcripts cached: {len(audio_items)} / {len(videos)} -> {AUDIO_CACHE_PATH}")
        return 0

    cache = load_cache(CACHE_PATH)
    items: Dict[str, Any] = cache.setdefault("items", {})

    if args.smoke_test:
        sample_img = images[0]
        print(f"Smoke-testing vision model `{args.model}` on {sample_img}...")
        res = index_image(sample_img, DATASET_DIR / sample_img, args.base_url, args.model)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        items[sample_img] = res
        save_cache(CACHE_PATH, cache)
        return 0

    todo_images = [] if args.only_videos else [p for p in images if args.force or p not in items]
    todo_videos = [] if args.only_images else [p for p in videos if args.force or p not in items]

    print(f"Media inventory: {len(images)} images, {len(videos)} videos.")
    print(f"Already cached: {len(items)}. Remaining: {len(todo_images)} images, {len(todo_videos)} videos.")

    processed = 0

    # Process images first
    for idx, rel in enumerate(todo_images, 1):
        if args.limit and processed >= args.limit:
            break
        t0 = time.time()
        print(f"[IMG {idx}/{len(todo_images)}] {rel} ...", flush=True)
        res = index_image(rel, DATASET_DIR / rel, args.base_url, args.model)
        items[rel] = res
        save_cache(CACHE_PATH, cache)
        processed += 1
        print(f"  done in {time.time() - t0:.1f}s", flush=True)

    # Load faster-whisper lazily only if there are videos not yet in audio_items
    whisper_model = None
    need_whisper = any(v not in audio_items for v in todo_videos)
    if todo_videos and need_whisper and (not args.limit or processed < args.limit):
        from faster_whisper import WhisperModel
        print("Loading faster-whisper (base, cpu, int8)...", flush=True)
        whisper_model = WhisperModel("base", device="cpu", compute_type="int8")

    for idx, rel in enumerate(todo_videos, 1):
        if args.limit and processed >= args.limit:
            break
        t0 = time.time()
        wins = seg_windows.get(rel, [])
        print(f"[VID {idx}/{len(todo_videos)}] {rel} (measured windows={len(wins)}) ...", flush=True)
        res = index_video(rel, DATASET_DIR / rel, wins, whisper_model, args.base_url, args.model, audio_cache=audio_items)
        items[rel] = res
        save_cache(CACHE_PATH, cache)
        processed += 1
        print(f"  done in {time.time() - t0:.1f}s (frames={len(res['timeline'])}, transcript_segs={len(res['transcript_segments'])})", flush=True)

    print(f"\nIndexing complete! Total cached items: {len(items)} / {len(images) + len(videos)} -> {CACHE_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
