#!/usr/bin/env python3
"""
Video Caption Pipeline
Extracts frames + audio from video, runs vision model + whisper, merges by timestamp.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Frame extraction (ffmpeg)
# ---------------------------------------------------------------------------

def extract_frames(video_path: str, out_dir: str, fps: float = 2.0, resolution: str = "1280:-1") -> list[dict]:
    """Extract frames at given fps. Returns list of {path, timestamp_sec}."""
    os.makedirs(out_dir, exist_ok=True)
    pattern = os.path.join(out_dir, "frame_%06d.jpg")
    cmd = [
        "ffmpeg", "-i", video_path,
        "-vf", f"fps={fps},scale={resolution}",
        "-q:v", "2",
        "-y", pattern
    ]
    subprocess.run(cmd, capture_output=True, check=True)

    frames = []
    for f in sorted(Path(out_dir).glob("frame_*.jpg")):
        idx = int(f.stem.split("_")[1]) - 1  # 1-indexed from ffmpeg
        frames.append({
            "path": str(f),
            "timestamp": idx / fps,
            "index": idx
        })
    return frames


def extract_audio(video_path: str, out_path: str) -> str:
    """Extract audio track to wav."""
    cmd = [
        "ffmpeg", "-i", video_path,
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        "-y", out_path
    ]
    subprocess.run(cmd, capture_output=True, check=True)
    return out_path


# ---------------------------------------------------------------------------
# Audio transcription (mlx-whisper)
# ---------------------------------------------------------------------------

def transcribe_audio(audio_path: str, model: str = "base") -> list[dict]:
    """Transcribe audio and return timestamped segments (uses faster-whisper on Windows)."""
    from faster_whisper import WhisperModel

    # Map mlx-community HF repo names to faster-whisper model size names
    _size_map = {
        "mlx-community/whisper-large-v3-turbo": "large-v3",
        "mlx-community/whisper-large-v3": "large-v3",
        "mlx-community/whisper-medium": "medium",
        "mlx-community/whisper-small": "small",
        "mlx-community/whisper-base": "base",
        "mlx-community/whisper-tiny": "tiny",
    }
    model_size = _size_map.get(model, model)

    print(f"  Transcribing audio with faster-whisper ({model_size})...")
    t0 = time.time()
    wm = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments_iter, _ = wm.transcribe(audio_path, word_timestamps=True)
    elapsed = time.time() - t0
    print(f"  Audio done in {elapsed:.1f}s")

    segments = []
    for seg in segments_iter:
        segments.append({
            "start": seg.start,
            "end": seg.end,
            "text": seg.text.strip(),
            "words": [{"word": w.word, "start": w.start, "end": w.end} for w in (seg.words or [])],
        })
    return segments


# ---------------------------------------------------------------------------
# OCR (macOS Vision framework)
# ---------------------------------------------------------------------------

OCR_BINARY = os.path.join(os.path.dirname(__file__), "ocr_vision")

def ocr_frame(frame_path: str) -> str:
    """Run macOS Vision OCR on a frame. Returns extracted text."""
    if not os.path.exists(OCR_BINARY):
        return ""
    try:
        result = subprocess.run(
            [OCR_BINARY, frame_path],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (subprocess.TimeoutExpired, Exception):
        pass
    return ""


# ---------------------------------------------------------------------------
# Vision analysis
# ---------------------------------------------------------------------------

def _get_speech_context(timestamp: float, audio_segments: list[dict], window: float = 10.0) -> str:
    """Get speech text around a timestamp (within window seconds)."""
    if not audio_segments:
        return ""
    overlapping = [seg["text"] for seg in audio_segments
                   if seg["end"] >= timestamp - window and seg["start"] <= timestamp + window]
    return " ".join(overlapping).strip()


def analyze_frames_ollama(frames: list[dict], prompt: str, model: str = "moondream", batch_size: int = 4, audio_segments: list[dict] = None) -> list[dict]:
    """Analyze frames with Ollama vision model. Sends one frame at a time (Ollama limitation)."""
    import base64
    import urllib.request

    print(f"  Using Ollama model: {model}")
    if audio_segments:
        print(f"  Audio context: {len(audio_segments)} segments available")
    results = []
    total = len(frames)

    for i in range(0, total, batch_size):
        batch = frames[i:i + batch_size]
        batch_paths = [f["path"] for f in batch]
        ts_start = batch[0]["timestamp"]
        ts_end = batch[-1]["timestamp"]

        # Build prompt with audio + OCR context if available
        speech = _get_speech_context(ts_start, audio_segments) if audio_segments else ""

        # Ollama supports one image per request
        descriptions = []
        for fp in batch_paths:
            # OCR context per frame
            ocr_text = ocr_frame(fp) if os.path.exists(OCR_BINARY) else ""

            full_prompt = prompt
            if ocr_text:
                full_prompt = f'Text visible in image: "{ocr_text[:500]}"\n\n{full_prompt}'
            if speech:
                full_prompt = f'The speaker is saying: "{speech[:300]}"\n\n{full_prompt}'
            with open(fp, "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode()

            payload = json.dumps({
                "model": model,
                "prompt": full_prompt,
                "images": [img_b64],
                "stream": False,
                "options": {"num_predict": 300, "repeat_penalty": 1.3},
            }).encode()

            req = urllib.request.Request(
                "http://localhost:11434/api/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
            )

            print(f"  Analyzing frame {i + len(descriptions) + 1}/{total} ({batch[len(descriptions)]['timestamp']:.1f}s)...")
            t1 = time.time()
            with urllib.request.urlopen(req, timeout=120) as resp:
                result = json.loads(resp.read())
            elapsed = time.time() - t1
            # Qwen3-VL splits into thinking + response; use response, fall back to thinking
            text = result.get("response", "").strip()
            if not text:
                text = result.get("thinking", "").strip()
            # Strip thinking preamble that leaks into response
            text = re.sub(r'^(?:So,?\s+)?(?:let\'s\s+(?:see|look|analyze)[.,]?\s*)+', '', text, flags=re.IGNORECASE).strip()
            text = re.sub(r'^(?:Got it,?\s*)+', '', text, flags=re.IGNORECASE).strip()
            text = re.sub(r'^The (?:user provided|question is)\s+.*?(?:The image|This)\s+', 'The ', text, flags=re.IGNORECASE).strip()
            descriptions.append(text)
            print(f"    Done in {elapsed:.1f}s")

        combined = " | ".join(descriptions) if len(descriptions) > 1 else descriptions[0]

        results.append({
            "frame_start": i,
            "frame_end": min(i + batch_size - 1, total - 1),
            "timestamp_start": ts_start,
            "timestamp_end": ts_end,
            "frame_paths": batch_paths,
            "description": combined,
        })

    return results


def analyze_frames_mlx(frames: list[dict], prompt: str, model: str = "lmstudio-community/Qwen3-VL-4B-Instruct-MLX-4bit", batch_size: int = 4, audio_segments: list[dict] = None) -> list[dict]:
    """Analyze frames with mlx-vlm vision model. Single-turn per frame (no thinking overhead)."""
    from mlx_vlm import load, generate
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config

    print(f"  Loading vision model {model}...")
    t0 = time.time()
    vlm_model, vlm_processor = load(model)
    config = load_config(model)
    print(f"  Model loaded in {time.time() - t0:.1f}s")

    results = []
    total = len(frames)

    for i in range(0, total, batch_size):
        batch = frames[i:i + batch_size]
        batch_paths = [f["path"] for f in batch]
        ts_start = batch[0]["timestamp"]
        ts_end = batch[-1]["timestamp"]

        speech = _get_speech_context(ts_start, audio_segments) if audio_segments else ""

        # One frame at a time (single-turn = image tokens work correctly)
        descriptions = []
        for fp in batch_paths:
            full_prompt = prompt
            if speech:
                full_prompt = f'The speaker is saying: "{speech[:300]}"\n\n{full_prompt}'

            formatted = apply_chat_template(vlm_processor, config, full_prompt, num_images=1)

            print(f"  Analyzing frame {i + len(descriptions) + 1}/{total} ({batch[len(descriptions)]['timestamp']:.1f}s)...")
            t1 = time.time()
            output = generate(vlm_model, vlm_processor, formatted, [fp], max_tokens=300, verbose=False)
            elapsed = time.time() - t1
            text = output.text if hasattr(output, 'text') else str(output)
            text = text.strip()
            descriptions.append(text)
            print(f"    Done in {elapsed:.1f}s")

        combined = " | ".join(descriptions) if len(descriptions) > 1 else descriptions[0]

        results.append({
            "frame_start": i,
            "frame_end": min(i + batch_size - 1, total - 1),
            "timestamp_start": ts_start,
            "timestamp_end": ts_end,
            "frame_paths": batch_paths,
            "description": combined,
        })

    return results


_qwen35_patched = False

def _patch_qwen35_processor():
    """Patch Qwen3.5-VL fast image processor to work with mlx-vlm."""
    global _qwen35_patched
    if _qwen35_patched:
        return
    try:
        import transformers.models.qwen2_vl.image_processing_qwen2_vl_fast as fm
        if hasattr(fm, 'Qwen2VLImageProcessorFast'):
            orig = fm.Qwen2VLImageProcessorFast.preprocess
            def patched(self, images=None, videos=None, **kw):
                kw['return_tensors'] = 'pt'
                return orig(self, images=images, videos=videos, **kw)
            fm.Qwen2VLImageProcessorFast.preprocess = patched
            _qwen35_patched = True
    except ImportError:
        pass


def analyze_frames(frames: list[dict], prompt: str, model: str = "qwen3-vl:4b", batch_size: int = 4, audio_segments: list[dict] = None, engine: str = "ollama") -> list[dict]:
    """Route to appropriate backend based on engine flag."""
    if engine == "fast":
        fast_model = model if "/" in model else "mlx-community/Qwen2-VL-2B-Instruct-4bit"
        # Patch for Qwen3.5 fast image processor compatibility
        _patch_qwen35_processor()
        return analyze_frames_mlx(frames, prompt, model=fast_model, batch_size=batch_size, audio_segments=audio_segments)
    elif engine == "mlx":
        mlx_model = model if "/" in model else "dealignai/Qwen3.5-VL-4B-4bit-MLX-CRACK"
        _patch_qwen35_processor()
        return analyze_frames_mlx(frames, prompt, model=mlx_model, batch_size=batch_size, audio_segments=audio_segments)
    else:
        ollama_model = model.replace("ollama:", "") if model.startswith("ollama:") else model
        return analyze_frames_ollama(frames, prompt, model=ollama_model, batch_size=batch_size, audio_segments=audio_segments)


# ---------------------------------------------------------------------------
# AutoGaze frame filtering — pre-filter with 3M param patch selector
# ---------------------------------------------------------------------------

def autogaze_filter_frames(frames: list[dict], similarity_threshold: float = 0.6, min_patches: int = 3, task_loss: float = 0.7, gaze_batch: int = 16, max_gap_sec: float = 5.0) -> tuple[list[dict], dict]:
    """Use AutoGaze to select informative + novel frames, skipping static/redundant ones.

    Returns:
        selected_frames: filtered list of frames worth sending to VLM
        stats: dict with filtering statistics
    """
    import numpy as np
    from PIL import Image

    # Lazy load
    sys.path.insert(0, os.path.expanduser("~/Projects/autogaze-mlx"))
    from autogaze_mlx.model import AutoGaze
    from autogaze_mlx.processor import AutoGazeProcessor
    import mlx.core as mx

    print("  Loading AutoGaze model (3M params, ~12MB)...")
    t0 = time.time()
    model = AutoGaze.from_pretrained("nvidia/AutoGaze")
    processor = AutoGazeProcessor(size=224)
    print(f"  AutoGaze loaded in {time.time() - t0:.1f}s")

    total = len(frames)
    patch_counts = []
    patch_sets = []

    # Batch-load frames as numpy arrays for speed (avoid per-frame PIL overhead)
    print(f"  Scoring {total} frames with AutoGaze...")
    t0 = time.time()

    # Pre-load all frame paths for batch processing
    all_paths = [f["path"] for f in frames]

    for batch_start in range(0, total, gaze_batch):
        batch_end = min(batch_start + gaze_batch, total)
        batch_paths = all_paths[batch_start:batch_end]
        batch_size = len(batch_paths)

        # Fast batch load: use numpy directly, resize via PIL (minimal overhead)
        np_frames = np.empty((batch_size, 224, 224, 3), dtype=np.float32)
        for j, fp in enumerate(batch_paths):
            img = Image.open(fp)
            if img.size != (224, 224):
                img = img.resize((224, 224), Image.BILINEAR)  # BILINEAR faster than BICUBIC
            np_frames[j] = np.asarray(img, dtype=np.float32)
        # Rescale to [-1, 1]
        np_frames = np_frames / 127.5 - 1.0
        video = mx.array(np_frames)[None]  # (1, batch, 224, 224, 3)

        # Run AutoGaze
        result = model(video, gazing_ratio=0.75, task_loss_requirement=task_loss)
        mx.eval(result["gazing_pos"], result["if_padded_gazing"], result["num_gazing_each_frame"])

        pos = result["gazing_pos"][0]
        padded = result["if_padded_gazing"][0]
        frame_counts = result["num_gazing_each_frame"]

        offset = 0
        for i in range(batch_size):
            count = frame_counts[i].item()
            frame_pos = pos[offset:offset + count]
            frame_pad = padded[offset:offset + count]

            # Extract non-padded patch indices (vectorized)
            pos_np = np.array(frame_pos.tolist())
            pad_np = np.array(frame_pad.tolist())
            real_mask = ~pad_np
            real_patches = frozenset((pos_np[real_mask] - i * model.num_vision_tokens).tolist()) if real_mask.any() else frozenset()

            patch_counts.append(len(real_patches))
            patch_sets.append(real_patches)
            offset += count

        # Progress every 10%
        pct = (batch_end / total) * 100
        if batch_start == 0 or pct % 10 < (gaze_batch / total * 100):
            elapsed = time.time() - t0
            fps_now = batch_end / elapsed if elapsed > 0 else 0
            eta = (total - batch_end) / fps_now if fps_now > 0 else 0
            print(f"    {batch_end}/{total} ({pct:.0f}%) — {fps_now:.1f} fps, ETA {eta:.0f}s")

    gaze_time = time.time() - t0
    gaze_fps = total / gaze_time

    # Frame selection: keep frames that are informative AND different from previous
    # Temporal guarantee: never skip more than max_gap_sec without a keyframe
    selected = []
    prev_patches = frozenset()
    last_kept_ts = -max_gap_sec  # ensure first frame is always eligible
    for i, frame in enumerate(frames):
        n_patches = patch_counts[i]
        curr_patches = patch_sets[i]
        ts = frame.get("timestamp", i)
        gap = ts - last_kept_ts

        # Temporal guarantee: if we haven't kept a frame in max_gap_sec, force-keep
        # this one (pick the one with most patches in the gap)
        if gap >= max_gap_sec:
            selected.append(frame)
            prev_patches = curr_patches
            last_kept_ts = ts
            continue

        # Skip frames with too few informative patches
        if n_patches < min_patches:
            continue

        # Scene change detection: Jaccard similarity with previous selected frame
        if prev_patches:
            intersection = len(curr_patches & prev_patches)
            union = len(curr_patches | prev_patches)
            similarity = intersection / union if union > 0 else 1.0
            if similarity > similarity_threshold:
                continue

        selected.append(frame)
        prev_patches = curr_patches
        last_kept_ts = ts

    # Always include last frame
    if frames and len(frames) > 1 and (not selected or selected[-1] != frames[-1]):
        selected.append(frames[-1])

    stats = {
        "total_frames": total,
        "selected_frames": len(selected),
        "reduction_pct": (1 - len(selected) / total) * 100 if total > 0 else 0,
        "avg_patches": sum(patch_counts) / len(patch_counts) if patch_counts else 0,
        "gaze_time_sec": gaze_time,
        "gaze_fps": gaze_fps,
    }

    return selected, stats


# ---------------------------------------------------------------------------
# Merge audio + vision by timestamps
# ---------------------------------------------------------------------------

def merge_streams(vision_results: list[dict], audio_segments: list[dict], frames: list[dict] = None, batch_size: int = 4) -> list[dict]:
    """Merge vision descriptions with overlapping audio segments.
    If no vision results, create segments from audio. If no audio, use vision only."""
    merged = []

    if vision_results:
        for vr in vision_results:
            ts_start = vr["timestamp_start"]
            ts_end = vr["timestamp_end"]

            overlapping_audio = []
            for aseg in audio_segments:
                if aseg["end"] >= ts_start - 0.5 and aseg["start"] <= ts_end + 0.5:
                    overlapping_audio.append(aseg)

            speech_text = " ".join(a["text"] for a in overlapping_audio) if overlapping_audio else ""

            merged.append({
                "timestamp_start": ts_start,
                "timestamp_end": ts_end,
                "visual": vr["description"],
                "speech": speech_text,
                "frame_paths": vr["frame_paths"],
            })
    elif audio_segments:
        # Audio-only mode: create segments from audio
        for aseg in audio_segments:
            frame_paths = []
            if frames:
                frame_paths = [f["path"] for f in frames
                              if aseg["start"] - 0.5 <= f["timestamp"] <= aseg["end"] + 0.5]
            merged.append({
                "timestamp_start": aseg["start"],
                "timestamp_end": aseg["end"],
                "visual": "",
                "speech": aseg["text"],
                "frame_paths": frame_paths[:4],
            })

    return merged


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def save_results(merged: list[dict], output_path: str, video_info: dict):
    """Save merged results as JSON."""
    data = {
        "video": video_info,
        "segments": merged,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"  Results saved to {output_path}")


def get_video_info(video_path: str) -> dict:
    """Get video metadata via ffprobe."""
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", video_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    probe = json.loads(result.stdout)

    video_stream = next((s for s in probe["streams"] if s["codec_type"] == "video"), {})
    audio_stream = next((s for s in probe["streams"] if s["codec_type"] == "audio"), None)

    return {
        "path": video_path,
        "filename": os.path.basename(video_path),
        "duration": float(probe["format"].get("duration", 0)),
        "width": int(video_stream.get("width", 0)),
        "height": int(video_stream.get("height", 0)),
        "fps": eval(video_stream.get("r_frame_rate", "0/1")),
        "has_audio": audio_stream is not None,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Video Caption Pipeline")
    parser.add_argument("video", help="Path to video file or URL (YouTube, etc.)")
    parser.add_argument("--fps", type=float, default=2.0, help="Frame extraction rate (default: 2)")
    parser.add_argument("--resolution", default="1280:-1", help="Frame resolution (default: 1280:-1)")
    parser.add_argument("--batch", type=int, default=4, help="Frames per vision batch (default: 4)")
    parser.add_argument("--vision-model", default="qwen3-vl:4b",
                        help="Vision model (Ollama name or HF repo)")
    parser.add_argument("--whisper-model", default="base",
                        help="Whisper model size (tiny/base/small/medium/large-v3) or mlx-community HF repo name")
    parser.add_argument("--prompt", default="Describe this screenshot. For each section visible, list: the heading, all options/items shown, and any numbers or values displayed.",
                        help="Vision model prompt")
    parser.add_argument("--output", default=None, help="Output JSON path (default: <video>.captions.json)")
    parser.add_argument("--work-dir", default=None, help="Working directory for temp files")
    parser.add_argument("--skip-audio", action="store_true", help="Skip audio transcription")
    parser.add_argument("--skip-vision", action="store_true", help="Skip vision analysis")
    parser.add_argument("--engine", choices=["ollama", "mlx", "fast"], default="mlx",
                        help="Inference engine: mlx=Qwen3.5-VL-4B (~8s/frame, most detailed), "
                             "fast=Qwen2-VL-2B (~5s/frame, good quality), ollama=Ollama API")
    parser.add_argument("--autogaze", action="store_true", default=True,
                        help="Use AutoGaze to pre-filter frames (default: on)")
    parser.add_argument("--no-autogaze", dest="autogaze", action="store_false",
                        help="Disable AutoGaze pre-filtering")
    parser.add_argument("--gaze-similarity", type=float, default=0.4,
                        help="AutoGaze Jaccard similarity threshold for dedup (0-1, lower=more aggressive, default: 0.4)")
    parser.add_argument("--gaze-min-patches", type=int, default=3,
                        help="Min informative patches to keep a frame (default: 3)")
    parser.add_argument("--gaze-max-gap", type=float, default=5.0,
                        help="Max seconds between keyframes — temporal guarantee (default: 5.0)")
    parser.add_argument("--budget", type=float, default=None,
                        help="Target processing time as multiplier of video duration (e.g., 1.0=realtime, 2.0=2x slower). "
                             "AutoGaze will select only the top N most novel frames to fit the budget.")
    parser.add_argument("--serve", action="store_true", help="Start web viewer after processing")
    parser.add_argument("--port", type=int, default=8400, help="Web viewer port (default: 8400)")

    args = parser.parse_args()

    # Handle URLs: download with yt-dlp
    video_input = args.video
    if video_input.startswith("http://") or video_input.startswith("https://"):
        print("Downloading video from URL...")
        dl_dir = os.path.join(tempfile.gettempdir(), "video-caption-dl")
        os.makedirs(dl_dir, exist_ok=True)
        cmd = [
            "yt-dlp", "-f", "bestvideo[height<=1080]+bestaudio/best[height<=1080]",
            "--merge-output-format", "mp4",
            "-o", os.path.join(dl_dir, "%(title)s.%(ext)s"),
            "--print", "after_move:filepath",
            video_input
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        video_path = result.stdout.strip().split("\n")[-1]
        print(f"  Downloaded: {video_path}")
    else:
        video_path = os.path.abspath(video_input)

    if not os.path.exists(video_path):
        print(f"Error: {video_path} not found")
        sys.exit(1)

    # Setup working directory
    video_name = Path(video_path).stem
    work_dir = args.work_dir or os.path.join(os.path.dirname(video_path), f".{video_name}_caption")
    frames_dir = os.path.join(work_dir, "frames")
    audio_path = os.path.join(work_dir, "audio.wav")
    output_path = args.output or os.path.join(os.path.dirname(video_path), f"{video_name}.captions.json")

    os.makedirs(work_dir, exist_ok=True)

    print("Video Caption Pipeline")
    print(f"  Video: {video_path}")
    print(f"  Work dir: {work_dir}")
    print()

    steps = 5 if args.autogaze else 4
    step = 0

    # 1. Get video info
    step += 1
    print(f"[{step}/{steps}] Getting video info...")
    video_info = get_video_info(video_path)
    print(f"  {video_info['width']}x{video_info['height']} @ {video_info['fps']:.1f}fps, {video_info['duration']:.1f}s")
    print()

    # 2. Extract frames
    step += 1
    print(f"[{step}/{steps}] Extracting frames at {args.fps} fps, {args.resolution}...")
    frames = extract_frames(video_path, frames_dir, fps=args.fps, resolution=args.resolution)
    print(f"  Extracted {len(frames)} frames")
    print()

    # 3. AutoGaze pre-filter (optional but default-on)
    gaze_stats = None
    if args.autogaze and not args.skip_vision:
        step += 1
        print(f"[{step}/{steps}] AutoGaze pre-filtering...")
        frames, gaze_stats = autogaze_filter_frames(
            frames,
            similarity_threshold=args.gaze_similarity,
            min_patches=args.gaze_min_patches,
            max_gap_sec=args.gaze_max_gap,
        )
        print(f"  Selected {gaze_stats['selected_frames']}/{gaze_stats['total_frames']} frames "
              f"({gaze_stats['reduction_pct']:.0f}% reduction)")
        print(f"  AutoGaze speed: {gaze_stats['gaze_fps']:.0f} frames/sec "
              f"({gaze_stats['gaze_time_sec']:.1f}s total)")

        # Budget-aware frame capping
        dur = video_info["duration"]
        if args.budget and dur > 0:
            budget_sec = dur * args.budget
            vlm_budget = budget_sec - gaze_stats['gaze_time_sec']
            vlm_per_frame = 5 if args.engine == "fast" else 8  # Qwen2-VL-2B ~5s, Qwen3.5-VL-4B ~8s
            max_vlm_frames = max(2, int(vlm_budget / vlm_per_frame))
            if len(frames) > max_vlm_frames:
                # Evenly space from the selected frames
                step = len(frames) / max_vlm_frames
                capped = [frames[int(i * step)] for i in range(max_vlm_frames)]
                # Ensure first and last are included
                if capped[0] != frames[0]:
                    capped[0] = frames[0]
                if capped[-1] != frames[-1]:
                    capped[-1] = frames[-1]
                frames = capped
                print(f"  Budget {args.budget}x: capped to {len(frames)} frames "
                      f"(~{len(frames) * vlm_per_frame}s VLM, total ~{gaze_stats['gaze_time_sec'] + len(frames) * vlm_per_frame:.0f}s "
                      f"for {dur:.0f}s video)")
            gaze_stats["budget_capped_to"] = len(frames)

        vlm_sec = 5 if args.engine == "fast" else 8
        vlm_estimate = len(frames) * vlm_sec
        ratio = dur / (gaze_stats['gaze_time_sec'] + vlm_estimate) if dur > 0 else 0
        print(f"  Estimated: ~{vlm_estimate:.0f}s VLM ({args.engine}) + ~{gaze_stats['gaze_time_sec']:.0f}s gaze = {ratio:.2f}x realtime")
        print()

    # 4. Transcribe audio
    step += 1
    audio_segments = []
    if not args.skip_audio and video_info["has_audio"]:
        print(f"[{step}/{steps}] Transcribing audio...")
        extract_audio(video_path, audio_path)
        audio_segments = transcribe_audio(audio_path, model=args.whisper_model)
        print(f"  Got {len(audio_segments)} segments")
    else:
        print(f"[{step}/{steps}] Skipping audio" + (" (no audio track)" if not video_info["has_audio"] else ""))
    print()

    # 5. Vision analysis (on filtered frames)
    step += 1
    vision_results = []
    if not args.skip_vision:
        print(f"[{step}/{steps}] Analyzing {len(frames)} frames with vision model...")
        vision_results = analyze_frames(frames, args.prompt, model=args.vision_model, batch_size=args.batch, audio_segments=audio_segments, engine=args.engine)
        print(f"  Got {len(vision_results)} descriptions")
    else:
        print(f"[{step}/{steps}] Skipping vision analysis")
    print()

    # Merge and save
    print("Merging streams...")
    merged = merge_streams(vision_results, audio_segments, frames=frames, batch_size=args.batch)

    # Include gaze stats in output
    if gaze_stats:
        video_info["autogaze"] = gaze_stats
    save_results(merged, output_path, video_info)

    print(f"\nDone! {len(merged)} segments written to {output_path}")
    if gaze_stats:
        print(f"  AutoGaze saved ~{gaze_stats['reduction_pct']:.0f}% of VLM calls")

    if args.serve:
        print(f"\nStarting web viewer on port {args.port}...")
        from serve import run_server
        run_server(output_path, port=args.port)


if __name__ == "__main__":
    main()
