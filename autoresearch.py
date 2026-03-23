#!/usr/bin/env python3
"""
Autoresearch: Autonomous experiment runner for vision model optimization.
Inspired by Karpathy's autoresearch — define a scalar metric, run many experiments, keep what works.

Scores each experiment on:
  - Accuracy: keyword hits from ground truth (0-100)
  - Hallucination: penalty for forbidden keywords (-20 each)
  - Speed: seconds per frame
  - Combined score: accuracy - hallucination_penalty - speed_penalty
"""

import base64
import json
import os
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Test set with ground truth
# ---------------------------------------------------------------------------

WORK_DIR = "/var/folders/ln/c6ydzpys0fd4rnwyqlp227v00000gp/T/video-caption-dl/.WP Multitool Showcase_caption"
FRAMES_DIR = os.path.join(WORK_DIR, "frames")
AUDIO_PATH = os.path.join(WORK_DIR, "audio.wav")

TEST_SET = [
    {
        "frame": "frame_000001.jpg",
        "label": "person-talking",
        "timestamp": 0.0,  # frame index 0, fps=0.1
        "required": ["person", "bald", "beard", "hoodie", "staircase"],
        "bonus": ["wooden", "steps", "railing", "dark"],
        "forbidden": ["website", "dashboard", "plugin", "code", "button", "fruit", "cherry"],
    },
    {
        "frame": "frame_000011.jpg",
        "label": "product-website",
        "timestamp": 100.0,
        "required": ["wpmultitool", "website", "media management", "utilities"],
        "bonus": ["shortcode inspector", "image manager", "dashboard widget", "find slow callbacks", "package downloader"],
        "forbidden": ["person talking", "fruit", "cherry", "animal"],
    },
    {
        "frame": "frame_000030.jpg",
        "label": "database-optimizer",
        "timestamp": 290.0,
        "required": ["database optimizer", "wordpress", "transients", "revisions"],
        "bonus": ["wp cron", "orphaned", "database tables", "clear", "optimize", "action scheduler"],
        "forbidden": ["person talking", "fruit", "cherry", "animal"],
    },
    {
        "frame": "frame_000050.jpg",
        "label": "autoload-optimizer",
        "timestamp": 490.0,
        "required": ["autoload", "wordpress", "options"],
        "bonus": ["avatar_default", "blog_charset", "cloudflare", "serialized", "json", "protected", "core"],
        "forbidden": ["person talking", "fruit", "cherry", "animal"],
    },
    {
        "frame": "frame_000070.jpg",
        "label": "slow-callbacks",
        "timestamp": 690.0,
        "required": ["slow callbacks", "wordpress", "url"],
        "bonus": ["wpmultitool.com", "testing", "profiling", "purge", "settings"],
        "forbidden": ["person talking", "fruit", "cherry", "animal"],
    },
    {
        "frame": "frame_000084.jpg",
        "label": "plugins-list",
        "timestamp": 830.0,
        "required": ["plugins", "wordpress", "cloudflare"],
        "bonus": ["redis object cache", "wp multitool", "marcin", "version", "4.14.2"],
        "forbidden": ["person talking", "fruit", "cherry", "animal"],
    },
]

# ---------------------------------------------------------------------------
# Experiment configurations
# ---------------------------------------------------------------------------

EXPERIMENTS = [
    # Model comparisons
    {"name": "qwen3-8b-default", "model": "qwen3-vl:8b", "num_predict": 200, "prompt": "Describe exactly what you see in this image. Be precise - only describe what is actually visible.", "resolution": None, "repeat_penalty": 1.0, "temperature": 0.0},
    {"name": "qwen3-4b-default", "model": "qwen3-vl:4b", "num_predict": 200, "prompt": "Describe exactly what you see in this image. Be precise - only describe what is actually visible.", "resolution": None, "repeat_penalty": 1.0, "temperature": 0.0},

    # Prompt variations
    {"name": "qwen3-8b-ocr-prompt", "model": "qwen3-vl:8b", "num_predict": 200, "prompt": "Read all text visible in this screenshot. List the page title, menu items, buttons, and any data shown. Be exhaustive.", "resolution": None, "repeat_penalty": 1.0, "temperature": 0.0},
    {"name": "qwen3-8b-short-prompt", "model": "qwen3-vl:8b", "num_predict": 200, "prompt": "What is shown in this image?", "resolution": None, "repeat_penalty": 1.0, "temperature": 0.0},
    {"name": "qwen3-8b-structured", "model": "qwen3-vl:8b", "num_predict": 300, "prompt": "Analyze this image. Output: TYPE (screenshot/photo/diagram), MAIN_CONTENT (what is this), KEY_TEXT (important text visible), DETAILS (specific elements).", "resolution": None, "repeat_penalty": 1.0, "temperature": 0.0},

    # Token limits
    {"name": "qwen3-8b-tok100", "model": "qwen3-vl:8b", "num_predict": 100, "prompt": "Describe exactly what you see in this image. Be precise - only describe what is actually visible.", "resolution": None, "repeat_penalty": 1.0, "temperature": 0.0},
    {"name": "qwen3-8b-tok300", "model": "qwen3-vl:8b", "num_predict": 300, "prompt": "Describe exactly what you see in this image. Be precise - only describe what is actually visible.", "resolution": None, "repeat_penalty": 1.0, "temperature": 0.0},

    # Repeat penalty
    {"name": "qwen3-8b-rp1.3", "model": "qwen3-vl:8b", "num_predict": 200, "prompt": "Describe exactly what you see in this image. Be precise - only describe what is actually visible.", "resolution": None, "repeat_penalty": 1.3, "temperature": 0.0},

    # Temperature
    {"name": "qwen3-8b-temp0.3", "model": "qwen3-vl:8b", "num_predict": 200, "prompt": "Describe exactly what you see in this image. Be precise - only describe what is actually visible.", "resolution": None, "repeat_penalty": 1.0, "temperature": 0.3},

    # Resolution scaling (resize before sending)
    {"name": "qwen3-8b-720p", "model": "qwen3-vl:8b", "num_predict": 200, "prompt": "Describe exactly what you see in this image. Be precise - only describe what is actually visible.", "resolution": 720, "repeat_penalty": 1.0, "temperature": 0.0},
    {"name": "qwen3-8b-480p", "model": "qwen3-vl:8b", "num_predict": 200, "prompt": "Describe exactly what you see in this image. Be precise - only describe what is actually visible.", "resolution": 480, "repeat_penalty": 1.0, "temperature": 0.0},

    # Thinking mode off (Qwen3 /no_think)
    {"name": "qwen3-8b-nothink", "model": "qwen3-vl:8b", "num_predict": 200, "prompt": "/no_think Describe exactly what you see in this image. Be precise - only describe what is actually visible.", "resolution": None, "repeat_penalty": 1.0, "temperature": 0.0},
    {"name": "qwen3-4b-nothink", "model": "qwen3-vl:4b", "num_predict": 200, "prompt": "/no_think Describe exactly what you see in this image. Be precise - only describe what is actually visible.", "resolution": None, "repeat_penalty": 1.0, "temperature": 0.0},

    # Best combos (added after initial results if needed)
    {"name": "qwen3-8b-ocr-720p", "model": "qwen3-vl:8b", "num_predict": 200, "prompt": "Read all text visible in this screenshot. List the page title, menu items, buttons, and any data shown. Be exhaustive.", "resolution": 720, "repeat_penalty": 1.0, "temperature": 0.0},
    {"name": "qwen3-4b-ocr-prompt", "model": "qwen3-vl:4b", "num_predict": 200, "prompt": "Read all text visible in this screenshot. List the page title, menu items, buttons, and any data shown. Be exhaustive.", "resolution": None, "repeat_penalty": 1.0, "temperature": 0.0},

    # Audio context experiments — top performers re-tested with speech context
    {"name": "qwen3-4b-audio-short", "model": "qwen3-vl:4b", "num_predict": 200, "prompt": "What is shown in this image?", "resolution": None, "repeat_penalty": 1.0, "temperature": 0.0, "audio_context": True},
    {"name": "qwen3-4b-audio-default", "model": "qwen3-vl:4b", "num_predict": 200, "prompt": "Describe exactly what you see in this image. Be precise - only describe what is actually visible.", "resolution": None, "repeat_penalty": 1.0, "temperature": 0.0, "audio_context": True},
    {"name": "qwen3-8b-audio-short", "model": "qwen3-vl:8b", "num_predict": 200, "prompt": "What is shown in this image?", "resolution": None, "repeat_penalty": 1.0, "temperature": 0.0, "audio_context": True},
    {"name": "qwen3-8b-audio-default", "model": "qwen3-vl:8b", "num_predict": 200, "prompt": "Describe exactly what you see in this image. Be precise - only describe what is actually visible.", "resolution": None, "repeat_penalty": 1.0, "temperature": 0.0, "audio_context": True},
    {"name": "qwen3-4b-audio-tok300", "model": "qwen3-vl:4b", "num_predict": 300, "prompt": "What is shown in this image?", "resolution": None, "repeat_penalty": 1.0, "temperature": 0.0, "audio_context": True},
    {"name": "qwen3-8b-audio-tok300", "model": "qwen3-vl:8b", "num_predict": 300, "prompt": "Describe exactly what you see in this image. Be precise - only describe what is actually visible.", "resolution": None, "repeat_penalty": 1.0, "temperature": 0.0, "audio_context": True},
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def resize_image(img_bytes: bytes, max_height: int) -> bytes:
    """Resize image to max_height using ffmpeg (no PIL dependency)."""
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as inp:
        inp.write(img_bytes)
        inp_path = inp.name
    out_path = inp_path + ".resized.jpg"
    try:
        subprocess.run(
            ["ffmpeg", "-i", inp_path, "-vf", f"scale=-1:{max_height}", "-q:v", "2", "-y", out_path],
            capture_output=True, check=True,
        )
        with open(out_path, "rb") as f:
            return f.read()
    finally:
        os.unlink(inp_path)
        if os.path.exists(out_path):
            os.unlink(out_path)


def score_response(response: str, test: dict) -> dict:
    """Score a response against ground truth."""
    resp_lower = response.lower()

    required_hits = sum(1 for kw in test["required"] if kw.lower() in resp_lower)
    required_total = len(test["required"])
    bonus_hits = sum(1 for kw in test["bonus"] if kw.lower() in resp_lower)
    bonus_total = len(test["bonus"])
    hallucinations = [kw for kw in test["forbidden"] if kw.lower() in resp_lower]

    # Score: required keywords worth 60pts, bonus worth 40pts, hallucinations -20 each
    required_score = (required_hits / required_total) * 60 if required_total else 60
    bonus_score = (bonus_hits / bonus_total) * 40 if bonus_total else 0
    hallucination_penalty = len(hallucinations) * 20
    accuracy = required_score + bonus_score - hallucination_penalty

    return {
        "accuracy": round(accuracy, 1),
        "required_hits": required_hits,
        "required_total": required_total,
        "bonus_hits": bonus_hits,
        "bonus_total": bonus_total,
        "hallucinations": hallucinations,
        "hallucination_count": len(hallucinations),
    }


def get_speech_context(timestamp: float, audio_segments: list, window: float = 10.0) -> str:
    """Get speech text around a timestamp (within window seconds)."""
    if not audio_segments:
        return ""
    overlapping = [seg["text"] for seg in audio_segments
                   if seg["end"] >= timestamp - window and seg["start"] <= timestamp + window]
    return " ".join(overlapping).strip()


def load_audio_segments(audio_path: str, model: str = "mlx-community/whisper-large-v3-turbo") -> list:
    """Transcribe audio and return segments. Cached after first run."""
    cache_path = audio_path + ".segments.json"
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            return json.load(f)

    import mlx_whisper
    print(f"  Transcribing audio with {model}...")
    t0 = time.time()
    result = mlx_whisper.transcribe(audio_path, path_or_hf_repo=model, word_timestamps=True)
    print(f"  Audio done in {time.time() - t0:.1f}s")

    segments = []
    for seg in result.get("segments", []):
        segments.append({
            "start": seg["start"],
            "end": seg["end"],
            "text": seg["text"].strip(),
        })

    with open(cache_path, "w") as f:
        json.dump(segments, f, indent=2)
    print(f"  Cached {len(segments)} segments to {cache_path}")
    return segments


def unload_model(model: str):
    """Tell Ollama to unload a model from VRAM."""
    try:
        payload = json.dumps({"model": model, "keep_alive": 0}).encode()
        req = urllib.request.Request(
            "http://localhost:11434/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=10)
    except Exception:
        pass


def run_single(img_b64: str, config: dict, speech_context: str = "") -> dict:
    """Run a single inference and return result."""
    options = {"num_predict": config["num_predict"]}
    if config.get("repeat_penalty", 1.0) != 1.0:
        options["repeat_penalty"] = config["repeat_penalty"]
    if config.get("temperature", 0.0) != 0.0:
        options["temperature"] = config["temperature"]

    prompt = config["prompt"]
    if speech_context and config.get("audio_context"):
        prompt = f'The speaker is saying: "{speech_context[:300]}"\n\n{prompt}'

    payload = json.dumps({
        "model": config["model"],
        "prompt": prompt,
        "images": [img_b64],
        "stream": False,
        "options": options,
    }).encode()

    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )

    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as resp:
        result = json.loads(resp.read())
    elapsed = time.time() - t0

    # Handle Qwen3-VL thinking/response split
    response = result.get("response", "").strip()
    thinking = result.get("thinking", "").strip()
    if not response and thinking:
        response = thinking

    return {
        "response": response,
        "thinking": thinking,
        "wall_time": elapsed,
        "eval_count": result.get("eval_count", 0),
        "eval_duration_ms": result.get("eval_duration", 0) / 1e6,
        "tokens_per_sec": result.get("eval_count", 0) / (result.get("eval_duration", 1) / 1e9) if result.get("eval_duration") else 0,
    }


# ---------------------------------------------------------------------------
# Main experiment loop
# ---------------------------------------------------------------------------

def run_experiments(experiment_filter: str = None):
    """Run all experiments and save results."""
    results_dir = Path(__file__).parent / "autoresearch_results"
    results_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = results_dir / f"run_{timestamp}.json"

    # Pre-load images
    print("Loading test images...")
    images = {}
    for test in TEST_SET:
        fpath = os.path.join(FRAMES_DIR, test["frame"])
        with open(fpath, "rb") as f:
            images[test["frame"]] = f.read()
    print(f"  {len(images)} images loaded")

    experiments = EXPERIMENTS
    if experiment_filter:
        experiments = [e for e in experiments if experiment_filter in e["name"]]
        print(f"  Filtered to {len(experiments)} experiments matching '{experiment_filter}'")

    # Load audio segments if any experiment needs them
    audio_segments = []
    has_audio_exps = any(e.get("audio_context") for e in experiments)
    if has_audio_exps and os.path.exists(AUDIO_PATH):
        print("Loading audio segments...")
        audio_segments = load_audio_segments(AUDIO_PATH)
        print(f"  {len(audio_segments)} audio segments loaded")
    elif has_audio_exps:
        print("  WARNING: Audio experiments requested but no audio.wav found")

    all_results = []
    current_model = None

    for exp_idx, config in enumerate(experiments):
        exp_name = config["name"]
        model = config["model"]

        # Unload previous model if switching
        if current_model and current_model != model:
            print(f"\n  Unloading {current_model}...")
            unload_model(current_model)
            time.sleep(2)

        current_model = model
        print(f"\n{'='*60}")
        print(f"EXPERIMENT {exp_idx+1}/{len(experiments)}: {exp_name}")
        audio_flag = " | Audio: YES" if config.get("audio_context") else ""
        print(f"  Model: {model} | Tokens: {config['num_predict']} | Resolution: {config.get('resolution', 'native')}{audio_flag}")
        print(f"  Prompt: {config['prompt'][:80]}...")
        print(f"{'='*60}")

        frame_results = []
        total_time = 0
        total_accuracy = 0

        for test in TEST_SET:
            img_bytes = images[test["frame"]]

            # Resize if needed
            if config.get("resolution"):
                img_bytes = resize_image(img_bytes, config["resolution"])

            img_b64 = base64.b64encode(img_bytes).decode()

            # Get speech context for this frame if audio experiment
            speech = ""
            if config.get("audio_context") and audio_segments:
                speech = get_speech_context(test["timestamp"], audio_segments)

            print(f"\n  [{test['label']}] ", end="", flush=True)
            try:
                result = run_single(img_b64, config, speech_context=speech)
                score = score_response(result["response"], test)

                frame_results.append({
                    "frame": test["frame"],
                    "label": test["label"],
                    "response": result["response"][:500],
                    "wall_time": result["wall_time"],
                    "tokens_per_sec": result["tokens_per_sec"],
                    "eval_count": result["eval_count"],
                    **score,
                })

                total_time += result["wall_time"]
                total_accuracy += score["accuracy"]

                status = "OK" if score["hallucination_count"] == 0 else f"HALLUC({score['hallucination_count']})"
                print(f"{result['wall_time']:.1f}s | acc={score['accuracy']:.0f} | req={score['required_hits']}/{score['required_total']} bon={score['bonus_hits']}/{score['bonus_total']} | {status}")

            except Exception as e:
                print(f"ERROR: {e}")
                frame_results.append({
                    "frame": test["frame"],
                    "label": test["label"],
                    "error": str(e),
                    "accuracy": 0,
                })

        # Experiment summary
        n = len(TEST_SET)
        avg_time = total_time / n
        avg_accuracy = total_accuracy / n
        halluc_total = sum(r.get("hallucination_count", 0) for r in frame_results)

        # Combined score: accuracy (0-100) minus speed penalty (1pt per second over 10s)
        speed_penalty = max(0, (avg_time - 10)) * 2
        combined = avg_accuracy - speed_penalty

        summary = {
            "experiment": exp_name,
            "config": config,
            "avg_accuracy": round(avg_accuracy, 1),
            "avg_time_per_frame": round(avg_time, 1),
            "total_hallucinations": halluc_total,
            "speed_penalty": round(speed_penalty, 1),
            "combined_score": round(combined, 1),
            "frames": frame_results,
        }
        all_results.append(summary)

        print(f"\n  RESULT: accuracy={avg_accuracy:.1f} | time={avg_time:.1f}s/frame | halluc={halluc_total} | combined={combined:.1f}")

    # Unload final model
    if current_model:
        unload_model(current_model)

    # Save results
    output = {
        "timestamp": timestamp,
        "test_set_size": len(TEST_SET),
        "experiments_run": len(all_results),
        "results": sorted(all_results, key=lambda x: x["combined_score"], reverse=True),
    }
    with open(results_file, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {results_file}")

    # Leaderboard
    print(f"\n{'='*70}")
    print("LEADERBOARD (sorted by combined score)")
    print(f"{'='*70}")
    print(f"{'Rank':<5} {'Experiment':<30} {'Accuracy':>8} {'Time':>8} {'Halluc':>7} {'Combined':>9}")
    print("-" * 70)
    for i, r in enumerate(output["results"]):
        print(f"{i+1:<5} {r['experiment']:<30} {r['avg_accuracy']:>8.1f} {r['avg_time_per_frame']:>7.1f}s {r['total_hallucinations']:>7} {r['combined_score']:>9.1f}")

    return output


if __name__ == "__main__":
    filter_arg = sys.argv[1] if len(sys.argv) > 1 else None
    run_experiments(filter_arg)
