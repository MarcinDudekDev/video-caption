#!/usr/bin/env python3
"""
Autoresearch Temporal: Tests multi-frame sequence understanding.
Instead of scoring single frames, scores sequences of 5-10 consecutive frames
on whether the model captures actions, transitions, and consequences.

Approaches tested:
  A) Independent: each frame analyzed alone (baseline)
  B) Chained: each frame gets previous frame's description as context
  C) Audio+Chained: speech context + previous description
  D) Audio+Independent: speech context only, no chain

Scoring: heavier weight on detail accuracy (specific numbers, option names, before/after states).
"""

import base64
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

WORK_DIR = "/var/folders/ln/c6ydzpys0fd4rnwyqlp227v00000gp/T/video-caption-dl/.WP Multitool Showcase_caption"
FRAMES_DIR = os.path.join(WORK_DIR, "frames")
AUDIO_PATH = os.path.join(WORK_DIR, "audio.wav")
AUDIO_CACHE = AUDIO_PATH + ".segments.json"

# ---------------------------------------------------------------------------
# Temporal test sequences
# ---------------------------------------------------------------------------

SEQUENCES = [
    {
        "name": "database-optimizer-flow",
        "description": "User navigates to DB optimizer, sees cleanup options, clicks clear, sees results",
        "frames": [
            {
                "frame": "frame_000029.jpg",  # 280s
                "timestamp": 280.0,
                "context": "User just navigated to the Database Optimizer tool",
                "required": ["database", "optimizer"],
                "bonus": ["transients", "revisions", "wp cron", "orphaned", "clear", "count"],
                "detail_keywords": ["transients", "revisions", "cron", "orphaned data", "action scheduler"],
                "forbidden": ["person talking", "fruit"],
            },
            {
                "frame": "frame_000030.jpg",  # 290s
                "timestamp": 290.0,
                "context": "Showing the database optimizer with categories of data to clean",
                "required": ["database optimizer", "wordpress"],
                "bonus": ["transients", "revisions", "wp cron", "orphaned", "database tables", "optimize"],
                "detail_keywords": ["transients", "revisions", "cron", "orphaned", "action scheduler", "tables"],
                "forbidden": ["person talking", "fruit"],
            },
            {
                "frame": "frame_000031.jpg",  # 300s
                "timestamp": 300.0,
                "context": "Scrolling through optimizer categories, showing cron tasks",
                "required": ["cron", "scheduled"],
                "bonus": ["overdue", "tasks", "plugins", "clear"],
                "detail_keywords": ["cron", "overdue", "scheduled tasks", "clear"],
                "forbidden": ["person talking", "fruit"],
            },
            {
                "frame": "frame_000032.jpg",  # 310s
                "timestamp": 310.0,
                "context": "Showing plugins with orphaned data that can be cleaned",
                "required": ["wordpress"],
                "bonus": ["orphaned", "plugins", "click", "clear", "data"],
                "detail_keywords": ["orphaned", "plugins", "data", "remove"],
                "forbidden": ["person talking", "fruit"],
            },
            {
                "frame": "frame_000033.jpg",  # 320s
                "timestamp": 320.0,
                "context": "Action scheduler section of database optimizer",
                "required": ["wordpress"],
                "bonus": ["action scheduler", "woocommerce", "cron", "database"],
                "detail_keywords": ["action scheduler", "woocommerce"],
                "forbidden": ["person talking", "fruit"],
            },
            {
                "frame": "frame_000034.jpg",  # 330s
                "timestamp": 330.0,
                "context": "Orphaned data and table optimization sections",
                "required": ["wordpress"],
                "bonus": ["orphan", "data", "optimization", "tables", "clean"],
                "detail_keywords": ["orphan data", "optimization", "tables"],
                "forbidden": ["person talking", "fruit"],
            },
        ],
        # Sequence-level scoring: did the model capture the narrative?
        "narrative_keywords": ["database optimizer", "transients", "revisions", "cron", "orphaned", "clean", "optimize"],
        "narrative_transitions": [
            "navigate to database optimizer",
            "see categories of data",
            "cron tasks overdue",
            "orphaned data from plugins",
            "optimize tables",
        ],
    },
    {
        "name": "autoload-optimizer-flow",
        "description": "User sees autoload table, identifies heavy options, optimizes, sees reduction",
        "frames": [
            {
                "frame": "frame_000042.jpg",  # 410s
                "timestamp": 410.0,
                "context": "Opening the Autoload Optimizer tool",
                "required": ["autoload", "wordpress"],
                "bonus": ["options", "table", "size", "autoload"],
                "detail_keywords": ["autoload", "options", "size", "table"],
                "forbidden": ["person talking", "fruit"],
            },
            {
                "frame": "frame_000043.jpg",  # 420s
                "timestamp": 420.0,
                "context": "Viewing the autoloaded options table with sizes",
                "required": ["options"],
                "bonus": ["autoload", "size", "serialized", "json", "protected"],
                "detail_keywords": ["avatar_default", "blog_charset", "cloudflare", "serialized", "json", "protected", "core", "size", "bytes"],
                "forbidden": ["person talking", "fruit"],
            },
            {
                "frame": "frame_000044.jpg",  # 430s
                "timestamp": 430.0,
                "context": "Explaining that WordPress auto-loads all options by default",
                "required": ["wordpress", "options"],
                "bonus": ["autoload", "every", "request", "load", "plugins", "settings"],
                "detail_keywords": ["autoload", "every request", "plugins", "settings"],
                "forbidden": ["person talking", "fruit"],
            },
            {
                "frame": "frame_000045.jpg",  # 440s
                "timestamp": 440.0,
                "context": "Showing the impact - low value now but can reach 1MB on heavy sites",
                "required": ["wordpress"],
                "bonus": ["megabyte", "value", "size", "data", "options", "autoload"],
                "detail_keywords": ["megabyte", "1mb", "every request", "database", "load"],
                "forbidden": ["person talking", "fruit"],
            },
            {
                "frame": "frame_000046.jpg",  # 450s
                "timestamp": 450.0,
                "context": "Explaining the performance impact of loading too much data per request",
                "required": ["wordpress"],
                "bonus": ["database", "seconds", "load", "request", "data"],
                "detail_keywords": ["seconds", "request", "database", "load time"],
                "forbidden": ["person talking", "fruit"],
            },
            {
                "frame": "frame_000047.jpg",  # 460s
                "timestamp": 460.0,
                "context": "Showing the optimization interface - checkboxes to disable autoload",
                "required": ["wordpress"],
                "bonus": ["optimize", "disable", "autoload", "options", "click"],
                "detail_keywords": ["optimize", "disable", "autoload", "checkbox"],
                "forbidden": ["person talking", "fruit"],
            },
            {
                "frame": "frame_000048.jpg",  # 470s
                "timestamp": 470.0,
                "context": "Running the optimization - a few clicks to clean up",
                "required": ["wordpress"],
                "bonus": ["optimize", "click", "remove", "save", "autoload"],
                "detail_keywords": ["optimize", "clicks", "removed", "saved"],
                "forbidden": ["person talking", "fruit"],
            },
            {
                "frame": "frame_000049.jpg",  # 480s
                "timestamp": 480.0,
                "context": "After optimization - some options removed, space saved",
                "required": ["wordpress"],
                "bonus": ["removed", "saved", "options", "autoload", "result"],
                "detail_keywords": ["removed", "saved", "options", "result", "reduced"],
                "forbidden": ["person talking", "fruit"],
            },
        ],
        "narrative_keywords": ["autoload", "options", "optimizer", "every request", "database", "disable", "saved"],
        "narrative_transitions": [
            "open autoload optimizer",
            "see table of autoloaded options",
            "understand performance impact",
            "run optimization",
            "see results/savings",
        ],
    },
    {
        "name": "slow-callbacks-flow",
        "description": "User navigates to slow callbacks, runs profiler on URL, sees callback timing results",
        "frames": [
            {
                "frame": "frame_000067.jpg",  # 660s
                "timestamp": 660.0,
                "context": "Opening Find Slow Callbacks tool, seeing the URL input",
                "required": ["wordpress"],
                "bonus": ["slow callbacks", "url", "profile", "test", "button"],
                "detail_keywords": ["slow callbacks", "url", "profile", "test"],
                "forbidden": ["person talking", "fruit"],
            },
            {
                "frame": "frame_000068.jpg",  # 670s
                "timestamp": 670.0,
                "context": "Clicked profile - analyzing callbacks on the URL",
                "required": ["wordpress"],
                "bonus": ["callbacks", "profiling", "analyzing", "url", "functions"],
                "detail_keywords": ["callbacks", "profiling", "functions", "files"],
                "forbidden": ["person talking", "fruit"],
            },
            {
                "frame": "frame_000069.jpg",  # 680s
                "timestamp": 680.0,
                "context": "Results showing - which functions were called and how long they took",
                "required": ["wordpress"],
                "bonus": ["callbacks", "functions", "time", "results", "profile"],
                "detail_keywords": ["functions", "time", "called", "profiled", "milliseconds"],
                "forbidden": ["person talking", "fruit"],
            },
            {
                "frame": "frame_000070.jpg",  # 690s
                "timestamp": 690.0,
                "context": "Detailed callback results with timing information",
                "required": ["slow callbacks", "wordpress"],
                "bonus": ["wpmultitool.com", "testing", "profiling", "time", "results"],
                "detail_keywords": ["callbacks", "timing", "slow", "profiling", "url"],
                "forbidden": ["person talking", "fruit"],
            },
            {
                "frame": "frame_000071.jpg",  # 700s
                "timestamp": 700.0,
                "context": "Noting that the profiling took longer than expected",
                "required": ["wordpress"],
                "bonus": ["slow", "time", "wrong", "later", "callbacks"],
                "detail_keywords": ["slow", "took long", "something wrong"],
                "forbidden": ["person talking", "fruit"],
            },
        ],
        "narrative_keywords": ["slow callbacks", "profile", "url", "functions", "time", "results"],
        "narrative_transitions": [
            "open slow callbacks tool",
            "enter URL to profile",
            "run profiling analysis",
            "see function call results",
            "review timing data",
        ],
    },
]

# ---------------------------------------------------------------------------
# Experiment configurations
# ---------------------------------------------------------------------------

EXPERIMENTS = [
    # Baseline: reigning champion
    {"name": "baseline-short", "model": "qwen3-vl:4b", "num_predict": 200,
     "prompt": "What is shown in this image?",
     "chain": False, "audio": True, "ocr": False},

    # Prompt engineering: maximize detail extraction
    # Strategy 1: Explicitly ask for text/labels
    {"name": "read-all-text", "model": "qwen3-vl:4b", "num_predict": 300,
     "prompt": "Read all visible text, labels, numbers, and UI elements in this screenshot. List every item you can see.",
     "chain": False, "audio": True, "ocr": False},

    # Strategy 2: Structured extraction
    {"name": "structured", "model": "qwen3-vl:4b", "num_predict": 300,
     "prompt": "Describe this screenshot. For each section visible, list: the heading, all options/items shown, and any numbers or values displayed.",
     "chain": False, "audio": True, "ocr": False},

    # Strategy 3: Pretend OCR role
    {"name": "ocr-role", "model": "qwen3-vl:4b", "num_predict": 300,
     "prompt": "You are an OCR system. Extract every piece of text visible in this image, preserving the hierarchy (headings, subheadings, values, buttons).",
     "chain": False, "audio": True, "ocr": False},

    # Strategy 4: Detail-first, then context
    {"name": "detail-first", "model": "qwen3-vl:4b", "num_predict": 300,
     "prompt": "First list every text label, option name, number, and button visible. Then briefly describe what this screen is for.",
     "chain": False, "audio": True, "ocr": False},

    # Strategy 5: Short but specific
    {"name": "what-text", "model": "qwen3-vl:4b", "num_predict": 200,
     "prompt": "What text and numbers are visible in this screenshot?",
     "chain": False, "audio": True, "ocr": False},

    # Strategy 6: More tokens for baseline prompt
    {"name": "short-tok400", "model": "qwen3-vl:4b", "num_predict": 400,
     "prompt": "What is shown in this image?",
     "chain": False, "audio": True, "ocr": False},

    # Strategy 7: Bullet-point format
    {"name": "bullets", "model": "qwen3-vl:4b", "num_predict": 300,
     "prompt": "List everything visible in this screenshot as bullet points. Include all text, labels, values, and UI elements.",
     "chain": False, "audio": True, "ocr": False},

    # Strategy 8: Combine OCR + detail prompt (best OCR approach + best detail prompt)
    {"name": "ocr-detail-first", "model": "qwen3-vl:4b", "num_predict": 300,
     "prompt": "First list every text label, option name, number, and button visible. Then briefly describe what this screen is for.",
     "chain": False, "audio": True, "ocr": True},

    # Strategy 9: No audio, pure detail extraction (test if audio distracts from reading)
    {"name": "detail-no-audio", "model": "qwen3-vl:4b", "num_predict": 300,
     "prompt": "First list every text label, option name, number, and button visible. Then briefly describe what this screen is for.",
     "chain": False, "audio": False, "ocr": False},
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

OCR_BINARY = os.path.join(os.path.dirname(__file__), "ocr_vision")


def ocr_frame(frame_path: str) -> str:
    """Run macOS Vision OCR on a frame."""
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


def load_audio_segments():
    """Load cached audio segments."""
    if os.path.exists(AUDIO_CACHE):
        with open(AUDIO_CACHE) as f:
            return json.load(f)
    # Transcribe if not cached
    import mlx_whisper
    print("  Transcribing audio...")
    t0 = time.time()
    result = mlx_whisper.transcribe(AUDIO_PATH, path_or_hf_repo="mlx-community/whisper-large-v3-turbo", word_timestamps=True)
    print(f"  Done in {time.time() - t0:.1f}s")
    segments = [{"start": s["start"], "end": s["end"], "text": s["text"].strip()} for s in result.get("segments", [])]
    with open(AUDIO_CACHE, "w") as f:
        json.dump(segments, f, indent=2)
    return segments


def get_speech_context(timestamp: float, audio_segments: list, window: float = 10.0) -> str:
    if not audio_segments:
        return ""
    overlapping = [seg["text"] for seg in audio_segments
                   if seg["end"] >= timestamp - window and seg["start"] <= timestamp + window]
    return " ".join(overlapping).strip()


def clean_thinking(text: str) -> str:
    """Strip thinking preamble from Qwen3-VL responses."""
    text = re.sub(r'^(?:So,?\s+)?(?:let\'s\s+(?:see|look|analyze|figure|break|try)[.,]?\s*)+', '', text, flags=re.IGNORECASE).strip()
    text = re.sub(r'^(?:Got it,?\s*)+', '', text, flags=re.IGNORECASE).strip()
    text = re.sub(r'^The (?:user provided|question is)\s+.*?(?:The image|This)\s+', 'The ', text, flags=re.IGNORECASE).strip()
    return text


def unload_model(model: str):
    try:
        payload = json.dumps({"model": model, "keep_alive": 0}).encode()
        req = urllib.request.Request("http://localhost:11434/api/generate", data=payload, headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=10)
    except Exception:
        pass


def run_single(img_b64: str, prompt: str, model: str, num_predict: int = 200) -> dict:
    """Run a single inference."""
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "images": [img_b64],
        "stream": False,
        "options": {"num_predict": num_predict},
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

    response = result.get("response", "").strip()
    if not response:
        response = result.get("thinking", "").strip()
    response = clean_thinking(response)

    return {"response": response, "wall_time": elapsed}


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score_frame(response: str, frame_def: dict) -> dict:
    """Score a single frame response. Heavier weight on detail_keywords."""
    resp_lower = response.lower()

    required_hits = sum(1 for kw in frame_def["required"] if kw.lower() in resp_lower)
    required_total = len(frame_def["required"])
    bonus_hits = sum(1 for kw in frame_def["bonus"] if kw.lower() in resp_lower)
    bonus_total = len(frame_def["bonus"])
    detail_hits = sum(1 for kw in frame_def["detail_keywords"] if kw.lower() in resp_lower)
    detail_total = len(frame_def["detail_keywords"])
    hallucinations = [kw for kw in frame_def["forbidden"] if kw.lower() in resp_lower]

    # Scoring: required 20pts, bonus 10pts, detail 70pts (HUGE weight on specifics)
    # Perfect detail = 70pts bonus. Each hallucination = -30pts.
    required_score = (required_hits / required_total) * 20 if required_total else 20
    bonus_score = (bonus_hits / bonus_total) * 10 if bonus_total else 0
    detail_score = (detail_hits / detail_total) * 70 if detail_total else 0
    hallucination_penalty = len(hallucinations) * 30

    return {
        "accuracy": round(required_score + bonus_score + detail_score - hallucination_penalty, 1),
        "required": f"{required_hits}/{required_total}",
        "bonus": f"{bonus_hits}/{bonus_total}",
        "detail": f"{detail_hits}/{detail_total}",
        "hallucinations": hallucinations,
    }


def score_sequence(all_responses: list[str], seq_def: dict) -> dict:
    """Score the full sequence on narrative understanding."""
    combined = " ".join(all_responses).lower()

    # How many narrative keywords appear across all responses?
    narrative_hits = sum(1 for kw in seq_def["narrative_keywords"] if kw.lower() in combined)
    narrative_total = len(seq_def["narrative_keywords"])

    # Transition detection: do responses show progression?
    transition_hits = sum(1 for t in seq_def["narrative_transitions"] if any(w in combined for w in t.lower().split()[:3]))
    transition_total = len(seq_def["narrative_transitions"])

    narrative_score = (narrative_hits / narrative_total) * 50 if narrative_total else 0
    transition_score = (transition_hits / transition_total) * 50 if transition_total else 0

    return {
        "narrative_score": round(narrative_score + transition_score, 1),
        "narrative_hits": f"{narrative_hits}/{narrative_total}",
        "transition_hits": f"{transition_hits}/{transition_total}",
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_experiments(experiment_filter: str = None):
    results_dir = Path(__file__).parent / "autoresearch_results"
    results_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = results_dir / f"temporal_{timestamp}.json"

    # Load images
    print("Loading sequence frames...")
    images = {}
    for seq in SEQUENCES:
        for fd in seq["frames"]:
            fpath = os.path.join(FRAMES_DIR, fd["frame"])
            with open(fpath, "rb") as f:
                images[fd["frame"]] = base64.b64encode(f.read()).decode()
    print(f"  {len(images)} unique frames loaded")

    # Load audio
    audio_segments = load_audio_segments()
    print(f"  {len(audio_segments)} audio segments loaded")

    # Pre-cache OCR results
    has_ocr_exps = any(e.get("ocr") for e in EXPERIMENTS)
    ocr_cache = {}
    if has_ocr_exps and os.path.exists(OCR_BINARY):
        print("Pre-caching OCR for all frames...")
        t0 = time.time()
        for seq in SEQUENCES:
            for fd in seq["frames"]:
                fpath = os.path.join(FRAMES_DIR, fd["frame"])
                ocr_cache[fd["frame"]] = ocr_frame(fpath)
        elapsed = time.time() - t0
        non_empty = sum(1 for v in ocr_cache.values() if v)
        print(f"  {non_empty}/{len(ocr_cache)} frames had text, cached in {elapsed:.1f}s")

    experiments = EXPERIMENTS
    if experiment_filter:
        experiments = [e for e in experiments if experiment_filter in e["name"]]
        print(f"  Filtered to {len(experiments)} experiments matching '{experiment_filter}'")

    total_inferences = len(experiments) * sum(len(s["frames"]) for s in SEQUENCES)
    print(f"\nRunning {len(experiments)} experiments x {len(SEQUENCES)} sequences = {total_inferences} inferences\n")

    all_results = []
    current_model = None

    for exp_idx, config in enumerate(experiments):
        model = config["model"]

        if current_model and current_model != model:
            print(f"\n  Unloading {current_model}...")
            unload_model(current_model)
            time.sleep(2)
        current_model = model

        print(f"\n{'='*70}")
        chain_flag = "+chain" if config["chain"] else ""
        audio_flag = "+audio" if config["audio"] else ""
        ocr_flag = "+ocr" if config.get("ocr") else ""
        print(f"EXPERIMENT {exp_idx+1}/{len(experiments)}: {config['name']} [{model} {chain_flag}{audio_flag}{ocr_flag}]")
        print(f"{'='*70}")

        exp_total_accuracy = 0
        exp_total_narrative = 0
        exp_total_time = 0
        exp_frame_count = 0
        exp_halluc_count = 0
        sequence_results = []

        for seq in SEQUENCES:
            print(f"\n  --- {seq['name']} ({len(seq['frames'])} frames) ---")
            prev_description = ""
            frame_results = []
            all_responses = []

            for fi, fd in enumerate(seq["frames"]):
                # Build prompt
                prompt = config["prompt"]

                # Add OCR context (from pre-cache)
                if config.get("ocr") and fd["frame"] in ocr_cache:
                    ocr_text = ocr_cache[fd["frame"]]
                    if ocr_text:
                        prompt = f'Text visible in image: "{ocr_text[:500]}"\n\n{prompt}'

                # Add audio context
                if config["audio"]:
                    speech = get_speech_context(fd["timestamp"], audio_segments)
                    if speech:
                        prompt = f'The speaker is saying: "{speech[:300]}"\n\n{prompt}'

                # Add chain context
                if config["chain"] and prev_description:
                    prompt = f'Previous frame showed: "{prev_description[:200]}"\n\n{prompt}'

                # Run inference
                result = run_single(images[fd["frame"]], prompt, model, config["num_predict"])
                score = score_frame(result["response"], fd)

                prev_description = result["response"][:200]
                all_responses.append(result["response"])

                halluc_str = f" HALLUC({len(score['hallucinations'])})" if score["hallucinations"] else ""
                print(f"    [{fi+1}] {result['wall_time']:.1f}s | acc={score['accuracy']:.0f} | req={score['required']} bon={score['bonus']} det={score['detail']}{halluc_str}")

                frame_results.append({
                    "frame": fd["frame"],
                    "timestamp": fd["timestamp"],
                    "response": result["response"][:300],
                    "wall_time": result["wall_time"],
                    **score,
                })

                exp_total_accuracy += score["accuracy"]
                exp_total_time += result["wall_time"]
                exp_frame_count += 1
                exp_halluc_count += len(score["hallucinations"])

            # Sequence-level narrative score
            narr = score_sequence(all_responses, seq)
            exp_total_narrative += narr["narrative_score"]
            print(f"    NARRATIVE: {narr['narrative_score']:.0f} (keywords={narr['narrative_hits']} transitions={narr['transition_hits']})")

            sequence_results.append({
                "sequence": seq["name"],
                "frames": frame_results,
                "narrative": narr,
            })

        # Experiment summary
        avg_accuracy = exp_total_accuracy / exp_frame_count
        avg_time = exp_total_time / exp_frame_count
        avg_narrative = exp_total_narrative / len(SEQUENCES)
        speed_penalty = max(0, (avg_time - 10)) * 2
        # Combined: 60% frame accuracy + 40% narrative, minus speed penalty
        combined = (avg_accuracy * 0.6 + avg_narrative * 0.4) - speed_penalty

        summary = {
            "experiment": config["name"],
            "model": model,
            "chain": config["chain"],
            "audio": config["audio"],
            "avg_frame_accuracy": round(avg_accuracy, 1),
            "avg_narrative_score": round(avg_narrative, 1),
            "avg_time_per_frame": round(avg_time, 1),
            "total_hallucinations": exp_halluc_count,
            "speed_penalty": round(speed_penalty, 1),
            "combined_score": round(combined, 1),
            "sequences": sequence_results,
        }
        all_results.append(summary)

        print(f"\n  RESULT: frame_acc={avg_accuracy:.1f} | narrative={avg_narrative:.1f} | time={avg_time:.1f}s | halluc={exp_halluc_count} | combined={combined:.1f}")

    if current_model:
        unload_model(current_model)

    # Save
    output = {
        "timestamp": timestamp,
        "sequences": len(SEQUENCES),
        "total_frames": sum(len(s["frames"]) for s in SEQUENCES),
        "experiments_run": len(all_results),
        "results": sorted(all_results, key=lambda x: x["combined_score"], reverse=True),
    }
    with open(results_file, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {results_file}")

    # Leaderboard
    print(f"\n{'='*80}")
    print("TEMPORAL LEADERBOARD (sorted by combined score)")
    print(f"{'='*80}")
    print(f"{'Rank':<5} {'Experiment':<28} {'FrameAcc':>8} {'Narr':>6} {'Time':>7} {'Hal':>5} {'Combined':>9}")
    print("-" * 80)
    for i, r in enumerate(output["results"]):
        print(f"{i+1:<5} {r['experiment']:<28} {r['avg_frame_accuracy']:>8.1f} {r['avg_narrative_score']:>6.1f} {r['avg_time_per_frame']:>6.1f}s {r['total_hallucinations']:>5} {r['combined_score']:>9.1f}")

    return output


if __name__ == "__main__":
    filter_arg = sys.argv[1] if len(sys.argv) > 1 else None
    run_experiments(filter_arg)
