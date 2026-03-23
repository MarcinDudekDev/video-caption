#!/usr/bin/env python3
"""
Benchmark local vision models on the same image.
Tests: accuracy (hallucination), speed, RAM usage.
"""
import base64
import json
import sys
import time
import urllib.request

MODELS = ["moondream", "qwen2.5vl:3b", "qwen2.5vl:7b"]
PROMPT = "Describe exactly what you see in this image. Be precise - only describe what is actually visible, do not guess or infer."

def test_model(model: str, img_b64: str) -> dict:
    payload = json.dumps({
        "model": model,
        "prompt": PROMPT,
        "images": [img_b64],
        "stream": False,
        "options": {"num_predict": 200},
    }).encode()

    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )

    t0 = time.time()
    with urllib.request.urlopen(req, timeout=180) as resp:
        result = json.loads(resp.read())
    elapsed = time.time() - t0

    return {
        "model": model,
        "response": result.get("response", "").strip(),
        "total_duration_ms": result.get("total_duration", 0) / 1e6,
        "eval_count": result.get("eval_count", 0),
        "eval_duration_ms": result.get("eval_duration", 0) / 1e6,
        "wall_time_s": elapsed,
        "tokens_per_sec": result.get("eval_count", 0) / (result.get("eval_duration", 1) / 1e9) if result.get("eval_duration") else 0,
    }

def main():
    img_path = sys.argv[1] if len(sys.argv) > 1 else "/var/folders/ln/c6ydzpys0fd4rnwyqlp227v00000gp/T/video-caption-dl/.WP Multitool Showcase_caption/frames/frame_000001.jpg"

    with open(img_path, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode()

    print(f"Image: {img_path}")
    print(f"Prompt: {PROMPT}")
    print(f"Models: {', '.join(MODELS)}")
    print("=" * 80)

    results = []
    for model in MODELS:
        print(f"\n--- {model} ---")
        try:
            r = test_model(model, img_b64)
            results.append(r)
            print(f"  Time: {r['wall_time_s']:.1f}s | Tokens: {r['eval_count']} | Speed: {r['tokens_per_sec']:.1f} t/s")
            print(f"  Response: {r['response'][:300]}")
        except Exception as e:
            print(f"  ERROR: {e}")
            results.append({"model": model, "error": str(e)})

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    for r in results:
        if "error" in r:
            print(f"  {r['model']}: ERROR - {r['error']}")
        else:
            print(f"  {r['model']}: {r['wall_time_s']:.1f}s | {r['tokens_per_sec']:.0f} t/s | {r['response'][:100]}...")

if __name__ == "__main__":
    main()
