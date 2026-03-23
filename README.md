# video-caption

Local AI video captioning pipeline. Extracts frames, transcribes audio with Whisper, analyzes each frame with a vision model, and merges everything by timestamp.

Optimized through 56 systematic experiments using the [Karpathy autoresearch method](https://github.com/karpathy/autoresearch). Zero hallucinations across 790+ inferences.

## Quick Start

```bash
# Caption a local video
python3 caption.py video.mp4 --serve

# Caption a YouTube video
python3 caption.py "https://youtube.com/watch?v=..." --serve

# Just audio transcription (skip vision)
python3 caption.py video.mp4 --skip-vision
```

The `--serve` flag starts a web viewer to browse the results with frame thumbnails.

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com/) with `qwen3-vl:4b` pulled
- [ffmpeg](https://ffmpeg.org/) for frame/audio extraction
- [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper) for audio transcription (Apple Silicon)

```bash
brew install ffmpeg ollama
ollama pull qwen3-vl:4b
pip install mlx-whisper
```

## How It Works

1. **Extract frames** from the video with ffmpeg (default: 2 fps)
2. **Transcribe audio** with Whisper large-v3-turbo (~69s for a 14-minute video, cached)
3. **Analyze each frame** with qwen3-vl:4b via Ollama, injecting the speech context
4. **Merge** visual descriptions with speech segments by timestamp
5. **Output** a JSON file with per-segment visual + speech data

### Output Format

```json
{
  "timestamp_start": 290.0,
  "timestamp_end": 290.0,
  "visual": "Database Optimizer showing cleanup categories: Transients (856 KB), Post Revisions, WP Cron Tasks, Orphaned Data...",
  "speech": "here you can see the transients that accumulated over time, we can clear those",
  "frame_paths": ["frames/frame_000030.jpg"]
}
```

## The Winning Configuration

After 56 experiments and 790+ inferences:

| Setting | Value |
|---------|-------|
| Vision model | qwen3-vl:4b (3.3 GB VRAM) |
| Audio | Whisper large-v3-turbo (mlx, cached) |
| Prompt | Structured section enumeration |
| Tokens | 300 |
| Speed | ~10.5s/frame on Apple Silicon |
| Hallucinations | 0 across 790+ inferences |

### What Matters Most

**Audio context is the single biggest improvement (+26%).** Injecting Whisper speech into the vision prompt tells the model what to focus on. Without it, the model gives generic descriptions. With it, the model knows exactly what matters in each frame.

**Structured prompts beat generic ones (+8%).** Asking the model to enumerate sections with headings, options, and values matches how UI screenshots are organized.

**Smaller models can match bigger ones.** qwen3-vl:4b matches the 8b model's accuracy while being 2x faster and using half the VRAM.

### What Doesn't Help

- **OCR injection** - pollutes the context window, model summarizes OCR text instead of analyzing the image
- **Chaining frame descriptions** - helps narrative but hurts detail accuracy (-8 points)
- **More tokens** (400 vs 200/300) - model rambles, doesn't see more
- **Bigger models** - 8b is slower with the same accuracy

## 5-Model Shootout

| Model | Size | Speed | Combined Score |
|-------|------|-------|---------------|
| **qwen3-vl:4b** | **3.3 GB** | **7.8s** | **72.1** |
| minicpm-v | 5.5 GB | 8.8s | 68.7 |
| gemma3:4b | 3.3 GB | 9.5s | 68.6* |
| granite3.2-vision:2b | 2.4 GB | 16.3s | -8.4 |
| llava-phi3 | 2.9 GB | 2.9s | 16.5 |

*gemma3 score is without audio - audio context actually hurts gemma3 by -28%

## Running Your Own Experiments

The autoresearch scripts let you benchmark any configuration:

```bash
# Single-frame benchmark (quick, 6 test frames)
python3 autoresearch.py

# Temporal benchmark (thorough, 19 frames across 3 sequences)
python3 autoresearch_temporal.py
```

Edit the `EXPERIMENTS` list and `SEQUENCES`/`TEST_SET` definitions to test your own videos and configurations. The scoring system uses keyword matching against ground truth:

- **Detail keywords** (70% of score) - specific text visible on screen
- **Required keywords** (20%) - must-haves for the frame
- **Bonus keywords** (10%) - nice-to-haves
- **Hallucination penalty** (-30 points each)

## macOS Vision OCR (Optional)

A Swift binary for native OCR is included. It extracts text from frames in ~0.6s using Apple's Vision framework. Useful as a separate data channel for search/indexing - but don't inject it into the vision prompt (it makes things worse).

```bash
# Compile once
swiftc -O -o ocr_vision ocr_vision.swift -framework Vision -framework AppKit

# Use
./ocr_vision frame.jpg
```

## Options

```
--fps N            Frame extraction rate (default: 2.0)
--resolution WxH   Frame resolution (default: 1280:-1)
--vision-model M   Vision model (default: qwen3-vl:4b)
--whisper-model M  Whisper model (default: mlx-community/whisper-large-v3-turbo)
--engine E         Inference engine: ollama or mlx (default: ollama)
--prompt P         Vision prompt
--batch N          Frames per vision batch (default: 4)
--skip-audio       Skip Whisper transcription
--skip-vision      Skip vision analysis
--serve            Start web viewer after processing
--port N           Web viewer port (default: 8400)
--output PATH      Output JSON path
```

## MLX Backend (Apple Silicon)

An alternative `--engine mlx` backend uses mlx-vlm for native Apple Silicon inference. Same speed as Ollama (~9s/frame) but produces much cleaner output - no thinking overhead, all 300 tokens go to actual content.

```bash
# Install mlx-vlm
pip install mlx-vlm

# Use MLX backend
python3 caption.py video.mp4 --engine mlx --serve
```

The MLX backend auto-downloads `lmstudio-community/Qwen3-VL-4B-Instruct-MLX-4bit` (~3.3 GB). Only single-turn (one frame at a time) works - multi-turn has a known mlx-vlm bug with image token placement.

| | Ollama | MLX |
|---|---|---|
| Speed | ~8.4s/frame | ~9.1s/frame |
| Output quality | Thinking preamble wastes tokens | Clean structured content |
| Useful content (300 tok) | ~150 chars | ~1000 chars |
| Setup | `brew install ollama` | `pip install mlx-vlm` |

## Future Experiment Ideas

These haven't been tested yet - PRs welcome if you find improvements:

- **Qwen3-VL MoE variant** (30B-A3B) - 30B total parameters but only 3B active. Could match 8B quality at 4B speed.
- **Different video types** - all 56 experiments used software screenshots. Coding tutorials, presentations, outdoor footage, and live UI demos may respond differently to audio context.
- **Per-frame prompt selection** - use a classifier to detect frame type (screenshot, person talking, code, chart) and pick the optimal prompt for each.
- **Whisper window tuning** - current 10s speech window may be too wide or narrow for different content types.
- **Non-English content** - Whisper handles multilingual audio, but Qwen3-VL's OCR accuracy in non-Latin scripts is untested.
- **Streaming/real-time mode** - current pipeline is batch-only (~10.5s/frame). Could a smaller model hit real-time?
- **SmolVLM at 2.2B** - [HuggingFace's SmolVLM2](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct) uses ~2GB VRAM. Speed vs accuracy trade-off unexplored.

## Blog Post

Detailed write-up with all findings, methodology, and analysis:

**[I Ran 56 Experiments to Find the Best Way to Make AI Watch Videos](https://marcindudek.dev/blog/56-experiments-ai-video-captioning)**

## License

MIT
