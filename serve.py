#!/usr/bin/env python3
"""
Datastar-powered web viewer for video caption results.
Serves the caption JSON + video file + a dark UI for browsing segments.
"""

import json
import os
import sys
import mimetypes
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, FileResponse, StreamingResponse
from starlette.responses import Response
import uvicorn

app = FastAPI()

# Will be set at startup
CAPTION_DATA = {}
CAPTION_PATH = ""
VIDEO_PATH = ""
FRAMES_DIR = ""


def fmt_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


@app.get("/", response_class=HTMLResponse)
async def index():
    video = CAPTION_DATA.get("video", {})
    segments = CAPTION_DATA.get("segments", [])
    total_segments = len(segments)
    duration = video.get("duration", 0)
    filename = video.get("filename", "unknown")
    resolution = f"{video.get('width', '?')}x{video.get('height', '?')}"

    segments_html = ""
    for i, seg in enumerate(segments):
        ts_start = fmt_time(seg["timestamp_start"])
        ts_end = fmt_time(seg["timestamp_end"])
        visual = seg.get("visual", "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        speech = seg.get("speech", "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

        # Frame thumbnails
        frame_thumbs = ""
        for fp in seg.get("frame_paths", [])[:4]:
            fname = os.path.basename(fp)
            frame_thumbs += f'<img src="/frame/{fname}" alt="{fname}" loading="lazy">'

        speech_block = ""
        if speech:
            speech_block = f'<div class="speech"><span class="speech-icon">&#x1f50a;</span> {speech}</div>'

        segments_html += f"""
        <div class="segment" data-on-click="$activeSegment = {i}; $videoTime = {seg['timestamp_start']}"
             data-class-active="$activeSegment === {i}">
            <div class="seg-header">
                <span class="seg-id">SEGMENT {i+1}</span>
                <span class="seg-time">{ts_start} - {ts_end}</span>
            </div>
            <div class="seg-frames">{frame_thumbs}</div>
            {speech_block}
            <div class="visual">{visual}</div>
        </div>
        """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Video Caption - {filename}</title>
    <script type="module" src="https://cdn.jsdelivr.net/npm/@starfederation/datastar@1"></script>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: 'SF Mono', 'Fira Code', 'JetBrains Mono', monospace;
            background: #0a0a0f;
            color: #c8ccd4;
            min-height: 100vh;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            padding: 2rem;
        }}
        h1 {{
            font-size: 1.4rem;
            font-weight: 400;
            text-align: center;
            padding: 1.5rem;
            border: 1px solid #1e2030;
            border-radius: 12px;
            background: #12131a;
            margin-bottom: 2rem;
            letter-spacing: 0.02em;
        }}
        .stats {{
            display: flex;
            gap: 1.5rem;
            justify-content: center;
            margin-bottom: 2rem;
        }}
        .stat {{
            border: 1px solid #1e2030;
            border-radius: 8px;
            padding: 1rem 2rem;
            text-align: center;
            background: #12131a;
            min-width: 140px;
        }}
        .stat-label {{
            font-size: 0.65rem;
            text-transform: uppercase;
            letter-spacing: 0.15em;
            color: #666;
            margin-bottom: 0.3rem;
        }}
        .stat-value {{
            font-size: 1.3rem;
            font-weight: 600;
            color: #e8eaf0;
        }}
        .layout {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 2rem;
            align-items: start;
        }}
        .video-panel {{
            position: sticky;
            top: 2rem;
        }}
        .video-wrap {{
            border: 1px solid #1e2030;
            border-radius: 12px;
            overflow: hidden;
            background: #000;
        }}
        .video-wrap video {{
            width: 100%;
            display: block;
        }}
        .video-label {{
            font-size: 0.65rem;
            text-transform: uppercase;
            letter-spacing: 0.15em;
            color: #666;
            padding: 0.6rem 1rem;
            background: #12131a;
        }}
        .segments-panel {{
            display: flex;
            flex-direction: column;
            gap: 1rem;
            max-height: 85vh;
            overflow-y: auto;
            padding-right: 0.5rem;
        }}
        .segments-panel::-webkit-scrollbar {{ width: 4px; }}
        .segments-panel::-webkit-scrollbar-track {{ background: transparent; }}
        .segments-panel::-webkit-scrollbar-thumb {{ background: #2a2d3a; border-radius: 2px; }}
        .segment {{
            border: 1px solid #1e2030;
            border-radius: 10px;
            padding: 1.2rem;
            background: #12131a;
            cursor: pointer;
            transition: border-color 0.2s, background 0.2s;
        }}
        .segment:hover {{
            border-color: #2a3050;
            background: #161824;
        }}
        .segment.active {{
            border-color: #3a4a7a;
            background: #181c2e;
        }}
        .seg-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.8rem;
        }}
        .seg-id {{
            font-size: 0.65rem;
            letter-spacing: 0.15em;
            text-transform: uppercase;
            color: #556;
        }}
        .seg-time {{
            font-size: 0.75rem;
            color: #4a6fa5;
            font-weight: 500;
        }}
        .seg-frames {{
            display: flex;
            gap: 0.4rem;
            margin-bottom: 0.8rem;
            overflow-x: auto;
        }}
        .seg-frames img {{
            height: 64px;
            border-radius: 4px;
            border: 1px solid #1e2030;
            flex-shrink: 0;
        }}
        .speech {{
            font-size: 0.85rem;
            color: #8aa5cc;
            padding: 0.5rem 0.8rem;
            background: #111625;
            border-radius: 6px;
            margin-bottom: 0.6rem;
            line-height: 1.5;
        }}
        .speech-icon {{
            margin-right: 0.4rem;
        }}
        .visual {{
            font-size: 0.85rem;
            line-height: 1.65;
            color: #b0b5c0;
        }}
        @media (max-width: 900px) {{
            .layout {{ grid-template-columns: 1fr; }}
            .video-panel {{ position: static; }}
        }}
    </style>
</head>
<body>
    <div class="container"
         data-signals='{{ "$activeSegment": -1, "$videoTime": 0 }}'>
        <h1>Video Caption - {filename}</h1>
        <div class="stats">
            <div class="stat">
                <div class="stat-label">Segments</div>
                <div class="stat-value">{total_segments}</div>
            </div>
            <div class="stat">
                <div class="stat-label">Duration</div>
                <div class="stat-value">{fmt_time(duration)}</div>
            </div>
            <div class="stat">
                <div class="stat-label">Resolution</div>
                <div class="stat-value">{resolution}</div>
            </div>
        </div>
        <div class="layout">
            <div class="video-panel">
                <div class="video-wrap">
                    <div class="video-label">Video</div>
                    <video id="player" controls preload="metadata">
                        <source src="/video" type="video/mp4">
                    </video>
                </div>
            </div>
            <div class="segments-panel">
                {segments_html}
            </div>
        </div>
    </div>
    <script>
        // Seek video when clicking a segment
        document.addEventListener('click', (e) => {{
            const seg = e.target.closest('.segment');
            if (!seg) return;
            const time = parseFloat(seg.getAttribute('data-on-click')?.match(/videoTime = ([\\d.]+)/)?.[1] || 0);
            const player = document.getElementById('player');
            if (player && time >= 0) {{
                player.currentTime = time;
                player.play();
            }}
        }});
    </script>
</body>
</html>"""


@app.get("/video")
async def serve_video(request: Request):
    """Serve video file with range request support."""
    if not os.path.exists(VIDEO_PATH):
        return Response(status_code=404)

    file_size = os.path.getsize(VIDEO_PATH)
    mime = mimetypes.guess_type(VIDEO_PATH)[0] or "video/mp4"

    range_header = request.headers.get("range")
    if range_header:
        start, end = range_header.replace("bytes=", "").split("-")
        start = int(start)
        end = int(end) if end else min(start + 5_000_000, file_size - 1)

        def iter_range():
            with open(VIDEO_PATH, "rb") as f:
                f.seek(start)
                remaining = end - start + 1
                while remaining > 0:
                    chunk = f.read(min(65536, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                    yield chunk

        return StreamingResponse(
            iter_range(),
            status_code=206,
            headers={
                "Content-Range": f"bytes {start}-{end}/{file_size}",
                "Accept-Ranges": "bytes",
                "Content-Length": str(end - start + 1),
                "Content-Type": mime,
            },
        )

    return FileResponse(VIDEO_PATH, media_type=mime)


@app.get("/frame/{filename}")
async def serve_frame(filename: str):
    """Serve extracted frame image."""
    path = os.path.join(FRAMES_DIR, filename)
    if not os.path.exists(path):
        return Response(status_code=404)
    return FileResponse(path, media_type="image/jpeg")


@app.get("/api/captions")
async def get_captions():
    """Return raw caption data as JSON."""
    return CAPTION_DATA


def run_server(caption_path: str, port: int = 8400):
    global CAPTION_DATA, CAPTION_PATH, VIDEO_PATH, FRAMES_DIR

    CAPTION_PATH = os.path.abspath(caption_path)
    with open(CAPTION_PATH) as f:
        CAPTION_DATA = json.load(f)

    VIDEO_PATH = CAPTION_DATA["video"]["path"]
    video_name = Path(VIDEO_PATH).stem
    FRAMES_DIR = os.path.join(os.path.dirname(VIDEO_PATH), f".{video_name}_caption", "frames")

    print(f"Serving at http://localhost:{port}")
    print(f"  Video: {VIDEO_PATH}")
    print(f"  Frames: {FRAMES_DIR}")
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python serve.py <captions.json> [--port 8400]")
        sys.exit(1)

    caption_path = sys.argv[1]
    port = 8400
    if "--port" in sys.argv:
        port = int(sys.argv[sys.argv.index("--port") + 1])

    run_server(caption_path, port)
