#!/usr/bin/env python3
"""
Video caption library — indexes .captions.json files into SQLite and serves a search UI.

Usage:
    python library.py --scan E:\Videos          # index a folder
    python library.py --scan E:\Videos --serve  # index then open search UI
    python library.py --serve                   # just open search UI
    python library.py --serve --port 8401       # custom port
"""

import argparse
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, FileResponse, Response
import uvicorn

DB_PATH = Path(__file__).parent / "library.db"

# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_db() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS videos (
                id          INTEGER PRIMARY KEY,
                path        TEXT UNIQUE NOT NULL,
                filename    TEXT NOT NULL,
                duration    REAL DEFAULT 0,
                width       INTEGER DEFAULT 0,
                height      INTEGER DEFAULT 0,
                indexed_at  TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS segments (
                id              INTEGER PRIMARY KEY,
                video_id        INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
                timestamp_start REAL NOT NULL,
                timestamp_end   REAL NOT NULL,
                visual          TEXT DEFAULT '',
                speech          TEXT DEFAULT '',
                frame_paths     TEXT DEFAULT ''
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS segments_fts USING fts5(
                visual,
                speech,
                content='segments',
                content_rowid='id'
            );

            CREATE TRIGGER IF NOT EXISTS segments_ai AFTER INSERT ON segments BEGIN
                INSERT INTO segments_fts(rowid, visual, speech)
                VALUES (new.id, new.visual, new.speech);
            END;

            CREATE TRIGGER IF NOT EXISTS segments_ad AFTER DELETE ON segments BEGIN
                INSERT INTO segments_fts(segments_fts, rowid, visual, speech)
                VALUES ('delete', old.id, old.visual, old.speech);
            END;

            CREATE INDEX IF NOT EXISTS idx_segments_video ON segments(video_id);
        """)


# ---------------------------------------------------------------------------
# Indexing
# ---------------------------------------------------------------------------

def index_folder(folder: str, verbose: bool = True):
    init_db()
    folder_path = Path(folder)
    jsons = sorted(folder_path.rglob("*.captions.json"))

    if not jsons:
        print(f"No .captions.json files found in {folder}")
        return 0

    print(f"Found {len(jsons)} caption file(s) to index...")
    indexed = 0
    skipped = 0

    with get_db() as conn:
        for json_path in jsons:
            try:
                with open(json_path, encoding="utf-8") as f:
                    data = json.load(f)
            except Exception as e:
                print(f"  SKIP {json_path.name}: {e}")
                skipped += 1
                continue

            video_info = data.get("video", {})
            video_path = video_info.get("path", str(json_path))
            filename = video_info.get("filename", json_path.stem)

            # Upsert video row
            existing = conn.execute(
                "SELECT id FROM videos WHERE path = ?", (video_path,)
            ).fetchone()

            now = time.strftime("%Y-%m-%d %H:%M:%S")

            if existing:
                vid_id = existing["id"]
                conn.execute(
                    "UPDATE videos SET filename=?, duration=?, width=?, height=?, indexed_at=? WHERE id=?",
                    (filename, video_info.get("duration", 0),
                     video_info.get("width", 0), video_info.get("height", 0),
                     now, vid_id)
                )
                conn.execute("DELETE FROM segments WHERE video_id = ?", (vid_id,))
            else:
                cur = conn.execute(
                    "INSERT INTO videos (path, filename, duration, width, height, indexed_at) VALUES (?,?,?,?,?,?)",
                    (video_path, filename, video_info.get("duration", 0),
                     video_info.get("width", 0), video_info.get("height", 0), now)
                )
                vid_id = cur.lastrowid

            for seg in data.get("segments", []):
                frame_paths = json.dumps(seg.get("frame_paths", []))
                conn.execute(
                    "INSERT INTO segments (video_id, timestamp_start, timestamp_end, visual, speech, frame_paths) VALUES (?,?,?,?,?,?)",
                    (vid_id, seg.get("timestamp_start", 0), seg.get("timestamp_end", 0),
                     seg.get("visual", ""), seg.get("speech", ""), frame_paths)
                )

            indexed += 1
            if verbose:
                print(f"  [{indexed}/{len(jsons)}] {filename}")

    print(f"\nIndexed {indexed} videos ({skipped} skipped). DB: {DB_PATH}")
    return indexed


def get_stats() -> dict:
    try:
        with get_db() as conn:
            videos = conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0]
            segments = conn.execute("SELECT COUNT(*) FROM segments").fetchone()[0]
            hours = conn.execute("SELECT SUM(duration)/3600 FROM videos").fetchone()[0] or 0
            return {"videos": videos, "segments": segments, "hours": round(hours, 1)}
    except Exception:
        return {"videos": 0, "segments": 0, "hours": 0}


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def search(query: str, limit: int = 50, offset: int = 0) -> list[dict]:
    with get_db() as conn:
        rows = conn.execute("""
            SELECT
                s.id, s.timestamp_start, s.timestamp_end,
                s.visual, s.speech, s.frame_paths,
                v.path AS video_path, v.filename, v.duration,
                v.width, v.height,
                snippet(segments_fts, 0, '<mark>', '</mark>', '…', 20) AS snippet_visual,
                snippet(segments_fts, 1, '<mark>', '</mark>', '…', 20) AS snippet_speech
            FROM segments_fts
            JOIN segments s ON segments_fts.rowid = s.id
            JOIN videos v ON s.video_id = v.id
            WHERE segments_fts MATCH ?
            ORDER BY rank
            LIMIT ? OFFSET ?
        """, (query, limit, offset)).fetchall()

        results = []
        for r in rows:
            try:
                fps = [p for p in json.loads(r["frame_paths"]) if p]
            except Exception:
                fps = []
            results.append({
                "id": r["id"],
                "timestamp_start": r["timestamp_start"],
                "timestamp_end": r["timestamp_end"],
                "visual": r["visual"],
                "speech": r["speech"],
                "snippet_visual": r["snippet_visual"],
                "snippet_speech": r["snippet_speech"],
                "frame_paths": fps,
                "video_path": r["video_path"],
                "filename": r["filename"],
                "duration": r["duration"],
                "width": r["width"],
                "height": r["height"],
            })
        return results


def count_results(query: str) -> int:
    with get_db() as conn:
        return conn.execute(
            "SELECT COUNT(*) FROM segments_fts WHERE segments_fts MATCH ?", (query,)
        ).fetchone()[0]


# ---------------------------------------------------------------------------
# Web UI
# ---------------------------------------------------------------------------

app = FastAPI()


def fmt_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


@app.get("/", response_class=HTMLResponse)
async def index(q: str = "", page: int = 1):
    stats = get_stats()
    results = []
    total = 0
    per_page = 48
    offset = (page - 1) * per_page

    if q:
        try:
            results = search(q, limit=per_page, offset=offset)
            total = count_results(q)
        except Exception as e:
            results = []
            total = 0

    results_html = ""
    if q and not results:
        results_html = '<div class="no-results">No results found.</div>'
    else:
        for r in results:
            thumb = ""
            if r["frame_paths"]:
                fp = r["frame_paths"][0]
                fname = os.path.basename(fp)
                thumb = f'<img src="/thumb?path={fp}" alt="" loading="lazy">'

            snippet = r["snippet_visual"] or r["snippet_speech"] or r["visual"][:200]
            ts = fmt_time(r["timestamp_start"])
            vname = r["filename"]
            if len(vname) > 40:
                vname = "…" + vname[-37:]
            escaped_path = r["video_path"].replace("'", "\\'")

            results_html += f"""
            <div class="card" onclick="openVideo('{escaped_path}', {r['timestamp_start']})">
                <div class="thumb">{thumb}</div>
                <div class="card-body">
                    <div class="card-file" title="{r['filename']}">{vname}</div>
                    <div class="card-ts">{ts}</div>
                    <div class="card-snippet">{snippet}</div>
                </div>
            </div>
            """

    # Pagination
    total_pages = max(1, (total + per_page - 1) // per_page)
    pagination = ""
    if total_pages > 1:
        if page > 1:
            pagination += f'<a href="/?q={q}&page={page-1}" class="page-btn">&#8592; Prev</a>'
        pagination += f'<span class="page-info">Page {page} of {total_pages} ({total} results)</span>'
        if page < total_pages:
            pagination += f'<a href="/?q={q}&page={page+1}" class="page-btn">Next &#8594;</a>'
    elif q and total > 0:
        pagination = f'<span class="page-info">{total} result{"s" if total != 1 else ""}</span>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Video Library Search</title>
    <style>
        * {{ margin:0; padding:0; box-sizing:border-box; }}
        body {{ font-family:'SF Mono','Fira Code','JetBrains Mono',monospace;
                background:#0a0a0f; color:#c8ccd4; min-height:100vh; }}
        .header {{ background:#12131a; border-bottom:1px solid #1e2030;
                   padding:1.2rem 2rem; display:flex; align-items:center; gap:2rem; }}
        .logo {{ font-size:1rem; font-weight:600; color:#e8eaf0; white-space:nowrap; }}
        .search-wrap {{ flex:1; max-width:600px; position:relative; }}
        .search-wrap input {{
            width:100%; padding:0.6rem 1rem; background:#1a1b24;
            border:1px solid #2a2d3a; border-radius:8px; color:#e8eaf0;
            font-family:inherit; font-size:0.9rem; outline:none;
        }}
        .search-wrap input:focus {{ border-color:#4a6fa5; }}
        .stats {{ display:flex; gap:1.5rem; font-size:0.7rem; color:#556;
                  text-transform:uppercase; letter-spacing:0.1em; white-space:nowrap; }}
        .stats span b {{ color:#8899bb; }}
        .container {{ max-width:1600px; margin:0 auto; padding:1.5rem 2rem; }}
        .grid {{ display:grid;
                 grid-template-columns:repeat(auto-fill, minmax(220px, 1fr));
                 gap:1rem; }}
        .card {{ background:#12131a; border:1px solid #1e2030; border-radius:10px;
                 overflow:hidden; cursor:pointer; transition:border-color 0.2s, transform 0.1s; }}
        .card:hover {{ border-color:#3a4a7a; transform:translateY(-2px); }}
        .thumb {{ width:100%; aspect-ratio:16/9; background:#0d0e14;
                  display:flex; align-items:center; justify-content:center; overflow:hidden; }}
        .thumb img {{ width:100%; height:100%; object-fit:cover; display:block; }}
        .card-body {{ padding:0.7rem; }}
        .card-file {{ font-size:0.7rem; color:#667; white-space:nowrap;
                      overflow:hidden; text-overflow:ellipsis; margin-bottom:0.2rem; }}
        .card-ts {{ font-size:0.7rem; color:#4a6fa5; margin-bottom:0.4rem; }}
        .card-snippet {{ font-size:0.75rem; line-height:1.5; color:#9aa0ac;
                         display:-webkit-box; -webkit-line-clamp:3;
                         -webkit-box-orient:vertical; overflow:hidden; }}
        .card-snippet mark {{ background:transparent; color:#d4a94a; font-style:normal; }}
        .no-results {{ text-align:center; padding:4rem; color:#556; font-size:0.9rem; }}
        .pagination {{ display:flex; align-items:center; gap:1rem;
                       justify-content:center; padding:2rem 0; }}
        .page-btn {{ color:#4a6fa5; text-decoration:none; padding:0.4rem 1rem;
                     border:1px solid #1e2030; border-radius:6px; font-size:0.8rem; }}
        .page-btn:hover {{ border-color:#3a4a7a; }}
        .page-info {{ font-size:0.75rem; color:#556; }}
        .empty-state {{ text-align:center; padding:6rem 2rem; color:#556; }}
        .empty-state h2 {{ font-size:1rem; font-weight:400; margin-bottom:0.8rem; color:#778; }}
        .empty-state p {{ font-size:0.8rem; line-height:1.8; }}
        .modal {{ display:none; position:fixed; inset:0; background:rgba(0,0,0,0.85);
                  z-index:1000; align-items:center; justify-content:center; }}
        .modal.open {{ display:flex; }}
        .modal-inner {{ background:#12131a; border:1px solid #2a2d3a; border-radius:12px;
                        width:90vw; max-width:1000px; overflow:hidden; }}
        .modal-header {{ display:flex; justify-content:space-between; align-items:center;
                          padding:0.8rem 1rem; background:#0d0e14; border-bottom:1px solid #1e2030; }}
        .modal-title {{ font-size:0.8rem; color:#8899bb; overflow:hidden;
                        text-overflow:ellipsis; white-space:nowrap; max-width:80%; }}
        .modal-close {{ cursor:pointer; color:#667; font-size:1.2rem;
                         background:none; border:none; padding:0 0.4rem; }}
        .modal-close:hover {{ color:#e8eaf0; }}
        .modal video {{ width:100%; display:block; max-height:70vh; background:#000; }}
        @media (max-width:600px) {{
            .stats {{ display:none; }}
            .grid {{ grid-template-columns:repeat(auto-fill, minmax(160px, 1fr)); }}
        }}
    </style>
</head>
<body>
    <div class="header">
        <div class="logo">Video Library</div>
        <form class="search-wrap" method="get" action="/">
            <input type="text" name="q" value="{q}"
                   placeholder="Search descriptions… (e.g. kitchen, red dress, outdoor)"
                   autofocus>
        </form>
        <div class="stats">
            <span><b>{stats['videos']}</b> videos</span>
            <span><b>{stats['segments']}</b> segments</span>
            <span><b>{stats['hours']}</b> hrs</span>
        </div>
    </div>

    <div class="container">
        {"" if q else _empty_state(stats)}
        <div class="grid">{results_html}</div>
        <div class="pagination">{pagination}</div>
    </div>

    <div class="modal" id="modal">
        <div class="modal-inner">
            <div class="modal-header">
                <div class="modal-title" id="modal-title"></div>
                <button class="modal-close" onclick="closeModal()">&#x2715;</button>
            </div>
            <video id="modal-video" controls></video>
        </div>
    </div>

    <script>
        function openVideo(path, timestamp) {{
            const modal = document.getElementById('modal');
            const video = document.getElementById('modal-video');
            const title = document.getElementById('modal-title');
            title.textContent = path;
            video.src = '/video?path=' + encodeURIComponent(path);
            video.load();
            modal.classList.add('open');
            video.addEventListener('loadedmetadata', () => {{
                video.currentTime = timestamp;
                video.play();
            }}, {{ once: true }});
        }}
        function closeModal() {{
            const modal = document.getElementById('modal');
            const video = document.getElementById('modal-video');
            video.pause();
            video.src = '';
            modal.classList.remove('open');
        }}
        document.getElementById('modal').addEventListener('click', (e) => {{
            if (e.target === e.currentTarget) closeModal();
        }});
        document.addEventListener('keydown', (e) => {{
            if (e.key === 'Escape') closeModal();
        }});
    </script>
</body>
</html>"""


def _empty_state(stats: dict) -> str:
    if stats["videos"] == 0:
        return """<div class="empty-state">
            <h2>No videos indexed yet</h2>
            <p>Run the indexer to scan your caption files:<br><br>
            <code>python library.py --scan E:\\Videos</code></p>
        </div>"""
    return f"""<div class="empty-state">
        <h2>{stats['videos']} videos indexed &mdash; {stats['hours']} hours of content</h2>
        <p>Type a description in the search box to find matching scenes.<br>
        Examples: &nbsp;<code>outdoor</code> &nbsp; <code>red dress</code> &nbsp; <code>kitchen</code></p>
    </div>"""


@app.get("/thumb")
async def serve_thumb(path: str = Query(...)):
    if not os.path.exists(path):
        return Response(status_code=404)
    ext = Path(path).suffix.lower()
    mime = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"
    return FileResponse(path, media_type=mime)


@app.get("/video")
async def serve_video(request: Request, path: str = Query(...)):
    if not os.path.exists(path):
        return Response(status_code=404)
    file_size = os.path.getsize(path)
    import mimetypes
    from fastapi.responses import StreamingResponse
    mime = mimetypes.guess_type(path)[0] or "video/mp4"
    range_header = request.headers.get("range")
    if range_header:
        start, end = range_header.replace("bytes=", "").split("-")
        start = int(start)
        end = int(end) if end else min(start + 5_000_000, file_size - 1)
        def iter_range():
            with open(path, "rb") as f:
                f.seek(start)
                remaining = end - start + 1
                while remaining > 0:
                    chunk = f.read(min(65536, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                    yield chunk
        return StreamingResponse(iter_range(), status_code=206, headers={
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(end - start + 1),
            "Content-Type": mime,
        })
    return FileResponse(path, media_type=mime)


@app.get("/api/reindex")
async def reindex(folder: str = Query(...)):
    count = index_folder(folder, verbose=False)
    stats = get_stats()
    return {"indexed": count, "stats": stats}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Video caption library indexer + search UI")
    parser.add_argument("--scan", metavar="FOLDER", help="Scan folder for .captions.json files")
    parser.add_argument("--serve", action="store_true", help="Launch search web UI")
    parser.add_argument("--port", type=int, default=8401, help="Port for web UI (default: 8401)")
    args = parser.parse_args()

    if not args.scan and not args.serve:
        parser.print_help()
        sys.exit(0)

    init_db()

    if args.scan:
        index_folder(args.scan)

    if args.serve:
        print(f"\nSearch UI at http://localhost:{args.port}")
        uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
