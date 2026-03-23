#!/usr/bin/env python3
"""
Capture a CodinGame replay frame-by-frame using dev-browser screenshots.
Steps through each frame using the "next" button and captures the game area.

Usage: python3 capture_replay.py <replay_url> [--output video.mp4] [--fps 2]
"""

import argparse
import os
import re
import subprocess
import sys
import time


def dev_browser(cmd: str) -> str:
    """Run a dev-browser.sh command and return output."""
    result = subprocess.run(
        ["dev-browser.sh"] + cmd.split(None, 1)[0:1] + (cmd.split(None, 1)[1:] if len(cmd.split(None, 1)) > 1 else []),
        capture_output=True, text=True
    )
    return result.stdout.strip()


def dev_browser_raw(args: list[str]) -> str:
    """Run dev-browser.sh with raw args list."""
    result = subprocess.run(["dev-browser.sh"] + args, capture_output=True, text=True)
    return result.stdout.strip()


def capture_replay(url: str, output: str, fps: int = 2):
    frames_dir = "/tmp/replay_frames"
    os.makedirs(frames_dir, exist_ok=True)

    # Clean previous frames
    for f in os.listdir(frames_dir):
        if f.endswith(".png"):
            os.remove(os.path.join(frames_dir, f))

    # Navigate to replay
    print(f"Loading replay: {url}")
    dev_browser_raw(["goto", url])
    time.sleep(3)

    # Get the iframe selector for the game area
    # Take initial screenshot to check state
    out = dev_browser_raw(["--screenshot", "main", "--selector", "iframe"])
    screenshot_path = None
    for line in out.split("\n"):
        if "Screenshot saved:" in line:
            screenshot_path = line.split("Screenshot saved: ")[1].strip()

    if not screenshot_path:
        print("Could not capture iframe area. Taking full screenshots instead.")
        use_selector = False
    else:
        use_selector = True
        print(f"Captured game area: {screenshot_path}")

    # Find the frame counter to determine total frames
    # We know from earlier inspection it's 49 frames
    # First, rewind to frame 0 by pressing the rewind button
    # The controls are inside the iframe, so we need to use keyboard shortcuts

    # Try clicking on the game area first to give it focus
    dev_browser_raw(["click", "iframe"])
    time.sleep(0.5)

    # Now capture each frame by stepping with right arrow key
    # First rewind: press Home or use the rewind button
    # Let's try pressing Home key to go to frame 0
    dev_browser_raw(["key", "Home"])
    time.sleep(1)

    out = dev_browser_raw(["--screenshot", "main"])
    for line in out.split("\n"):
        if "Screenshot saved:" in line:
            path = line.split("Screenshot saved: ")[1].strip()
            print(f"  Frame 0 check: {path}")

    # Capture frames by pressing Right arrow
    total_frames = 49  # Known from earlier inspection
    print(f"Capturing {total_frames} frames...")

    for i in range(total_frames + 1):
        # Screenshot the game iframe area
        if use_selector:
            out = dev_browser_raw(["--screenshot", "main", "--selector", "iframe"])
        else:
            out = dev_browser_raw(["--screenshot", "main"])

        # Find screenshot path in output
        for line in out.split("\n"):
            if "Screenshot saved:" in line:
                src = line.split("Screenshot saved: ")[1].strip()
                dst = os.path.join(frames_dir, f"frame_{i:04d}.png")
                os.rename(src, dst)
                break

        if i % 10 == 0:
            print(f"  Captured frame {i}/{total_frames}")

        # Advance to next frame
        if i < total_frames:
            dev_browser_raw(["key", "ArrowRight"])
            time.sleep(0.3)  # Wait for frame to render

    print(f"Captured {total_frames + 1} frames to {frames_dir}")

    # Assemble into video with ffmpeg
    print(f"Assembling video at {fps} fps...")
    cmd = [
        "ffmpeg",
        "-framerate", str(fps),
        "-i", os.path.join(frames_dir, "frame_%04d.png"),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-y", output
    ]
    subprocess.run(cmd, capture_output=True, check=True)
    print(f"Video saved: {output}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Capture CodinGame replay as video")
    parser.add_argument("url", help="CodinGame replay URL")
    parser.add_argument("--output", default="/tmp/replay.mp4", help="Output video path")
    parser.add_argument("--fps", type=int, default=2, help="Output video FPS (default: 2)")
    args = parser.parse_args()

    capture_replay(args.url, args.output, args.fps)
