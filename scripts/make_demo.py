"""
Turn a recorded SwarmScout mission into a captioned highlight video (+ a short GIF for the README).

  python scripts\\make_demo.py runs\\swarm\\20261211_101500
  python scripts\\make_demo.py runs\\swarm\\20261211_101500 --fast 8 --max-moments 7 --gif-seconds 12

Needs the run folder to contain mission.mp4 (record with --record) and log.txt.
Key moments (plate reject, plate match, lock, drone lost, track swap, re-acquire, weather,
mission result) play at normal speed with a caption; everything between is fast-forwarded.

Outputs in the run folder: demo.mp4 (H.264 if ffmpeg is installed), demo_gif.gif
"""
import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

# (regex on a log line, caption template, priority, seconds before, seconds after); first occurrence of each kind
MOMENTS = [
    (r"CANDIDATE", "{d} spots a possible match - verification is auctioned", 6, 3, 3),
    (r"REJECT .*plate (\S+) \(.*!=", "Look-alike checked up close: plate {p} is NOT the target", 2, 7, 3),
    (r"CONFIRM .*plate (\S+)", "Plate {p} matches - confirmed by a second drone", 1, 7, 2),
    (r"LOCK .*tracker (drone_\d)|(drone_\d): now TRACKING", "LOCKED - {t} follows the suspect", 1, 1, 4),
    (r"suspect noticed", "The suspect notices a low drone and starts evading", 7, 2, 3),
    (r"brought down by the suspect", "{d} is brought down - the swarm reorganises", 3, 3, 4),
    (r"destroyed \(failure injection\)", "{d} is lost - a peer takes over the track", 3, 2, 6),
    (r"track swapped", "Track swapped to a twin - caught by a plate re-check", 2, 4, 4),
    (r"HANDOFF lost", "Target lost from view - the swarm re-acquires it", 4, 2, 6),
    (r"weather is now", "The weather turns: heavy rain at sunset", 5, 4, 3),
    (r"MISSION (SUCCESS|FAIL|ABORTED)", "MISSION {r} - handover to the tactical team", 0, 4, 5),
]
LINE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s+(.*)$")


def parse_log(path):
    out = []
    for line in Path(path).read_text(errors="ignore").splitlines():
        m = LINE.match(line)
        if m:
            out.append((float(m.group(1)), m.group(2)))
    return out


def find_moments(log, max_moments):
    found, seen = [], set()
    for t, text in log:
        for k, (pat, cap, pri, pre, post) in enumerate(MOMENTS):
            if k in seen:
                continue
            mm = re.search(pat, text)
            if not mm:
                continue
            d = re.match(r"(drone_\d)", text) or re.search(r"(drone_\d)", text)
            g1 = next((g for g in mm.groups() if g), "") if mm.groups() else ""
            caption = cap.format(d=d.group(1) if d else "a drone", p=g1, t=g1, r=g1)
            if "MISSION" in pat and g1 != "SUCCESS":
                caption = f"MISSION {g1}"
            found.append({"t": t, "caption": caption, "pri": pri, "pre": pre, "post": post})
            seen.add(k)
    found.sort(key=lambda m: (m["pri"], m["t"]))
    keep = sorted(found[:max_moments], key=lambda m: m["t"])
    return keep


def build_timeline(moments, duration, fast, intro_caption):
    """List of (start, end, speed, caption) covering [0, duration]."""
    wins = []
    for m in moments:
        a, b = max(0.0, m["t"] - m["pre"]), min(duration, m["t"] + m["post"])
        if wins and a <= wins[-1][1]:                       # merge overlapping windows, keep both captions
            wins[-1] = (wins[-1][0], max(b, wins[-1][1]), wins[-1][2] + [(m["t"], m["caption"])])
        else:
            wins.append((a, b, [(m["t"], m["caption"])]))
    segs, cur = [], 0.0
    for a, b, caps in wins:
        if a > cur:
            segs.append((cur, a, fast, intro_caption if cur == 0 else ""))
        segs.append((a, b, 1.0, caps))
        cur = b
    if cur < duration:
        segs.append((cur, duration, fast, ""))
    return segs


def caption_band(img, text, sub=None):
    h, w = img.shape[:2]
    band = img[h - 70:h].copy()
    img[h - 70:h] = cv2.addWeighted(band, 0.35, np.zeros_like(band), 0.65, 0)
    scale = 0.9 if len(text) < 60 else 0.75
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.putText(img, text, ((w - tw) // 2, h - 30), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
    if sub:
        (sw, _), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.putText(img, sub, ((w - sw) // 2, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (190, 190, 190), 1, cv2.LINE_AA)


def card(size, lines):
    w, h = size
    img = np.full((h, w, 3), 18, np.uint8)
    y = h // 2 - 30 * (len(lines) - 1)
    for text, scale, col in lines:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        cv2.putText(img, text, ((w - tw) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 2, cv2.LINE_AA)
        y += int(th * 2.2)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="run folder with mission.mp4 and log.txt")
    ap.add_argument("--fast", type=float, default=6.0, help="speed of the parts between key moments")
    ap.add_argument("--max-moments", type=int, default=8)
    ap.add_argument("--fps", type=int, default=20, help="output frame rate")
    ap.add_argument("--title", default="SwarmScout")
    ap.add_argument("--subtitle", default="4 autonomous drones hunt a hijacked car")
    ap.add_argument("--gif-seconds", type=float, default=12.0)
    ap.add_argument("--gif-width", type=int, default=640)
    args = ap.parse_args()

    run = Path(args.run)
    src = cv2.VideoCapture(str(run / "mission.mp4"))
    if not src.isOpened():
        raise SystemExit(f"cannot open {run / 'mission.mp4'} (record a run with --record)")
    src_fps = src.get(cv2.CAP_PROP_FPS) or 5.0
    n_src = int(src.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(src.get(cv2.CAP_PROP_FRAME_WIDTH)), int(src.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = n_src / src_fps
    log = parse_log(run / "log.txt") if (run / "log.txt").exists() else []
    summary = json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() else {}
    if summary.get("outcome_t"):                       # stop shortly after the mission result
        duration = min(duration, float(summary["outcome_t"]) + 6.0)
        log = [(t, x) for t, x in log if t <= duration]
    moments = find_moments(log, args.max_moments)
    if summary.get("t_lock") is not None and not any("LOCK" in m["caption"] for m in moments):
        moments.append({"t": float(summary["t_lock"]), "caption": "LOCKED - the swarm follows the suspect",
                        "pri": 1, "pre": 1, "post": 4})
        moments.sort(key=lambda m: m["t"])
    intro = f"{summary.get('drones', 4)} drones split the district and search independently"
    moments.insert(0, {"t": 0.0, "caption": intro, "pri": -1, "pre": 0, "post": 4})
    segs = build_timeline(moments, duration, args.fast, "")
    print(f"source: {n_src} frames @ {src_fps:.1f} fps ({duration:.0f} s), {len(moments)} key moments")
    for a, b, sp, cap in segs:
        c = cap if isinstance(cap, str) else " | ".join(x[1] for x in cap)
        print(f"  {a:6.1f}-{b:6.1f}s  x{sp:<4g} {c}")

    tmp = run / "_demo_raw.mp4"
    out = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (W, H))
    gif_frames, gif_center = [], next((m["t"] for m in moments if "LOCK" in m["caption"]), None)

    def write(img, n=1):
        for _ in range(n):
            out.write(img)

    # title card
    write(card((W, H), [(args.title, 2.2, (0, 200, 255)), (args.subtitle, 1.0, (255, 255, 255)),
                        (f"target: {summary.get('color', 'white')} {summary.get('make', 'toyota')}  plate "
                         f"{summary.get('target_plate', '')}", 0.7, (180, 180, 180))]), int(args.fps * 3))

    seg_i, acc, fi = 0, 0.0, 0
    per_src = args.fps / src_fps                    # output frames per source frame at 1x
    while True:
        ok, frame = src.read()
        if not ok:
            break
        t = fi / src_fps
        fi += 1
        while seg_i < len(segs) - 1 and t >= segs[seg_i][1]:
            seg_i += 1
        a, b, speed, cap = segs[seg_i]
        acc += per_src / speed
        reps = int(acc)
        acc -= reps
        if reps == 0:
            continue
        img = frame.copy()
        if isinstance(cap, list):                   # key-moment window: newest caption that has started
            text = next((c for tt, c in reversed(cap) if t >= tt - 2), cap[0][1])
            caption_band(img, text, f"t = {t:.0f} s")
        elif cap:
            caption_band(img, cap, f"x{speed:g}")
        if speed > 1:
            cv2.putText(img, f">> x{speed:g}", (W - 130, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 255), 2, cv2.LINE_AA)
        write(img, reps)
        if gif_center is not None and abs(t - gif_center) <= args.gif_seconds / 2 and fi % 1 == 0:
            gif_frames.append(frame)

    # end card
    res = summary.get("outcome", "")
    lines = [(f"MISSION {res}" if res else "MISSION COMPLETE", 1.8, (0, 200, 0) if res == "SUCCESS" else (0, 0, 255))]
    if summary:
        lines += [(f"locked at {summary.get('t_lock')} s   handover at {summary.get('outcome_t')} s", 0.8, (255, 255, 255)),
                  (f"look-alikes rejected by plate: {summary.get('plate_rejects', 0)}   drones lost: "
                   f"{summary.get('drones_shot', 0)}   dropouts: {summary.get('dropouts', 0)}", 0.7, (200, 200, 200))]
    write(card((W, H), lines), int(args.fps * 4))
    out.release()

    final = run / "demo.mp4"
    ff = shutil.which("ffmpeg")
    if ff:
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(final)], check=True)
        tmp.unlink()
    else:
        tmp.replace(final)
        print("(ffmpeg not found: demo.mp4 uses the mp4v codec; install with  winget install Gyan.FFmpeg  for H.264)")
    print(f"saved {final}")

    if gif_frames:
        from PIL import Image
        step = max(1, int(round(src_fps / 5)))                   # ~5 fps GIF keeps it small
        frames = gif_frames[::step]
        gw = args.gif_width
        gh = int(H * gw / W)
        imgs = [Image.fromarray(cv2.cvtColor(cv2.resize(f, (gw, gh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
                .convert("P", palette=Image.ADAPTIVE, colors=128) for f in frames]
        gif = run / "demo_gif.gif"
        imgs[0].save(gif, save_all=True, append_images=imgs[1:], duration=int(1000 * step / src_fps), loop=0)
        print(f"saved {gif} ({len(imgs)} frames, around the lock)")


if __name__ == "__main__":
    main()
