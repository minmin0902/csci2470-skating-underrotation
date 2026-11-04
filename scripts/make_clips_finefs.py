"""Turn FineFS annotations into jump clips + clips.csv for pilot.py (solo jumps only).

  python make_clips_finefs.py --ann FineFS/annotation --video FineFS/video --max 40

Uses only videos you actually downloaded (e.g. 0.mp4 ... 9.mp4).
Also prints how many under-rotation marks (<, <<, q) exist across ALL annotation files.
"""
import argparse, glob, json, os, re, subprocess, collections
import imageio_ffmpeg

FF = imageio_ffmpeg.get_ffmpeg_exe()


def to_sec(ms):                      # "1-25" -> 85 s  (minute-second)
    m, s = ms.strip().split("-")
    return int(m) * 60 + float(s)


def rotations(code):                 # "3A" -> 3.5, "4T<" -> 4, "2Lz" -> 2
    m = re.match(r"(\d)([A-Za-z]+)", code)
    if not m:
        return None
    return int(m.group(1)) + (0.5 if m.group(2).startswith("A") else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", default="FineFS/annotation")
    ap.add_argument("--video", default="FineFS/video")
    ap.add_argument("--out_dir", default="clips")
    ap.add_argument("--max", type=int, default=40)
    ap.add_argument("--pad", type=float, default=0.3, help="seconds added before/after")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    marks, rows = collections.Counter(), []
    files = sorted(glob.glob(os.path.join(args.ann, "*.json")), key=lambda p: int(os.path.basename(p)[:-5]))
    for f in files:
        sid = os.path.basename(f)[:-5]
        d = json.load(open(f))
        els = d.get("executed_element", {})
        for ek, e in els.items():
            for side in ("info", "linfo", "minfo", "rinfo"):
                v = e.get(side)
                v = v if isinstance(v, list) else [v]
                marks.update(str(x) for x in v if x not in (0, "0", -1, None))
            vid = os.path.join(args.video, f"{sid}.mp4")
            if e.get("coarse_class") != "jump" or e.get("jump_comb") != 0 or not os.path.exists(vid):
                continue
            if len(rows) >= args.max:
                continue
            code = e["element"]
            rot = rotations(code)
            try:
                a, b = e["time"].split(",")
                t0, t1 = to_sec(a) - args.pad, to_sec(b) + args.pad
            except Exception:
                print("bad time", sid, ek, e.get("time")); continue
            name = f"s{sid}_{ek}"
            out = os.path.join(args.out_dir, f"{name}.mp4")
            subprocess.run([FF, "-loglevel", "error", "-y", "-ss", f"{max(t0,0):.2f}", "-to", f"{t1:.2f}",
                            "-i", vid, "-c:v", "libx264", "-an", out], check=True)
            v = e.get("info", 0); v = v if isinstance(v, list) else [v]
            mark = "/".join(str(x) for x in v if x not in (0, "0", -1, None))
            rows.append(f"{name},finefs:{sid},{t0:.2f},{t1:.2f},{code},{rot},{mark}")
            print(f"cut {name:20s} {code:8s} rot={rot} {t0:.1f}-{t1:.1f}s mark={mark}")

    with open("clips.csv", "w") as fh:
        fh.write("name,url,start,end,jump,rotations,mark\n" + "\n".join(rows) + "\n")
    print(f"\n{len(rows)} solo-jump clips -> clips.csv")
    print("special marks across all annotations:", dict(marks.most_common()))


if __name__ == "__main__":
    main()
