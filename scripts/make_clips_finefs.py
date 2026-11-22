"""Cut every solo jump out of the FineFS program videos and write the label table.

  python scripts/make_clips_finefs.py --ann ~/skate/FineFS/annotation --video ~/scratch/FineFS/video \
         --out_dir ~/scratch/skate_data/clips --csv ~/scratch/skate_data/clips.csv

- FineFS times are whole seconds ("1-25,1-27"), so we pad 1 s before and after to keep takeoff and landing.
- Clips that already exist are skipped, so the job can be re-run after a timeout.
- split: FineFS says 933 train / 234 test programs (short 583:146, free 350:88) but we could not find
  the official list, so we draw a fixed random split with the same counts, by program (seed 2470).
  All jumps of one program stay on the same side.
"""
import argparse, collections, glob, json, os, random, re, subprocess
import imageio_ffmpeg

FF = imageio_ffmpeg.get_ffmpeg_exe()
N_SHORT, N_ALL, TEST_SHORT, TEST_FREE = 729, 1167, 146, 88


def to_sec(ms):                      # "1-25" -> 85 s  (minute-second)
    m, s = ms.strip().split("-")
    return int(m) * 60 + float(s)


def rotations(code):                 # "3A" -> 3.5, "4T" -> 4, "2Lz" -> 2
    m = re.match(r"(\d)([A-Za-z]+)", code)
    if not m:
        return None
    return int(m.group(1)) + (0.5 if m.group(2).startswith("A") else 0.0)


def test_ids(seed=2470):
    r = random.Random(seed)
    return set(r.sample(range(0, N_SHORT), TEST_SHORT)) | set(r.sample(range(N_SHORT, N_ALL), TEST_FREE))


def label(marks):                    # judges' mark -> class name
    s = " ".join(marks)
    if "<<" in s: return "<<"
    if "<" in s: return "<"
    if "q" in s: return "q"
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", default=os.path.expanduser("~/skate/FineFS/annotation"))
    ap.add_argument("--video", default=os.path.expanduser("~/scratch/FineFS/video"))
    ap.add_argument("--out_dir", default=os.path.expanduser("~/scratch/skate_data/clips"))
    ap.add_argument("--csv", default=os.path.expanduser("~/scratch/skate_data/clips.csv"))
    ap.add_argument("--max", type=int, default=0, help="0 = all solo jumps")
    ap.add_argument("--pad", type=float, default=1.0, help="seconds added before/after")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    test = test_ids()

    rows, n_cut, n_skip, n_fail = [], 0, 0, 0
    files = sorted(glob.glob(os.path.join(args.ann, "*.json")), key=lambda p: int(os.path.basename(p)[:-5]))
    if files:
        print("annotation keys:", sorted(json.load(open(files[0])).keys()))
    for f in files:
        sid = os.path.basename(f)[:-5]
        vid = os.path.join(args.video, f"{sid}.mp4")
        if not os.path.exists(vid):
            continue
        for ek, e in json.load(open(f)).get("executed_element", {}).items():
            if e.get("coarse_class") != "jump" or e.get("jump_comb") != 0:
                continue
            if args.max and len(rows) >= args.max:
                break
            code = e["element"]
            rot = rotations(code)
            try:
                a, b = e["time"].split(",")
                t0, t1 = max(to_sec(a) - args.pad, 0), to_sec(b) + args.pad
            except Exception:
                print("bad time", sid, ek, e.get("time")); continue
            if rot is None or t1 <= t0:
                print("skip", sid, ek, code, e.get("time")); continue
            name = f"s{sid}_{ek}"
            out = os.path.join(args.out_dir, f"{name}.mp4")
            if os.path.exists(out) and os.path.getsize(out) > 0:
                n_skip += 1
            else:
                tmp = out + ".tmp.mp4"
                r = subprocess.run([FF, "-loglevel", "error", "-y", "-ss", f"{t0:.2f}", "-to", f"{t1:.2f}",
                                    "-i", vid, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", tmp])
                if r.returncode != 0 or not os.path.exists(tmp) or os.path.getsize(tmp) == 0:
                    n_fail += 1; print("FAIL", name); continue
                os.replace(tmp, out); n_cut += 1
                if n_cut % 100 == 0: print("cut", n_cut, flush=True)
            v = e.get("info", 0); v = v if isinstance(v, list) else [v]
            marks = [str(x) for x in v if x not in (0, "0", -1, None)]
            rows.append({"name": name, "sample": int(sid), "split": "test" if int(sid) in test else "train",
                         "start": round(t0, 2), "end": round(t1, 2), "pad": args.pad, "jump": code,
                         "rotations": rot, "mark": "/".join(marks), "label": label(marks),
                         "invalid": int(any("*" in m for m in marks))})

    os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
    cols = ["name", "sample", "split", "start", "end", "pad", "jump", "rotations", "mark", "label", "invalid"]
    with open(args.csv, "w") as fh:
        fh.write(",".join(cols) + "\n")
        for r in rows:
            fh.write(",".join(str(r[c]) for c in cols) + "\n")
    print(f"\n{len(rows)} solo jumps -> {args.csv}   (new {n_cut}, already there {n_skip}, failed {n_fail})")
    c = collections.Counter((r["split"], r["label"]) for r in rows)
    for sp in ("train", "test"):
        print(sp, {k: c[(sp, k)] for k in ("ok", "q", "<", "<<")})


if __name__ == "__main__":
    main()
