"""Cut the jump combinations (e.g. 3Lz+3T) out of the FineFS program videos, to get more under-rotated examples.

clips.csv only has solo jumps (2,934). FineFS also has 1,648 combinations with ~3,570 jumps in them, 326 of them
under-rotated. A combination has ONE time range for all its jumps, so each clip holds 2-3 jumps.

  python scripts/data/make_clips_combos.py              # train programs only -> ~/skate/data/clips_combos + clips_combos.csv
  python scripts/data/make_clips_combos.py --no_cut     # only write the table (no videos needed)

clips_combos.csv has the same columns as clips.csv, plus:
  labels    one label per jump in order, e.g. "ok|<"      label = the worst of them (so label != ok means
  n_jumps   how many jumps in the combination               "at least one jump in this clip is under-rotated")
  rotations = the biggest jump's rotations. mark = judges' marks per jump, ";" between jumps.
Same split as clips.csv (by program, seed 2470). Only train programs by default: the test set stays solo jumps.
Under-rotated combinations come first in the table, so they are also cut and extracted first.
"""
import argparse, collections, glob, json, os, subprocess

from make_clips_finefs import FF, to_sec, rotations, test_ids, label

ORDER = ["ok", "q", "<", "<<"]


def marks_of(v):
    v = v if isinstance(v, list) else [v]
    return [str(x) for x in v if x not in (0, "0", -1, None)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", default=os.path.expanduser("~/skate/FineFS/annotation"))
    ap.add_argument("--video", default=os.path.expanduser("~/skate/FineFS/video"))
    ap.add_argument("--out_dir", default=os.path.expanduser("~/skate/data/clips_combos"))
    ap.add_argument("--csv", default=os.path.expanduser("~/skate/data/clips_combos.csv"))
    ap.add_argument("--split", default="train", help="train, test or all")
    ap.add_argument("--pad", type=float, default=1.0, help="seconds added before/after")
    ap.add_argument("--no_cut", action="store_true", help="only write the table")
    args = ap.parse_args()
    test = test_ids()

    rows = []
    files = sorted(glob.glob(os.path.join(args.ann, "*.json")), key=lambda p: int(os.path.basename(p)[:-5]))
    for f in files:
        sid = os.path.basename(f)[:-5]
        split = "test" if int(sid) in test else "train"
        if args.split != "all" and split != args.split:
            continue
        for ek, e in json.load(open(f)).get("executed_element", {}).items():
            if e.get("coarse_class") != "jump" or e.get("jump_comb") in (0, -1):
                continue
            code = e["element"].replace(",", "").strip()
            rots = [r for r in (rotations(p) for p in code.split("+")) if r is not None]   # drops SEQ / REP
            infos = [marks_of(e.get(k, 0)) for k in ("linfo", "minfo", "rinfo") if k in e]
            try:
                a, b = e["time"].split(",")
                t0, t1 = max(to_sec(a) - args.pad, 0), to_sec(b) + args.pad
            except Exception:
                print("bad time", sid, ek, e.get("time")); continue
            if len(rots) < 2 or len(infos) < 2 or t1 <= t0:
                print("skip", sid, ek, code, e.get("time")); continue
            labels = [label(m) for m in infos]
            rows.append({"name": f"s{sid}_{ek}", "sample": int(sid), "split": split, "start": round(t0, 2),
                         "end": round(t1, 2), "pad": args.pad, "jump": code, "rotations": max(rots),
                         "mark": ";".join("/".join(m) for m in infos), "label": max(labels, key=ORDER.index),
                         "invalid": int(any("*" in x for m in infos for x in m)),
                         "labels": "|".join(labels), "n_jumps": len(rots)})
    rows.sort(key=lambda r: r["label"] == "ok")          # under-rotated first (stable: program order inside)

    n_cut = n_skip = n_fail = n_novid = 0
    if not args.no_cut:
        os.makedirs(args.out_dir, exist_ok=True)
        for r in rows:
            vid = os.path.join(args.video, f"{r['sample']}.mp4"); out = os.path.join(args.out_dir, f"{r['name']}.mp4")
            if os.path.exists(out) and os.path.getsize(out) > 0:
                n_skip += 1; continue
            if not os.path.exists(vid):
                n_novid += 1; continue
            tmp = out + ".tmp.mp4"
            p = subprocess.run([FF, "-loglevel", "error", "-y", "-ss", f"{r['start']:.2f}", "-to", f"{r['end']:.2f}",
                                "-i", vid, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", tmp])
            if p.returncode != 0 or not os.path.exists(tmp) or os.path.getsize(tmp) == 0:
                n_fail += 1; print("FAIL", r["name"]); continue
            os.replace(tmp, out); n_cut += 1
            if n_cut % 100 == 0: print("cut", n_cut, flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
    cols = ["name", "sample", "split", "start", "end", "pad", "jump", "rotations", "mark", "label", "invalid", "labels", "n_jumps"]
    with open(args.csv, "w") as fh:
        fh.write(",".join(cols) + "\n")
        for r in rows:
            fh.write(",".join(str(r[c]) for c in cols) + "\n")
    print(f"\n{len(rows)} combinations ({sum(r['n_jumps'] for r in rows)} jumps) -> {args.csv}"
          + ("" if args.no_cut else f"   (new {n_cut}, already there {n_skip}, failed {n_fail}, no video {n_novid})"))
    c = collections.Counter((r["split"], r["label"]) for r in rows if not r["invalid"])
    j = collections.Counter((r["split"], l) for r in rows if not r["invalid"] for l in r["labels"].split("|"))
    for sp in ("train", "test"):
        if any(k[0] == sp for k in c):
            print(sp, "clips", {k: c[(sp, k)] for k in ORDER}, "| jumps", {k: j[(sp, k)] for k in ORDER})


if __name__ == "__main__":
    main()
