"""Pack the 3D joints of the 100 fps landing crops (extract_3d_landing.py) into one file.

  python scripts/data/pack_landing.py          # -> dataset/ours/joints3d_land100.npz
Per clip 97 frames (1 second: flight + landing, 100 fps), 23 joints = the 17 COCO joints + the 6 foot joints.
Frame i is a real 25 fps frame when i % 4 == 0, 50 fps when i % 2 == 0. `done` says which frames have joints so far,
so this can be run while the extraction is still going (bigru_fps.py only uses clips that are complete).
"""
import argparse, glob, os
import numpy as np
from pack_sam3d import MHR_TO_COCO
from pack_sam3d_feet import FEET


def main():
    here = os.path.dirname(os.path.abspath(__file__)); d = os.path.expanduser("~/skate/data")
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=f"{d}/joints3d_land100")
    ap.add_argument("--out", default=os.path.join(here, "..", "..", "dataset", "ours", "joints3d_land100.npz"))
    a = ap.parse_args()
    names, parts, done, offs, start, peak = [], [], [], [0], [], []
    for p in sorted(glob.glob(os.path.join(a.src, "*.npz"))):
        if p.endswith(".tmp.npz"): continue
        z = np.load(p); k = z["kp3d"][:, MHR_TO_COCO + FEET]
        ok = z["done"] & ~np.isnan(k[:, 0, 0])
        names.append(os.path.basename(p)[:-4]); parts.append(k.astype(np.float16)); done.append(ok)
        offs.append(offs[-1] + len(k)); start.append(int(z["start"])); peak.append(int(z["peak"]))
    D = np.concatenate(done); i = np.concatenate([np.arange(len(x)) for x in done])
    print(f"{len(names)} clips, {offs[-1]} frames. joints ready: 25 fps frames {D[i % 4 == 0].mean():.0%}, "
          f"50 fps frames {D[i % 4 == 2].mean():.0%}, 100 fps frames {D[i % 2 == 1].mean():.0%}")
    np.savez_compressed(a.out, kpts=np.concatenate(parts), done=D, offsets=np.array(offs, np.int64), names=np.array(names),
                        start=np.array(start), peak=np.array(peak))
    print(f"-> {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
