"""Link data already present in the repository; never overwrite an existing file."""
from pathlib import Path
here=Path(__file__).resolve().parent
repo=here.parents[2]
for name in ('joints3d_sam3db.npz','joints_25fps_final.npz'):
    source=repo/'dataset/ours'/name
    if not source.is_file():raise SystemExit('Missing repository data: '+str(source))
    target=here/'project/dataset/ours'/name
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists() and not target.is_symlink():target.symlink_to(source)
    print(target,'->',target.resolve())
