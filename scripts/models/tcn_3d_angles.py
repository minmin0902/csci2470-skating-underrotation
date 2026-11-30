"""Launch the frozen SAM3D angles configuration using the shared TCN+ code.

From the repository root: python scripts/models/tcn_3d_angles.py
This reproduces the configuration, not identical floating-point training runs.
Recorded results and saved predictions are in results/tcn_3d_angles/.
"""
import argparse
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preds', default='results/preds/tcn_plus_3d_angles.csv')
    p.add_argument('--out', default='results/tcn_3d_angles/rerun.json')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    args = ['--joints', 'joints3d_sam3db.npz', '--angles', '--seeds', '5',
            '--same_clips_as', 'joints_25fps_final.npz', 'joints3d_sam3db.npz',
            '--hidden', '64', '--levels', '6', '--drop', '0.2', '--lr', '0.001',
            '--bs', '64', '--epochs', '60', '--patience', '12',
            '--save_preds', a.preds, '--out', a.out]
    if a.dry_run:
        print('python scripts/models/tcn_plus.py ' + ' '.join(args))
        return
    import torch
    import tcn_plus
    torch.set_num_threads(a.threads)
    sys.argv = ['tcn_plus.py'] + args
    tcn_plus.main()


if __name__ == '__main__': main()
