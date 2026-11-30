# Original FineFS data (not made by us)

Everything here comes straight from FineFS ([GitHub](https://github.com/yanliji/FineFS-dataset)). We did not change it.

| Folder | What | Where |
|---|---|---|
| `annotation/` | one JSON per program: element names, times, judges' marks (where our labels come from) | here (4 MB) |
| `skeleton/` | 3D joints estimated by FineFS (used in pilot 1) | [Google Drive](https://drive.google.com/file/d/1v-k0SxQs2LBYuICDaYie9HdEltpW9rYk/view) (829 MB) |
| `video_features/` | VST video features | [Google Drive](https://drive.google.com/file/d/1xfPPf4zhbEW3GConVb7DJKQflU5feQ1g/view) (848 MB) |
| `video/` | the 1,167 program videos (25 fps) | [百度网盘](https://pan.baidu.com/s/1ihV47FIgNhATm5g1XTcaNg), extract code `hri6` (~41 GB) |

Each big folder only has a README with its link. Download and unzip into that folder.

## Getting the full videos

FineFS is on [百度网盘](https://pan.baidu.com/s/1ihV47FIgNhATm5g1XTcaNg), extract code `hri6`. About 43 GB zipped (videos 41 GB).
You can just open the link and download it, but it's really big, so it's easier to download it straight to Oscar:

1. You need your own 百度网盘 account with SVIP, otherwise it's super slow.
2. Get [BaiduPCS-Go](https://github.com/qjfoidnh/BaiduPCS-Go/releases) (linux-amd64) and log in with your `BDUSS` cookie
   (browser → pan.baidu.com → DevTools → Application → Cookies → `BDUSS`). Never share this value.
   ```bash
   ./BaiduPCS-Go login -bduss=<YOUR_BDUSS>
   ./BaiduPCS-Go transfer https://pan.baidu.com/s/1ihV47FIgNhATm5g1XTcaNg hri6   # save to your own drive
   ./BaiduPCS-Go ls /                 # find the FineFS folder
   ./BaiduPCS-Go download /<FineFS folder> --saveto ~/scratch/FineFS
   ```
3. Unzip into `~/skate/FineFS/` (that's where the scripts look).
