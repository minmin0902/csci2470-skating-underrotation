# Original FineFS data (not made by us)

Everything here comes straight from FineFS ([GitHub](https://github.com/yanliji/FineFS-dataset)). We did not change it.

- `annotation/` – one JSON per program (1,167): each element's name, time, and the judges' marks (`q`, `<`, `<<`, `*`).
  This is where our labels come from.

Too big for GitHub, so not here (see "Getting the data" in the main README):
- `video/` – the 1,167 program videos (25 fps, ~46 GB)
- `skeleton/` – 3D joints estimated by FineFS (used in pilot 1)
- `video_features/` – VST video features
