# Plan: hosted CyLinter with images kept in the browser

Goal: one shared server runs CyLinter's Python compute for colleagues. Each
user's OME-TIFF and segmentation mask stay on the user's own disk; the browser
reads them directly and never uploads them. Only the quantification table and
a few small derived arrays reach the server. Results must stay identical to
the local `cylinter-web` (checkpoints byte-equal, as in the regression rule).

Starting point: `master` (the browser interface in `cylinter/web/`). Today `cylinter/web/server.py` opens the TIFF
itself and serves 512 x 512 uint16 tiles (`session.tile`); it has one session,
binds to 127.0.0.1 and has no login.

## What moves where

| Data | Where it lives | Moves to server? | Size (P201) |
|---|---|---|---|
| Registration OME-TIFF | user's disk | never | 278 GB |
| Segmentation mask | user's disk | never | 17 GB |
| Quantification CSV (one key) | uploaded once | yes | 541 MB (~150 MB gzip) |
| markers.csv, config | uploaded | yes | KB |
| Image header (shape, pixel size, units, dtype, levels) | parsed in browser | yes, as JSON | bytes |
| Artifact detection input: pyramid level 2 of one channel | read in browser | yes, per channel detected | 14,050 x 15,538 uint16 = 437 MB raw, compressed less |
| Contrast sample: ~200k pixel values + thumbnail | read in browser | yes, or computed in browser | < 2 MB |
| Thumbnail crops (curateThumbnails) | cut in browser | yes | few MB |
| Checkpoints, report, embeddings | server | n/a | ~1.6 GB per run |

Test images are browser-friendly: BigTIFF, tiled 1024 x 1024, Adobe Deflate,
pyramids in SubIFDs (mask: int32, uncompressed, tiles 880 x 976).

## Phase 0: proof of concept (de-risk the reader) — 2–3 days

1. Choose the reader. Prefer Viv's OME-TIFF loader (`@vivjs/loaders`,
   `loadOmeTiff(File)`), which handles SubIFD pyramids, BigTIFF and Deflate on
   top of geotiff.js and reads a `File` with `slice()` (only the bytes of the
   tiles asked for). Fallback: geotiff.js alone plus our own SubIFD walk.
2. Keep the no-build-step rule: vendor one prebuilt ESM bundle into
   `static/vendor/` (built once with esbuild; note version and licence).
3. Prototype: open P201 from a file picker in Chrome and Firefox, render level
   0 and level 6 tiles of one channel, measure time to first tile and memory.
   Pass: first screen < 2 s, panning smooth, no whole-file reads.
4. Check pixel-exactness: a tile read in the browser equals
   `tifffile` / `single_channel_pyramid` for the same level and window
   (script in `tests/`, run with exemplar-001 and P201).

## Phase 1: image source abstraction in the browser — ~1 week

1. `static/imagesource.js`: one interface, two implementations:
   - `ServerSource` (today's `/api/tile/...`, keeps local mode working),
   - `LocalFileSource` (Viv/geotiff on a `File`), with a tile cache and the
     same output as the server: uint16, same `offset`/`factor` stretch for
     non-16-bit images (port `_to_uint16`).
2. Change `viewer.js` `fetchTile` and the `/api/layer` / `/api/image` callers
   to use the source. Layer metadata (levels, auto contrast from the smallest
   level's 1st/99.8th percentile) is computed in the browser for local files.
3. Outlines: seg outline files are optional anyway; for local mode, draw
   outlines from the mask tile in the browser (label boundaries), or skip.
4. Artifact layers are already server-side arrays (`artifact:` layers); keep
   serving those from the server — they are small (level-2 masks).
5. File picking: one picker per sample for image and mask (or a folder picker
   with `showDirectoryPicker` in Chromium for the MCMICRO layout). Remember
   handles in IndexedDB so a reload does not need re-picking (Chromium only;
   other browsers re-pick).
6. Match files to samples by name and check the OME-XML channel count against
   `markers.csv` before accepting.

## Phase 2: server without image files — ~1 week

1. Config flag `imagesInBrowser: true` (default false). With it,
   `input_check` / `get_filepath` do not require TIF, SEG or MASK.
2. Image header registry: the browser posts each sample's header
   (`POST /api/image-header/<sample>`: shape, levels, dtype, pixel size,
   units, channel count, file name, size and mtime as a fingerprint). Server
   stores it in `outDir/image_headers.json`. `utils.image_shape` and the
   scale/units part of `open_tiff` fall back to it when the file is absent.
   `image_shape` is what `shapes_contain`, `removed_cells`, artifact polygons
   and `selectROIs` need; nothing else reads pixels in the compute path.
3. Audit every pixel read (list from `grep get_filepath|single_channel_pyramid`):
   in the modules they are napari display code (intensityFilter, areaFilter,
   cycleCorrelation, pruneOutliers, metaQC, gating, clustering, setContrast,
   selectROIs). Confirm the web apply paths never reach them; where a module
   is run "itself" (metaQC, clustering, results), make sure its headless path
   skips image loading, with a test that runs it with no TIFF present.
4. Fingerprint check: if a later upload of a header differs from the saved
   one (different file), mark ROI/artifact/contrast choices out of date,
   using the existing `web_state.json` mechanism.

## Phase 3: the three pixel jobs — ~1.5 weeks

1. **setContrast**: port `contrast.pixels` / `contrast.thumbnail` to the
   browser (same level choice, same stride, same 200k sample, same sort), and
   send nothing but the chosen levels as today. Test: browser and Python give
   the same bytes for exemplar and P201.
2. **Artifact detection** (only if `autoArtifactDetection`): browser reads
   pyramid level `DOWNSCALE` (=2) of the chosen channel, compresses it
   (`CompressionStream('gzip')`) and uploads it in chunks with progress
   (`POST /api/artifact-level/<sample>/<channel>`), keyed by the image
   fingerprint so it is uploaded once. The server builds the `levels` list
   `regions.detect` expects (only level 2 is read) and runs the detector
   unchanged, so masks, seeds and polygons stay identical. Seed and tolerance
   edits already run on the server's copy. Size guard: warn above ~500 MB;
   later option: port the detector to the browser (not identical, so last).
3. **curateThumbnails**: cellcutter needs the TIFF and mask, so split it:
   - server picks the cells exactly as the module does and returns a job list
     (sample, CellID, centroid, channels, window size);
   - browser reads each window from image and mask and uploads the stack;
   - server writes the zarr in cellcutter's format (`<type>_<pop>_sample_
     <sample>_win<w>.zarr`, plus the `markers`/`CellID` attrs) and the module
     continues from "read multi-channel zarr". Needs care at image edges and
     with cellcutter's masking of neighbouring cells: write a test that
     compares our zarr with cellcutter's for exemplar-001 bit for bit before
     trusting it.

## Phase 4: hosting for colleagues — ~1–2 weeks

1. Sessions: one `Session` per project (user + run), each with its own
   `outDir` under a data root; a session manager loads them lazily and
   evicts idle ones (memory: ~2–5 GB per active P201-size session).
2. Long jobs (aggregateData, metaQC, clustering, results) in a worker pool
   with a per-server concurrency limit and a queue, so one user's HDBSCAN
   does not starve others. Status is already polled via `state()`.
3. Upload endpoint for the CSV (chunked, resumable, gzip accepted, size cap);
   write parquet on arrival so aggregateData reads it cheaply.
4. Auth: put the app behind an authenticating reverse proxy (Caddy or nginx
   with OAuth2 Proxy / Google or institutional SSO) and pass the user name in
   a header; the app only checks the header and that a project belongs to the
   user. HTTPS required (also needed for the File System Access API).
5. Replace `ThreadingHTTPServer` only if needed; for a handful of users it is
   fine behind the proxy. Add request size limits and CSRF protection for
   POSTs (same-origin check or token).
6. Downloads: let users fetch their report, checkpoints and final tables
   (zip) so nothing is trapped on the server.
7. Deployment: one VM (8 vCPU, 32–64 GB RAM, ~200 GB disk) runs a few
   concurrent P201-size projects. Backups of the data root, a cleanup policy
   for old projects.

## Data governance check (before Phase 4)

Quantification tables are derived from patient tissue; confirm with the data
owners/IRB that uploading them to the chosen server is allowed. Images never
leave the user's machine, which is the point of this design.

## Testing

- Unit: pixel-exact browser reads vs `tifffile` (headless Chromium via
  Playwright, run against exemplar-001); contrast sample equality; zarr
  thumbnail equality with cellcutter; `imagesInBrowser` runs of every module
  with no TIFF on disk.
- Regression: a full run in hybrid mode must give checkpoints identical to
  local `cylinter-web` and to the napari reference tree (existing harness).
- Manual: P201 end to end from a laptop over the network, measuring upload
  time and browser memory.

## Risks and open questions

- Browser support: `showDirectoryPicker` and remembered handles are
  Chromium-only; Firefox/Safari users re-pick files each visit.
- OME-TIFF variants: legacy pyramids (separate files or no SubIFDs), JPEG or
  LZW compression, float images. Phase 0 should test a couple of non-MCMICRO
  files from colleagues.
- Artifact level upload is the only big transfer; on slow links it may be
  better to port the detector to the browser and accept tiny differences,
  or keep artifact detection a local-only feature.
- cellcutter parity may be fiddly; fallback is to run curateThumbnails
  locally (`cylinter --module curateThumbnails`) and upload the zarrs.
- TMA (`dearray/`) layouts are untested in both modes.

## Rough total

About 5–7 weeks of focused work; Phase 0 decides whether the reader
approach holds before anything else is built. Phases 1–3 alone already give
a useful "local server, images in browser" mode; Phase 4 is what makes it
shareable.
