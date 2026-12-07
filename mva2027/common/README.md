# Shared frozen features for the Mivia-IWDD-500 papers

Scripts (CPU, run with `python3 -I`):

- `extract_features.py`: metadata build and the DINOv2-S + SigLIP-B pass.
  - `--meta-only` writes `mivia_meta.json`.
  - Default run extracts for all splits. Use `--splits train --limit 3` for a smoke test.
  - Resumable: existing outputs are skipped, and writes go to `<file>.tmp` before `os.replace`.
- `extract_r2plus1d.py`: causal R(2+1)D-18 clip features. Run after the first pass.
- `mivia_meta.json`: derived metadata only, one entry per video (label, onset, event type,
  time of day, lighting, label-reported resolution/fps/duration, and OpenCV header probe
  fps/frame count/size). No frames.

Log files: `/home/user/runlogs/mva_feats.log` (pass 1), `/home/user/runlogs/mva_r2p1d.log` (R(2+1)D).

## Sampling

- Every video is decoded once with OpenCV (`grab()` on every frame, `retrieve()` on the sampled ones).
- Sampling is 2 fps from the OpenCV-reported fps. Native frame index is `round(k * fps / 2)`
  and the timestamp is `idx / fps` (seconds). Both are stored per sample.
- The same `idx` and `t` arrays are written by every pass, so they can be aligned directly.

## Outputs (one .npz per video, named `<video>.npz`, e.g. `vid0001.npz`)

`/home/user/mva_feats/dinov2_s/<split>/<video>.npz`
- `cls`: (N, 384) float32. DINOv2-S/14 CLS token, post final layernorm.
- `patches`: (N, 16, 16, 384) float16. Patch tokens from the full frame resized to 224x224
  with no crop. Patch (r, c) covers original pixels x in [c*W/16, (c+1)*W/16) and
  y in [r*H/16, (r+1)*H/16), where (W, H) = `orig_wh`. The mapping is a plain stretch.
- `t`: (N,) float64, seconds. `idx`: (N,) int64, native frame index.
- `orig_wh`: (2,) int32, original [W, H].

`/home/user/mva_feats/siglip_b/<split>/<video>.npz`
- `emb`: (N, 768) float32, L2-normalised SigLIP-B/16-224 image embedding.
  The view is the short side scaled to 224 (INTER_AREA), then a 224x224 centre crop.
  For a frame of size (W, H), the scale is s = 224 / min(W, H), the scaled size is
  (round(W s), round(H s)), and the crop offset is ((newW - 224) // 2, (newH - 224) // 2).
  SigLIP normalisation: mean = std = 0.5.
- `t`, `idx`: as above.

`/home/user/mva_feats/r2p1d/<split>/<video>.npz`
- `feat`: (N, 512) float32. R(2+1)D-18 pooled feature (`fc` replaced by identity),
  weights `R2Plus1D_18_Weights.KINETICS400_V1`.
- `t`, `idx`: as above.
- Causal clip for sample i: 16 native frames ending at native frame i, spaced
  `step = round(fps * 2 / 15)` frames apart (about 2 s span). Indices before frame 0 repeat
  frame 0. Frames are first downscaled to short side 180 (INTER_AREA), then the weights'
  transform is applied (resize 128x171, centre crop 112, Kinetics mean/std).

## Text embeddings

`extract_features.encode_text(prompts)` returns L2-normalised SigLIP text embeddings,
(N, 768) float32. Prompts are padded or truncated to 64 tokens, as SigLIP was trained.
Tokenizer: `tokenizer.json` from the SigLIP repo, loaded with `PreTrainedTokenizerFast`.

## Notes

- Raw videos are untrusted. They are only decoded with OpenCV and never executed.
- Outputs are not tracked in git. They live under `/home/user/mva_feats/`.
- Processor constants are taken from each model's `preprocessor_config.json`.
