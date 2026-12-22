# diffsynth (UniAnimate-DiT fork)

The `diffsynth` package used by the animator (`oiie/animator`). It is the DiffSynth-Studio
fork shipped with [UniAnimate-DiT](https://github.com/ali-vilab/UniAnimate-DiT)
(package version 1.1.2), which adds the pose-conditioned `WanUniAnimateVideoPipeline` and
`WanUniAnimateLongVideoPipeline` to DiffSynth-Studio. Put this folder on `PYTHONPATH`:

```bash
export PYTHONPATH="$PWD/third_party/diffsynth_unianimate:$PYTHONPATH"
```

## License

DiffSynth-Studio is released under the Apache License 2.0 (`LICENSE`, copied from
[modelscope/DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio)).
The UniAnimate-DiT repository has no separate license file.

## Provenance

The files match `diffsynth/` of UniAnimate-DiT at commit `61d882c` except for:

- Changes made during our research, kept because the released code runs with them:
  - `pipelines/wan_video.py`: `WanUniAnimateLongVideoPipeline` clamps `context_step` to at
    least 1. This changes nothing for videos of 41 frames or more.
  - `data/video.py`: `save_video` can also write the individual frames (`0001.jpg`, ...).
  - `models/model_manager.py`, `models/wan_video_dit.py`: extra log lines and comments.
- Changes made for this release:
  - Replaced leftover debugger calls in `models/lora.py` and `models/model_manager.py` with errors.
  - Removed every module the animator does not use: the model families other than Wan
    (Stable Diffusion, SDXL, SD3, FLUX, HunyuanDiT, HunyuanVideo, CogVideoX, SVD, OmniGen,
    StepVideo), their pipelines, prompters and tokenizer files, and the `controlnets`,
    `processors`, `extensions`, `trainers` and `distributed` packages.
  - Removed the imports and registry entries that pointed at those modules, in
    `__init__.py`, `pipelines/__init__.py`, `prompters/__init__.py`,
    `models/model_manager.py`, `models/lora.py` and `configs/model_config.py`. Each of these
    files starts with a one-line notice. The code paths used for Wan are unchanged.
