# DWPose (vendored)

Whole-body pose estimator and pose-map renderer used by `oiie/prepare` to build
subject folders.

## Source

- `__init__.py`, `onnxdet.py`, `onnxpose.py`, `util.py`, `wholebody.py`:
  byte-identical to the `dwpose/` folder of
  [UniAnimate-DiT](https://github.com/ali-vilab/UniAnimate-DiT) at commit
  `61d882c`. That folder derives from
  [DWPose](https://github.com/IDEA-Research/DWPose)
  (`ControlNet-v1-1-nightly/annotator/dwpose`, Apache-2.0, see `LICENSE`),
  which builds on ControlNet and OpenPose code.
- `pose_align.py`: `DWposeDetector`, `draw_pose` and the pose alignment of
  UniAnimate-DiT's `run_align_pose.py`. The file header lists the changes.

## Weights

`yolox_l.onnx` and `dw-ll_ucoco_384.onnx` from
[yzd-v/DWPose](https://huggingface.co/yzd-v/DWPose), placed in
`<weights>/dwpose/`:

| File | Size (bytes) | sha256 |
|---|---|---|
| `dw-ll_ucoco_384.onnx` | 134,399,116 | `724f4ff2439ed61afb86fb8a1951ec39c6220682803b4a8bd4f598cd913b1843` |
| `yolox_l.onnx` | 216,746,733 | `7860ae79de6c89a3c1eb72ae9a2756c0ccfbe04b7791bb5880afabd97855a411` |

`oiie/prepare` opens the ONNX sessions from that folder; the relative default
paths in `Wholebody.__init__` are not used.
