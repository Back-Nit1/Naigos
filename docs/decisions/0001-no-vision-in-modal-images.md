# 0001. No vision libraries in the Modal images

Status: accepted, 2026-11-29. Revisit when camera-input policy work starts (see below).

## Context

Commit `3e69b58` added OpenCV, MediaPipe and two apt packages to all three JAX
images: `image` in `naigos/rl/modal_train.py`, and `train_image` and `eval_image`
in `naigos/rl/modal_pipeline.py`. They were checked only as text and never built.

GitHub CI then failed on Ubuntu with `OSError: libEGL.so.1: cannot open shared
object file` when MediaPipe loaded its native library. Those images did not
install that library either.

## Decision

The Modal images do not install OpenCV, MediaPipe, or apt packages that exist
only for them. `test_no_modal_image_installs_the_vision_stack` in
`tests/test_modal_readiness.py` enforces the Python half.

This covers the Modal images only. `naigos/vision`, the `vision` extra and the CI
vision libraries stay.

## Reasons

"Measured" means it ran, "static" means it was read from code or package
contents, and "inferred" is a conclusion from those.

| Finding | Basis |
|---|---|
| Importing the training, checkpoint, theatre-bridge and pipeline worker/evaluation modules loads no `cv2`, `mediapipe` or `naigos.vision`. | Measured, locally and in all three images |
| Only `naigos/demo/live.py` imports vision outside its own package and tests, and it does so lazily. Tests forbid it in `naigos/env`, `naigos/rl` and `naigos/data`. | Static |
| `libmediapipe.so` in the 1.2.3 Linux wheel links `libEGL.so.1` and `libGLESv2.so.2`, and bundles neither. | Static (ELF headers) |
| `libgl1` and `libglib2.0-0` pull in neither library. Adding `libegl1` still leaves out `libgles2`. | Static (Debian bookworm and trixie package indexes) |
| MediaPipe pulls in `opencv-contrib-python`, the Qt build. It and `opencv-python-headless` both write into `cv2/`, so one overwrites the other. Choosing headless did not avoid Qt. | Static (wheel metadata and contents) |
| Vision adds 14 packages and changes no existing version, so it was not breaking JAX or NumPy. | Static (`uv pip compile`, 2026-11-29) |
| The images as `3e69b58` left them would have failed on first MediaPipe use, but training would not have hit it because nothing there uses MediaPipe. | Inferred; those images were never built |

After removal, all three dependency definitions were built on Modal and run on
CPU, with the project's Python and JSON source but without `data_cache/` and
`components/`. JAX and the modules above imported, a small JAX computation ran,
and neither `cv2` nor `mediapipe` was installed. GPU use and training were not
tested.

## Consequences

- Rescue vision cannot run on Modal until it is added back.
- Training and evaluation images are smaller and have fewer ways to break.
- Vision is tested only where the `vision` extra is installed.

## Considered instead

- **Keep vision and add `libegl1` and `libgles2`.** Commit `9b0e117` did this. It
  fixes the missing libraries, but keeps dependencies that nothing in the images
  uses, and leaves the `cv2` collision. It was never built.
- **Leave the images alone.** Rejected: they advertise a capability that fails
  on first use.

## When to revisit

Once the majority of the policy work is finished, start making a policy that
trains on camera input. That is the trigger for revisiting this decision. The
policy is not designed here, but that work will need to know:

- **System libraries.** Install `libegl1` and `libgles2` explicitly, both of
  them. `libgl1` and `libglib2.0-0` are needed too while the Qt OpenCV build is
  present.
- **OpenCV.** Two distributions collide in `cv2/`. Choose one and check which is
  actually imported.
- **Versions.** Pin them. The images use `>=` floors, so each rebuild can resolve
  differently. The findings above are for MediaPipe 1.2.3 and OpenCV 5.1.0.95.
- **Layering.** Tests currently forbid `naigos/rl` from importing
  `naigos.vision`. Decide how camera input reaches training before relaxing that.
- **Image source.** The camera currently draws synthetic images. Nothing trained
  on them has been shown to work on real ones.
- **Proof.** A text check is not enough. Build the image and create an `mp.Image`
  in it, because the failure is at native load rather than import.
