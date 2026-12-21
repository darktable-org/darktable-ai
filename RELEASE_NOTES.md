We're pleased to announce a new release of the darktable AI models, 5.8.0!

The github release is here: [https://github.com/darktable-org/darktable-ai/releases/tag/release-5.8.0](https://github.com/darktable-org/darktable-ai/releases/tag/release-5.8.0).

These models are intended for darktable 5.8.0 and later.

## Models

### Neural restore

- **raw denoise okeinla** (`rawdenoise-okeinla`) – NAFNet raw-domain denoiser trained on RawNIND and the Okeinla dataset, a new set of paired noisy and base-ISO raws. Denoises and demosaics Bayer raws in one step, as an alternative to *raw denoise nind*. Bayer only: it has no variant for X-Trans and other non-Bayer sensors, so those need *raw denoise nind*. Drives the module's *raw denoise* task.

## Compatibility

- Darktable version: 5.8.0.
- All models are statically-shaped ONNX with tile sizes declared in the manifest. Tiles are sized for both CPU inference and the GPU execution providers supported by darktable (CUDA, ROCm/MIGraphX, DirectML, OpenVINO, CoreML).