# Legacy presets

Kept for reference only (TASK.md Task 92). They come from earlier versions of cio_lio, or from rko_lio, and are not
maintained:

- `aitronik.yaml`: deskew off, settings from before Task 24;
- `leg_kilo.yaml`: written for rko_lio, with a key the node no longer knows (Task 91);
- `oxford_spires.yaml`: the rko_lio extrinsics only;
- `preprocess_test.yaml`: left over from Task 30.

The node refuses unknown or removed parameters, so these files may not start it as they are. For a new platform
start from [`../platform_template.yaml`](../platform_template.yaml): every parameter it does not set takes the
standard value, the C++ default.
