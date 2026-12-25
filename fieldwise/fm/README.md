# Frozen TESSERA v2 Nano

[views.py](views.py) prepares per-pixel optical and radar time series for the forecast window.
[encode.py](encode.py) checks the checkpoint and calls the frozen student model.
[collect.encode](../collect/encode.py) writes the pixel maps for RPT and computes the field means for offset revision.

See [encoder inputs and weights](../../docs/FOUNDATION_MODELS.md) and the
[collection and encoding commands](../../README.md#build-your-own-region-from-earth-engine).
