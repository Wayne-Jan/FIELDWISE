# TESSERA v2 Nano in FieldWise v8.2

The same frozen encoder supplies both correction scales. For each field, the collector builds three views.
The first covers the calendar year before sowing. The others cover sowing through τ1 and sowing through the
current forecast cutoff. At τ1 the last two views share one encoding. Each field and window is encoded once.

## From observations to predictions

1. [CollectionData](../fieldwise/collect/reader.py) selects Sentinel-2 L2A and Sentinel-1 RTC acquisitions in
   the half-open window [start, end) that meet the 24 h and 48 h availability delays, respectively.
   An annual product covering future observations would invalidate an in-season forecast.
2. [Encoder inputs](../fieldwise/fm/views.py) include ten masked optical bands, VV and VH by orbit direction
   and the day of year. The radar transform follows the official student preprocessing on positive linear γ⁰
   values. A pixel without a usable optical observation keeps a missing embedding at its grid position.
3. [Encoding](../fieldwise/collect/encode.py) stores 128 features per mapped pixel in float16.
   RPT centers these embeddings within each field for pixel matching. Field means are computed separately
   from the uncentered rows with all coordinates finite, using float64 sums and float32 output.
4. The [stage-specific ridge model](../fieldwise/readout.py) combines seven forecast and offset features
   with the current field mean and its changes since the pre-season window and τ1. The change since τ1
   enters from τ2 onward. Each vector has one missingness flag. A field with no valid rows has a missing mean.
   The embedding block has 258 columns at τ1 and 387 thereafter.
5. Penalties are chosen by leave-one-year-out validation within the available history. The
   [revision rule](../fieldwise/decision.py) combines shrinkage and reweighting. Its mixing weight is
   selected again for each target year using eligible earlier evaluation years.

See [data collection](DATA_COLLECTION.md), [cache layout](INPUTS.md#10-field-mean-embeddings-for-the-readout)
and the [encoding command](../README.md#build-your-own-region-from-earth-engine).

## Versions and licences

The [encoding image](../Dockerfile.encode) downloads the official implementation and checkpoint at pinned revisions.

- [TESSERA v2 student code](https://github.com/ucam-eo/tessera/tree/e368539f7c4711e5f16fdd09801573830e34baf9/tessera_infer_v2/student), MIT.
- [Nano checkpoint](https://huggingface.co/geotessera/TESSERA-V-2.0-2B-N/tree/bd08c90bf56ca6a1e7609a395cd47115fa12f1d8/ckpt), CC0.
- SHA-256 of `student_nano.pt` is `bc9929e3643dfab2744c2ce14e7c14f698703a94e9562e4e0982f9d6540b0691`.

The precomputed tutorial inputs already include the required embeddings. You only need the encoding image
when preparing new observations.
