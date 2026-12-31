# Swiss winter wheat tutorial data

## Yield observations, field grids and dates

**Noncommercial use only.** This example adapts the dataset by Gregor Perich, Mehmet Ozgur
Turkoglu, Lukas Valentin Graf et al. (2022), *Pixel-based yield mapping and prediction from
Sentinel-2 using spectral indices and neural networks: Dataset and code for the manuscript*,
[ETH Zurich, version 1.0](https://doi.org/10.3929/ethz-b-000581023).
The observations and adaptations of those data, including the harvest maps in the example
figures, are provided under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
Credit the authors, link to the source and licence, and identify changes when sharing.
The repository's MIT licence applies to the software.

FieldWise selects the 19 winter wheat field-seasons on one Swiss farm from 2017 to 2021.
The archive aligns measured yields in t/ha and public observations to a 10 m grid for each
field-season. Harvest pixel locations define the footprint. Sowing dates come from field
records. The last day in each field's weather file is a proxy for harvest. Forecast dates and
label availability are simulated. This is a retrospective exercise.

## Environmental inputs and embeddings

- Contains modified Copernicus Sentinel data (2015–2021). Sentinel-2 L2A reflectances
  and scene classifications were sampled at field pixels. Sentinel-1 RTC was processed
  by [Catalyst and hosted by Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/dataset/sentinel-1-rtc).
- Generated using Copernicus Climate Change Service information (2016–2021).
  Muñoz Sabater, J., [ERA5-Land hourly data from 1950 to present](https://doi.org/10.24381/cds.e2161bac),
  Copernicus Climate Change Service Climate Data Store. FieldWise extracts weather series
  and exposure summaries. Neither the European Commission nor ECMWF is responsible
  for any use of this information.
- Land surface temperature summaries use NASA LP DAAC [MOD11A1 v6.1](https://doi.org/10.5067/MODIS/MOD11A1.061).
  Terrain features use NASA JPL [SRTMGL1 v3](https://doi.org/10.5067/MEaSUREs/SRTM/SRTMGL1.003).
- Soil features use [ISRIC SoilGrids 2.0](https://isric.org/explore/soilgrids/),
  sampled and interpolated for this grid, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Frozen [TESSERA v2 Nano](https://github.com/ucam-eo/tessera) was used to encode Sentinel time
  series. The archive contains pixel embeddings and field means. It contains no encoder
  weights, trained yield predictors, fitted corrections or YieldSAT records.
