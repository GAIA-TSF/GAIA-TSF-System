# Data Processing (DPR) Sub-system

The **Data Processing** sub-system serves as the central refinement
engine of the architecture, responsible for transforming raw inputs
into standardized, analysis-ready information products. It encompasses
three primary functional areas: metadata management, data
preprocessing, and advanced data analysis. The sub-system ensures that
all ingested data—whether from satellite imagery or in-situ
sensors—are accurately described, geometrically and atmospherically
corrected, and derived into meaningful indicators before storage. By
implementing modular pipelines, the system allows for the flexible
application of specific processing chains, such as atmospheric
correction for Earth Observation data or harmonized formatting for
sensor logs, ensuring compatibility with the Spatial Data
Infrastructure (SDI) and downstream Machine Learning (MAP)
sub-systems.

![Data Processor Architecture](../../images/dpr_subsystem.png)

## Usage

Get list of preprocessing pipelines:

```py
from subsystems.dpr.preprocessing_pipelines import PreprocessingPipelines
print(PreprocessingPipelines().pipelines.keys())
```

Select preprocessing pipeline and get it's usage:

```py
print(PreprocessingPipelines().pipelines['sentinel2_cloudcover'].metadata)
```

### Sentinel-1 processing

Utilize the `Sentinel1Pipeline` from `PreprocessingPipelines` to automatically
process Sentinel-1 SLC BURST data to compute displacement maps. The example also
includes downloading Sentinel-1 SLC BURST data using the `DataAcquisitionGateway`
module.

See
[dpr_sentinel1_workflow.py](../../examples/dpr_sentinel1_workflow.py)
for complete Sentinel-1 workflow.

The results are stored in the `results` directory, which contains both
displacement and velocity data as well as environmental and risk
databases in CSV format.

The `dem_path` parameter defines the DEM to be used:

- NetCDF (`.nc`): WGS84 DEM used as is; if the file does not exist, the SRTM
  DEM is downloaded there.
- Other rasters (e.g. GeoTIFF): your own DEM in any CRS (e.g. UTM). The file
  must exist. It is converted to WGS84, resampled to `target_resolution`
  (metres, default 10) and stored as `dem_wgs84.tif` in `datadir`. Heights
  must be in metres above the geoid (not the ellipsoid), and the DEM must
  cover the whole AOI bounding box without gaps.

`Sentinel1Pipeline` uses a Dask Cluster for its computations. The
parameters for this Dask Cluster can be configured in the global
`config.yaml` file (`dask_parameters` section). These should be
increased when processing larger volumes of data.

### Sentinel-2 processing

Preprocessing pipelines:

- `Sentinel2SafeProcessor` performs the conversion of a Level2A Sentinel-2 SAFE product to a image data file.
- `Sentinel2CloudCoverPipeline` reads metadata JSON files, computes cloud cover and other land cover classes from the SCL band and write the percentages to the metadata file.

Data analytical pipelines:

- `Sentinel2WaterMaskingPipeline` generates water masks for Sentinel-2 scenes.

The code example below demonstrates downloading Sentinel-2 data using
the `DataAcquisitionGateway` and applying the preprocessing pipelines
`Sentinel2SafeProcessor` and `Sentinel2CloudCoverPipeline`. Finally, the
data analysis pipeline `Sentinel2WaterMaskingPipeline` is executed.

See
[dpr_sentinel2_workflow.py](../../examples/dpr_sentinel2_workflow.py)
for complete Sentinel-2 workflow.
# Sentinel-1 LOS and quality exports

Sentinel-1 processing writes these directories under its result directory:

| Directory | Contents | Units |
| --- | --- | --- |
| `los_cumulative` | `los_YYYYMMDD.tif`, displacement relative to the first epoch | mm |
| `los_incremental` | `los_YYYYMMDD.tif`, later minus preceding cumulative acquisition | mm |
| `velocity_interval` | `velocity_YYYYMMDD.tif`, signed increment divided by elapsed days | mm/day |
| `coherence` | `coherence_REF_REP.tif`, aligned pair coherence used by the solver | 1 |
| `valid_coverage` | `valid_coverage_REF_REP.tif`, valid phase and positive finite weight indicator | 0 or 1 |
| `pair_residuals` | `pair_residuals_REF_REP.tif`, observed pair LOS minus fitted pair LOS | mm |

Interval outputs omit the first epoch, preserve invalid endpoints as NoData,
and include `interval_start`, `interval_end`, and `interval_days` metadata.
Pair products describe the selected interferogram network, whose intervals
need not be consecutive acquisitions. Coverage is a geocoded validity
indicator; interpolation during geocoding can produce fractional edge values.
Coherence is dimensionless, and residuals retain their sign.

The existing `displacements`, `velocity`, and `quality` exports remain
available. Cumulative LOS is exported explicitly to `los_cumulative`; DPR
does not create a `los` directory.
Point DAG at the appropriate LOS directory explicitly when choosing inputs.
