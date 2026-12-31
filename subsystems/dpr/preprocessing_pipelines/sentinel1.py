import os
import json
import shutil
import time
from pathlib import Path, PosixPath
from collections import defaultdict
from datetime import datetime, timezone

import dask
from dask.distributed import Client, futures_of, wait
from dask.diagnostics import ProgressBar
from pygmtsar import S1, Tiles, Stack
import numpy as np
import xarray as xr
import rioxarray  # noqa: F401
from shapely.geometry.polygon import Polygon
from shapely.geometry import MultiPolygon
import pandas as pd
import requests_cache
import openmeteo_requests
from timezonefinder import TimezoneFinder
from retry_requests import retry
from shapely.wkt import loads
from pyproj import Transformer
import rasterio
from rasterio.crs import CRS
from rasterio.warp import calculate_default_transform, reproject, Resampling
from osgeo import gdal, ogr
import math

from .base import PreprocessingBasePipeline
from .insar_diagnostics import InSARDiagnostics
from .insar_checkpoints import PairCheckpoints
from .weather_archive import WeatherStore
from lib.config import SettingsReader
from lib.exceptions import GaiaConfigError, GaiaDataError


class Sentinel1Pipeline(PreprocessingBasePipeline):
    # approximate length of one degree of latitude in metres
    METERS_PER_DEGREE = 111320

    metadata = {
        'title': 'Sentinel-1',
        'abstract': 'Anomaly detection for slope stability: preprocess Sentinel-1 data',
        'params': {
            'datadir': {
                'dtype': PosixPath,
                'description': 'Path to the directory with Sentinel-1 SLC BURST data',
            },
            'aoi': {
                'dtype': Polygon,
                'description': 'POLYGON wkt string or Shapely Polygon, coordinates must be in WGS84 (EPSG:4326)',
            },
            'dem_path': {
                'dtype': PosixPath,
                'description': 'Path to the DEM file. NetCDF (.nc): WGS84 DEM used as is, SRTM is downloaded '
                'there if the file does not exist. Other rasters (e.g. GeoTIFF): existing DEM in any CRS, '
                'heights in metres above the geoid, must fully cover the AOI bounding box',
            },
            'landmask_path': {
                'dtype': PosixPath,
                'description': 'Path where the landmask file will be downloaded and later used',
            },
            'basedays': {
                'dtype': list,
                'default': [36, 48, 60, 80],
                'description': 'Possible values for maximum temporal baseline (days)',
            },
            'basemeters': {
                'dtype': list,
                'default': [80, 100, 120, 150, 180],
                'description': 'Possible values for maximum perpendicular baseline (m)',
            },
            'max_bridge_meters': {
                'dtype': float,
                'default': 400.0,
                'description': 'Maximum perpendicular baseline (m) of a pair added to connect a disconnected SBAS network',
            },
            'max_dropped_dates_fraction': {
                'dtype': float,
                'default': 0.1,
                'description': 'Maximum fraction of dates that may be dropped when the SBAS network cannot be bridged',
            },
            'workdir': {
                'dtype': PosixPath,
                'description': "Path to the directory where computed data will be stored (cannot be the same as 'datadir')",
            },
            'result_dir': {
                'dtype': PosixPath,
                'description': 'Path to the directory where final results will be stored',
            },
            'retain_pair_checkpoints': {
                'dtype': bool,
                'default': True,
                'description': 'Retain lossless per-pair NetCDF inputs, unwrapped phase and SNAPHU labels',
            },
            'processing_start': {
                'dtype': str,
                'default': '',
                'description': 'Inclusive acquisition date in UTC',
            },
            'processing_end': {
                'dtype': str,
                'default': '',
                'description': 'Inclusive acquisition date in UTC',
            },
            'insar_only': {
                'dtype': bool,
                'default': False,
                'description': 'Export InSAR results without environmental and risk processing',
            },
            'diagnostics': {
                'dtype': bool,
                'default': True,
                'description': 'Save per-run JSON/CSV statistics, SBAS graph and intermediate PNG diagnostics',
            },
            'reference_stable_area': {
                'dtype': PosixPath,
                'required': False,
                'description': 'Optional stable-ground polygon file (e.g. GPKG) in EPSG:4326; '
                'all features are merged and must lie inside the processing AOI',
            },
            'reference_min_pixels': {
                'dtype': int,
                'default': 10,
                'description': 'Minimum coherent reference pixels per pair used for the offset',
            },
            'reference_min_coherent_fraction': {
                'dtype': float,
                'default': 0.3,
                'description': 'Minimum fraction of reference pixels above the unwrapping coherence threshold',
            },
            'reference_min_coherence': {
                'dtype': float,
                'default': 0.35,
                'description': 'Minimum median coherence of the reference pixels used for the offset',
            },
            'excluded_dates': {
                'dtype': list,
                'default': [],
                'description': 'Acquisition dates to exclude from processing (YYYY-MM-DD)',
            },
            'reference': {
                'dtype': PosixPath,
                'required': False,
                'description': 'Path to the reference GPKG file',
            },
            'crs': {
                'dtype': int,
                'required': False,
                'description': 'Target CRS of the output raster files',
            },
            'target_resolution': {
                'dtype': float,
                'default': 10.0,
                'description': 'Pixel size (m) to which a project DEM is resampled',
            },
        },
    }

    def _configure(self):
        self._checkpoints = None
        self._diagnostics = None
        self.client = None
        self.sbas = None
        self.baseline_pairs = None
        self.corr = None
        self.corr_unwrap = None
        self.intf = None
        self.unwrap = None
        self.detrend = None
        self.disp_ll = None
        self.vel_ll = None
        self.rmse = None
        self.quality_ll = {}
        self._reference_geometry = None
        self.risk_map = None
        self.failure_flag = None

    def _load_reference_area(self, path, aoi=None):
        """Read a stable-reference polygon file and return one geometry in EPSG:4326.

        All features are merged (MultiPolygon for disjoint areas). The file must
        be in EPSG:4326 (no reprojection is done) and lie inside the processing AOI.
        """
        import geopandas as gpd

        path = Path(path)
        if not path.is_file():
            raise GaiaConfigError(
                f'Stable reference file not found: {path}', self.logger
            )
        reference = gpd.read_file(path)
        if reference.empty:
            raise GaiaConfigError(f'Stable reference {path}: no features.', self.logger)
        if reference.crs is None or reference.crs.to_epsg() != 4326:
            raise GaiaConfigError(
                f'Stable reference {path}: CRS must be EPSG:4326 '
                f'(found {reference.crs.to_string() if reference.crs else "none"}).',
                self.logger,
            )
        geometry = reference.geometry
        if (
            geometry.isna().any()
            or geometry.is_empty.any()
            or not geometry.is_valid.all()
            or not geometry.geom_type.isin(['Polygon', 'MultiPolygon']).all()
        ):
            raise GaiaConfigError(
                f'Stable reference {path}: only valid nonempty polygons are allowed.',
                self.logger,
            )
        polygon = geometry.union_all()
        if not isinstance(polygon, (Polygon, MultiPolygon)) or not polygon.is_valid:
            raise GaiaConfigError(
                f'Stable reference {path}: merged polygons are not a valid (Multi)Polygon.',
                self.logger,
            )
        if aoi is not None and not aoi.covers(polygon):
            raise GaiaConfigError(
                f'Stable reference {path}: polygons must lie inside the processing AOI.',
                self.logger,
            )
        self.logger.info(f'Stable reference area: {path} ({len(reference)} feature(s))')
        return polygon

    def close(self):
        if self.client:
            self.client.close()
            self.client = None

    def _download_orbits(self, datadir):
        """Download precise orbit files for Sentinel-1 BURST data.

        :param Path datadir: Path to the directory with Sentinel-1 SLC BURST data.
        :return: None.
        """
        if not any(datadir.glob('*.SAFE/')):
            raise GaiaDataError(
                f"No '.SAFE' directories found in {datadir}.", self.logger
            )
        self.logger.info('Downloading precise orbit files.')
        s1 = self._scan_original_slcs(
            datadir,
            self._config.get('processing_start', ''),
            self._config.get('processing_end', ''),
            logger=self.logger,
        )
        S1.download_orbits(datadir, s1)

    def _backup_outdated(self, path, aoi):
        """Move aside an existing DEM or landmask which does not cover the AOI.

        :param Path path: Path to NetCDF file (WGS84).
        :param str | BaseGeometry aoi: WKT string or Shapely Polygon representing the area of interest.
        :return: None
        """
        if not path.exists():
            return
        west, south, east, north = (loads(aoi) if isinstance(aoi, str) else aoi).bounds
        with rasterio.open(path) as src:
            left, bottom, right, top = src.bounds
            dx, dy = src.res
        # downloaded files are cropped to the AOI: up to one pixel may be missing
        if (
            left > west + dx
            or right < east - dx
            or bottom > south + dy
            or top < north - dy
        ):
            backup = path.with_name(f'{path.name}.{datetime.now():%Y%m%dT%H%M%S}.bak')
            path.rename(backup)
            self.logger.warning(f'{path} does not cover the AOI, moved to {backup}')

    def _download_dem(self, aoi, output_dem):
        """Download DEM.

        :param str | BaseGeometry aoi: WKT string or Shapely Polygon representing the area of interest.
        :param Path output_dem: Path to output DEM file.
        :return: None
        """
        self._backup_outdated(output_dem, aoi)
        if output_dem.exists():
            self.logger.info(f'Reusing existing DEM file: {output_dem}')
        else:
            self.logger.info(f'Downloading SRTM DEM for AOI to {output_dem}')
        # inconsistent tile shapes detected with GLO -> switching to SRTM
        Tiles().download_dem(aoi, filename=output_dem, provider='SRTM', skip_exist=True)

    def _prepare_dem(self, aoi, source, output_dem, resolution):
        """Convert a project DEM to the WGS84 lon/lat grid required by PyGMTSAR.

        PyGMTSAR neither reprojects the DEM nor masks its nodata values. The DEM
        is cropped to the AOI bounding box, as the downloaded SRTM DEM is. Heights
        must be above the geoid: PyGMTSAR adds the EGM96 geoid when loading.

        :param str | BaseGeometry aoi: WKT string or Shapely Polygon representing the area of interest.
        :param Path source: Path to the project DEM in any CRS.
        :param Path output_dem: Path to output GeoTIFF file (EPSG:4326).
        :param float resolution: Approximate output pixel size in metres.
        :return: Path to output DEM file.
        :rtype: Path
        """
        source, output_dem = Path(source), Path(output_dem)
        if not resolution > 0:
            raise GaiaConfigError(
                f'target_resolution must be positive (got {resolution}).', self.logger
            )
        if not source.is_file():
            raise GaiaConfigError(f'DEM file not found: {source}', self.logger)
        west, south, east, north = (loads(aoi) if isinstance(aoi, str) else aoi).bounds
        dlat = resolution / self.METERS_PER_DEGREE
        dlon = dlat / math.cos(math.radians((south + north) / 2))
        width = math.ceil((east - west) / dlon)
        height = math.ceil((north - south) / dlat)
        transform = rasterio.transform.from_bounds(
            west, south, east, north, width, height
        )
        dem = np.full((height, width), np.nan, dtype='float32')

        with rasterio.open(source) as src:
            if src.crs is None:
                raise GaiaConfigError(f'DEM {source}: CRS is not defined.', self.logger)
            self.logger.info(
                f'Project DEM: {source} (CRS: {src.crs.to_string()}, '
                f'pixel size: {src.res[0]:g} x {src.res[1]:g}, nodata: {src.nodata})'
            )
            src_transform, _, _ = calculate_default_transform(
                src.crs, 'EPSG:4326', src.width, src.height, *src.bounds
            )
            # average all the source pixels when downsampling
            finer = abs(src_transform.e) < dlat
            reproject(
                source=rasterio.band(src, 1),
                destination=dem,
                src_nodata=src.nodata,
                dst_transform=transform,
                dst_crs='EPSG:4326',
                dst_nodata=np.nan,
                resampling=Resampling.average if finer else Resampling.bilinear,
            )

        missing = float(np.isnan(dem).mean())
        if missing > 0:
            raise GaiaConfigError(
                f'DEM {source}: {missing:.1%} of the AOI bounding box is not covered '
                'or has nodata values.',
                self.logger,
            )

        output_dem.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(
            output_dem,
            'w',
            driver='GTiff',
            dtype='float32',
            count=1,
            width=width,
            height=height,
            crs='EPSG:4326',
            transform=transform,
            nodata=np.nan,
            compress='deflate',
        ) as dst:
            dst.write(dem, 1)
        self.logger.info(
            f'Project DEM converted to WGS84: {output_dem} (~{resolution:g} m, '
            f'heights {dem.min():.1f} to {dem.max():.1f} m)'
        )
        return output_dem

    def _download_landmask(self, aoi, output_landmask):
        """Download landmask.

        :param str | BaseGeometry aoi: WKT string or Shapely Polygon representing the area of interest.
        :param Path output_landmask: Path to output landmask file.
        :return: None
        """
        self._backup_outdated(output_landmask, aoi)
        self.logger.info('Downloading landmask for AOI.')
        Tiles().download_landmask(
            aoi, filename=output_landmask, skip_exist=True
        ).fillna(0)

    def _run_dask_cluster(self, **kwargs):
        """Run Dask Cluster Client for computation.

        :return: None
        """
        if not hasattr(self, 'client'):
            self._configure()
        if self.client is None:
            self.client = Client(**kwargs)

    def _local_threads(self):
        """Dask config context running computations on a local thread pool.

        PyGMTSAR's stack-wide operations (unwrap_snaphu, ra2ll,
        compute_trans_inv) build one
        delayed task per slice whose closure holds the whole input stack; on
        dask.distributed every task pickles it and re-submits nested graphs,
        stalling the worker for thousands of slices. Inputs must already be in
        memory. The pool is sized to the cluster's total threads
        (n_workers * threads_per_worker), which sit idle meanwhile.

        :return: dask.config.set context manager
        """
        client = getattr(self, 'client', None)
        n_threads = (
            sum(client.nthreads().values()) if client is not None else os.cpu_count()
        )
        self.logger.debug(f'Running on local thread pool ({n_threads} threads).')
        return dask.config.set(scheduler='threads', num_workers=n_threads)

    def _ra2ll(self, data):
        """Geocode radar-coordinate data to an in-memory lat/lon grid.

        :param xarray.DataArray data: Data in radar coordinates.
        :return: xarray.DataArray in geographic coordinates
        """
        data = data.compute()
        with self._local_threads():
            return self.sbas.ra2ll(data).compute()

    def _stack_scenes(self, datadir, workdir):
        """Stack Sentinel-1 scenes together.

        :param Path datadir: Directory path with downloaded Sentinel-1 BURST data.
        :param Path workdir: Directory path where future computed data will be stored (cannot be the same as datadir).
        :return: None
        """
        if datadir == workdir:
            raise GaiaDataError(
                f'Safety Triggered: datadir and workdir are the same location ({datadir}). '
                'Aborting to prevent accidental data deletion.',
                self.logger,
            )
        if workdir in datadir.parents:
            raise GaiaDataError(
                f'Safety Triggered: workdir ({workdir}) is a parent of datadir ({datadir}). '
                'Aborting to prevent accidental data deletion.',
                self.logger,
            )

        # Reset generated files before the recursive scan: workdir may be
        # inside datadir, and stale reframed scenes would become input scenes.
        self.sbas = Stack(workdir, drop_if_exists=True)
        # only original .SAFE scenes: generated burst files under datadir (e.g. other
        # epochs' workdirs) share basenames with the sources and would shadow them
        s1 = self._scan_original_slcs(
            datadir,
            self._config.get('processing_start', ''),
            self._config.get('processing_end', ''),
            logger=self.logger,
        )
        s1 = self._filter_processing_dates(self._filter_excluded_dates(s1))
        s1 = self._filter_incomplete_dates(s1)
        self.logger.info('Stacking Sentinel-1 BURST data together.')
        self.sbas = self.sbas.set_scenes(s1)

    @staticmethod
    def _safe_acquisition_date(safe):
        """Return the UTC acquisition date (YYYYMMDD) from a SAFE name, or None."""
        # S1A_IW_SLC__1SDV_20260304T063532_20260304T063535_063474_07F990_26C4.SAFE
        parts = Path(safe).name.split('_')
        stamp = parts[5][:8] if len(parts) > 5 else ''
        return stamp if len(stamp) == 8 and stamp.isdigit() else None

    @staticmethod
    def _safe_subswaths(safe):
        """Return the IW subswath numbers present in a SAFE measurement folder."""
        return {
            int(part[2])
            for tiff in (Path(safe) / 'measurement').glob('*.tiff')
            for part in tiff.name.split('-')
            if len(part) == 3 and part.startswith('iw') and part[2] in '123'
        }

    @staticmethod
    def _scan_original_slcs(
        datadir, processing_start='', processing_end='', logger=None
    ):
        """Exclude generated basename collisions before PyGMTSAR builds its index.

        Only SAFEs inside the inclusive processing window are scanned: datadir is
        shared by epochs, which may come from different tracks/subswaths, and
        PyGMTSAR rejects the whole directory when subswaths are not sequential.
        """
        from tempfile import TemporaryDirectory

        root = Path(datadir).resolve()
        safes = sorted(path for path in root.rglob('*.SAFE') if path.is_dir())
        if not safes:
            raise GaiaDataError(
                f'No original .SAFE directories found in {root}', logger
            )
        start = (
            pd.Timestamp(processing_start).strftime('%Y%m%d')
            if processing_start
            else None
        )
        end = (
            pd.Timestamp(processing_end).strftime('%Y%m%d') if processing_end else None
        )
        if start or end:

            def inside(safe):
                stamp = Sentinel1Pipeline._safe_acquisition_date(safe)
                if stamp is None:
                    # unknown naming: keep it, dates are filtered again after scanning
                    return True
                return (start is None or stamp >= start) and (
                    end is None or stamp <= end
                )

            safes = [safe for safe in safes if inside(safe)]
            if not safes:
                raise GaiaDataError(
                    f'No original .SAFE directories found in {root} between '
                    f'{processing_start or "-"} and {processing_end or "-"}',
                    logger,
                )
        if len(safes) < 2:
            raise GaiaDataError(
                f'At least two Sentinel-1 scenes are required for InSAR processing, '
                f'found {len(safes)} in {root} between '
                f'{processing_start or "-"} and {processing_end or "-"}: '
                f'{", ".join(safe.name for safe in safes)}',
                logger,
            )
        by_subswath = defaultdict(list)
        for safe in safes:
            stamp = Sentinel1Pipeline._safe_acquisition_date(safe) or '?'
            for number in Sentinel1Pipeline._safe_subswaths(safe):
                by_subswath[number].append(stamp)
        if ''.join(map(str, sorted(by_subswath))) not in (
            '',
            '1',
            '2',
            '3',
            '12',
            '23',
            '123',
        ):
            summary = '; '.join(
                f'IW{number}: {len(stamps)} SAFEs ({min(stamps)}..{max(stamps)})'
                for number, stamps in sorted(by_subswath.items())
            )
            raise GaiaDataError(
                f'Non-adjacent Sentinel-1 subswaths in {root} for the processing '
                f'window: {summary}. The scenes likely come from different tracks; '
                "set sentinel1.path_number and remove the other track's SAFEs.",
                logger,
            )
        # scan_slc recursively indexes by basename; filtering its output is too
        # late when generated workdir files have overwritten source entries.
        with TemporaryDirectory(prefix='gaia-s1-scan-') as directory:
            view = Path(directory)
            for index, source in enumerate(safes):
                parent = view / str(index)
                parent.mkdir()
                (parent / source.name).symlink_to(source, target_is_directory=True)
            orbit_dir = view / 'orbits'
            orbit_dir.mkdir()
            for index, orbit in enumerate(sorted(root.rglob('*.EOF'))):
                parent = orbit_dir / str(index)
                parent.mkdir()
                (parent / orbit.name).symlink_to(orbit.resolve())
            try:
                scenes = S1.scan_slc(view)
            except ValueError as e:
                raise GaiaDataError(
                    f'Unable to scan Sentinel-1 scenes in {root} between '
                    f'{processing_start or "-"} and {processing_end or "-"}: {e}',
                    logger,
                ) from e
            for column in (
                'datapath',
                'metapath',
                'noisepath',
                'calibpath',
                'orbitpath',
            ):
                if column in scenes:
                    scenes[column] = scenes[column].map(
                        lambda path: str(Path(path).resolve())
                        if isinstance(path, (str, Path))
                        else path
                    )
            return scenes.drop_duplicates(subset=['datapath', 'metapath'])

    def _filter_processing_dates(self, scenes):
        """Filter original acquisitions before selecting a reference or constructing pairs."""
        start = self._config.get('processing_start', '')
        end = self._config.get('processing_end', '')
        start = pd.to_datetime(start, utc=True).normalize() if start else None
        end = pd.to_datetime(end, utc=True).normalize() if end else None
        if (start is not None and pd.isna(start)) or (end is not None and pd.isna(end)):
            raise GaiaConfigError(
                'Processing bounds must be valid UTC dates.', self.logger
            )
        if start is not None and end is not None and start > end:
            raise GaiaConfigError(
                'processing_start must not be after processing_end', self.logger
            )
        dates = pd.to_datetime(scenes.index, utc=True).normalize()
        keep = np.ones(len(scenes), dtype=bool)
        if start is not None:
            keep &= dates >= start
        if end is not None:
            keep &= dates <= end
        filtered = scenes.loc[keep].sort_index().copy()
        selected = (
            pd.to_datetime(filtered.index, utc=True).normalize().unique().sort_values()
        )
        if len(selected) < 2:
            raise GaiaDataError(
                'At least two acquisition dates are required within the processing period.',
                self.logger,
            )
        self.logger.info(
            f'Processing {len(selected)} acquisition dates: {selected[0]} to {selected[-1]}'
        )
        if self._diagnostics is not None:
            self._diagnostics.table(
                'selected_acquisitions', pd.DataFrame({'date': selected})
            )
        return filtered

    def _filter_excluded_dates(self, scenes):
        """Exclude all scenes on configured calendar dates, preserving source files."""
        excluded = pd.to_datetime(
            self._config.get('excluded_dates', []), errors='raise'
        ).normalize()
        if excluded.isna().any():
            raise GaiaConfigError(
                'excluded_dates contains an empty or invalid date', self.logger
            )
        mask = pd.to_datetime(scenes.index).normalize().isin(excluded)
        if mask.any():
            removed = sorted(
                set(pd.to_datetime(scenes.index[mask]).strftime('%Y-%m-%d'))
            )
            self.logger.info(f'Excluding {int(mask.sum())} scenes on dates: {removed}')
        filtered = scenes.loc[~mask].copy()
        if filtered.empty:
            raise GaiaDataError(
                'No Sentinel-1 scenes remain after applying excluded_dates',
                self.logger,
            )
        return filtered

    def _filter_incomplete_dates(self, scenes):
        """Exclude dates with fewer bursts per subswath than the most complete date.

        A date missing a burst only partially covers an AOI spanning a burst
        boundary, which leaves too few tie points for alignment (fitoffset).
        """
        dates = pd.to_datetime(scenes.index).normalize()
        # bursts are identified by start time; generated duplicates share it
        burst = scenes['datetime'] if 'datetime' in scenes else scenes['datapath']
        subswath = scenes['subswath'].to_numpy() if 'subswath' in scenes else 0
        counts = (
            pd.DataFrame(
                {
                    'date': dates.to_numpy(),
                    'subswath': subswath,
                    'burst': burst.to_numpy(),
                }
            )
            .groupby(['date', 'subswath'])['burst']
            .nunique()
            .unstack(fill_value=0)
        )
        expected = counts.max()
        incomplete = counts.index[(counts < expected).any(axis=1)]
        if len(incomplete):
            removed = [date.strftime('%Y-%m-%d') for date in incomplete]
            self.logger.warning(
                f'Excluding {len(removed)} dates with incomplete burst coverage '
                f'(expected bursts per subswath: {expected.to_dict()}): {removed}'
            )
        filtered = scenes.loc[~dates.isin(incomplete)].copy()
        if len(filtered.index.unique()) < 2:
            raise GaiaDataError(
                'At least two acquisition dates with complete burst coverage are required.',
                self.logger,
            )
        return filtered

    def _reframe_scenes(self, aoi):
        """Reframe stacked Sentinel-1 data to smaller area of interest and stitch them together.

        :param str | BaseGeometry aoi: WKT string or Shapely Polygon representing the area of interest.
        :return: None
        """
        self.logger.info('Reframing Sentinel-1 data.')
        self.sbas.compute_reframe(aoi)

    def _load_dem_and_landmask(self, aoi, dem, landmask):
        """Load DEM and landmask to stacked and reframed Sentinel-1 data.

        :param str | BaseGeometry aoi: WKT string or Shapely Polygon representing the area of interest.
        :param Path dem: Path to DEM file.
        :param Path landmask: Path to landmask file.
        :return: None
        """
        self.logger.info('Loading DEM and landmask to reframed Sentinel-1 data.')
        self.logger.info(f'DEM file to be used: {dem}')
        self.sbas.load_dem(str(dem), aoi)
        self.sbas.load_landmask(str(landmask))

    def _align_images(self):
        """Align Sentinel-1 images.

        :return: None
        """
        self.logger.info('Aligning Sentinel-1 data.')
        self.sbas.compute_align()

    def _geocoding_transform(self, coarsen=10.0):
        """Geocode Sentinel-1 images.

        :param float coarsen: Downsampling factor used to control the output pixel size.
                              A higher value results in faster processing and smaller files but lower spatial detail. Defaults to 10.
        :return: None
        """
        self.logger.info('Geocoding Sentinel-1 data.')
        # compute_trans_inv runs a nested .compute() of the 'trans' grid inside
        # every block task; on dask.distributed those nested graphs deadlock the
        # worker (see _local_threads). The transform grids are small.
        with self._local_threads():
            self.sbas.compute_geocode(coarsen=coarsen)

    def _find_optimal_network(self, basedays, basemeters):
        """Analyzes all possible scene combinations to find the optimal fully connected SBAS network.

        :param tuple basedays: Possible values for maximum temporal baseline (days).
        :param tuple basemeters: Possible values for maximum perpendicular baseline (m).
        :return: None
        """
        stack_df = self.sbas.to_dataframe()
        all_dates = list(stack_df.index.astype(str))
        results = []

        self.logger.info('Finding optimal SBAS network.')
        n_candidates = len(basedays) * len(basemeters)
        started = time.time()
        for days in basedays:
            for meters in basemeters:
                # Build candidate pairs
                pairs_df = (
                    self.sbas.sbas_pairs(days=days, meters=meters)
                    if hasattr(self.sbas, 'sbas_pairs')
                    else self.sbas.baseline_pairs(days=days, meters=meters)
                )

                results.append(
                    {
                        'days': days,
                        'meters': meters,
                        'n_pairs': len(pairs_df),
                        'n_comp': len(self._network_components(all_dates, pairs_df)),
                        'df': pairs_df,
                    }
                )
                self.logger.debug(
                    f'SBAS network candidate {len(results)}/{n_candidates}: '
                    f'{days} d / {meters} m -> {results[-1]["n_pairs"]} pairs, '
                    f'{results[-1]["n_comp"]} component(s) '
                    f'({time.time() - started:.0f} s elapsed)'
                )

        candidates = [{k: v for k, v in r.items() if k != 'df'} for r in results]
        valid = [r for r in results if r['n_comp'] == 1]
        if valid:
            best_config = min(
                valid, key=lambda x: (x['n_pairs'], x['days'], x['meters'])
            )
            self.baseline_pairs = best_config['df']
            repair = None
        else:
            # Repair the least fragmented candidate instead of loosening the
            # thresholds for the whole network because of a few outlier dates.
            best_config = min(
                results,
                key=lambda x: (x['n_comp'], x['n_pairs'], x['days'], x['meters']),
            )
            all_pairs = (
                self.sbas.sbas_pairs()
                if hasattr(self.sbas, 'sbas_pairs')
                else self.sbas.baseline_pairs(days=None)
            )
            try:
                self.baseline_pairs, repair = self._repair_network(
                    all_dates,
                    best_config['df'],
                    all_pairs,
                    max(basedays),
                    max(basemeters),
                    float(self._config.get('max_bridge_meters', 400.0)),
                    float(self._config.get('max_dropped_dates_fraction', 0.1)),
                    logger=self.logger,
                )
            except GaiaDataError:
                if self._diagnostics is not None:
                    self._diagnostics.network(None, candidates)
                raise
            repair.update(days=best_config['days'], meters=best_config['meters'])
            if repair['bridges']:
                self.logger.warning(
                    f'SBAS network disconnected at all thresholds; added {len(repair["bridges"])} bridge '
                    f'pairs to the {best_config["days"]} d / {best_config["meters"]} m network: {repair["bridges"]}'
                )
            if repair['dropped_dates']:
                self.logger.warning(
                    f'Dropped {len(repair["dropped_dates"])} dates not connectable within '
                    f'{self._config.get("max_bridge_meters", 400.0)} m: {repair["dropped_dates"]}'
                )

        if self._checkpoints is not None:
            if repair is not None:
                self._checkpoints.manifest['network_repair'] = repair
            self._checkpoints.network(self.baseline_pairs, candidates)
        if self._diagnostics is not None:
            if repair is not None:
                self._diagnostics.summary['network_repair'] = repair
            self._diagnostics.network(self.baseline_pairs, candidates)

    @staticmethod
    def _network_components(dates, pairs):
        """Return connected components (sets of normalized dates) of the pair graph."""
        nodes = pd.to_datetime(pd.Index(dates)).normalize()
        adj = defaultdict(set)
        for a, b in zip(
            pd.to_datetime(pairs['ref']).dt.normalize(),
            pd.to_datetime(pairs['rep']).dt.normalize(),
        ):
            adj[a].add(b)
            adj[b].add(a)
        seen, components = set(), []
        for node in nodes:
            if node in seen:
                continue
            component, stack = set(), [node]
            while stack:
                curr = stack.pop()
                if curr not in component:
                    component.add(curr)
                    stack.extend(adj[curr] - component)
            seen |= component
            components.append(component)
        return components

    @classmethod
    def _repair_network(
        cls,
        dates,
        pairs,
        all_pairs,
        max_days,
        max_meters,
        max_bridge_meters,
        max_dropped_fraction,
        logger=None,
    ):
        """Connect a fragmented SBAS network by adding the cheapest bridging pairs.

        Components are joined greedily (Kruskal) by the cheapest pair between them, where the cost
        is the temporal and perpendicular baseline normalised by the largest thresholds. Components
        that cannot be bridged within max_bridge_meters are dropped, keeping the largest one.

        :return: (pairs, report) with bridges and dropped dates listed in the report.
        """
        components = cls._network_components(dates, pairs)
        owner = {
            date: i for i, component in enumerate(components) for date in component
        }
        candidates = all_pairs.assign(
            _ref=pd.to_datetime(all_pairs['ref']).dt.normalize(),
            _rep=pd.to_datetime(all_pairs['rep']).dt.normalize(),
        )
        candidates = candidates[candidates['baseline'].abs() <= max_bridge_meters]
        candidates = candidates.assign(
            _cost=candidates['duration'] / max_days
            + candidates['baseline'].abs() / max_meters
        ).sort_values('_cost')

        bridges = []
        for index, row in candidates.iterrows():
            a, b = owner.get(row['_ref']), owner.get(row['_rep'])
            if a is None or b is None or a == b:
                continue
            for date, comp in owner.items():
                if comp == b:
                    owner[date] = a
            bridges.append(index)
        if bridges:
            pairs = (
                pd.concat([pairs, all_pairs.loc[bridges]])
                .sort_values(['ref', 'rep'])
                .reset_index(drop=True)
            )

        groups = defaultdict(set)
        for date, comp in owner.items():
            groups[comp].add(date)
        dropped = []
        if len(groups) > 1:
            keep = max(groups.values(), key=len)
            dropped = sorted(date for date in owner if date not in keep)
            if len(dropped) > max_dropped_fraction * len(owner):
                raise GaiaDataError(
                    f'No connected SBAS network: {len(dropped)} of {len(owner)} dates cannot be bridged within '
                    f'{max_bridge_meters} m (limit {max_dropped_fraction:.0%}). '
                    'Increase max_bridge_meters or exclude the dates.',
                    logger,
                )
            ref = pd.to_datetime(pairs['ref']).dt.normalize()
            rep = pd.to_datetime(pairs['rep']).dt.normalize()
            pairs = pairs[ref.isin(keep) & rep.isin(keep)].reset_index(drop=True)

        report = {
            'bridges': [
                {
                    'pair': all_pairs.at[i, 'pair'],
                    'duration': int(all_pairs.at[i, 'duration']),
                    'baseline': float(all_pairs.at[i, 'baseline']),
                }
                for i in bridges
            ],
            'dropped_dates': [date.strftime('%Y-%m-%d') for date in dropped],
        }
        return pairs, report

    def _compute_interferograms(
        self,
        intensity_wavelength=30,
        phase_wavelength=30,
        coarsen=(1, 4),
        goldstein_patch=8,
    ):
        """Compute interferograms from baseline pairs.

        :param int intensity_wavelength: Gaussian smoothing cut-off wavelength (metres) for intensity. Defaults to 30; must match phase_wavelength.
        :param int phase_wavelength: Gaussian smoothing cut-off wavelength (metres) for wrapped phase. Defaults to 30.
        :param tuple coarsen: Radar coordinate downsampling (range_factor, azimuth_factor). Defaults to (1, 4).
        :param int goldstein_patch: Window size (pixels) for Goldstein filtering. Defaults to 8.
        :return: None
        """
        if intensity_wavelength != phase_wavelength:
            raise GaiaConfigError(
                'Intensity and phase must use the same averaging kernel for coherence.',
                self.logger,
            )
        if self._checkpoints is not None:
            self._checkpoints.manifest['interferograms'] = {
                'intensity_wavelength_m': intensity_wavelength,
                'phase_wavelength_m': phase_wavelength,
                'coarsen': list(coarsen),
                'goldstein_patch': goldstein_patch,
            }
            self._checkpoints.save()
        self.logger.info(
            f'Computing interferograms ({len(self.baseline_pairs)} pairs).'
        )
        topo = self.sbas.get_topo()
        data = self.sbas.open_data()
        started = time.monotonic()
        self._check_slc_coverage(data)
        self.logger.debug(
            f'SLC coverage checked ({data.sizes.get("date", 0)} scenes, '
            f'{time.monotonic() - started:.0f} s elapsed)'
        )

        # Process Intensity (for correlation weights)
        intensity = self.sbas.multilooking(
            np.square(np.abs(data)), wavelength=intensity_wavelength, coarsen=coarsen
        )

        # Compute Phase Difference
        phase = self.sbas.phasediff(self.baseline_pairs, data, topo)
        phase = self.sbas.multilooking(
            phase, wavelength=phase_wavelength, coarsen=coarsen
        )

        # Filter & Synthesis
        self.corr = self.sbas.correlation(phase, intensity)
        phase_goldstein = self.sbas.goldstein(phase, self.corr, goldstein_patch)

        self.intf = self.sbas.interferogram(phase_goldstein)
        # reused by unwrapping, quality and checkpoints: compute once, avoid
        # re-submitting the same graph (dask "different run_spec" warnings)
        self.corr, self.intf = dask.persist(self.corr, self.intf)
        self._wait_with_progress((self.corr, self.intf), 'Interferograms')

    def _wait_with_progress(self, collections, label, interval=60):
        """Block until persisted collections are computed, logging progress.

        On dask.distributed ``persist`` returns immediately and the work would
        otherwise be silently attributed to the next stage. With a local
        scheduler the collections are already computed and this is a no-op.

        :param collections: Persisted dask collection(s).
        :param str label: Name used in the progress messages.
        :param float interval: Seconds between progress messages. Defaults to 60.
        :return: None
        """
        futures = futures_of(collections)
        if not futures:
            return
        started = time.monotonic()
        while True:
            try:
                wait(futures, timeout=interval)
            except TimeoutError:
                n_done = sum(f.done() for f in futures)
                self.logger.debug(
                    f'{label}: {n_done}/{len(futures)} chunks computed '
                    f'({n_done / len(futures):.0%}, '
                    f'{time.monotonic() - started:.0f} s elapsed)'
                )
            else:
                break
        self.logger.debug(
            f'{label}: {len(futures)} chunks computed '
            f'({time.monotonic() - started:.0f} s elapsed)'
        )

    def _check_slc_coverage(self, data):
        """Reject empty aligned acquisitions before generating their interferograms."""
        counts = (np.isfinite(data) & (np.abs(data) > 0)).sum(('y', 'x')).compute()
        report = counts.to_dataframe(name='valid_slc_pixels')
        if self._diagnostics is not None:
            self._diagnostics.table('slc_coverage', report.reset_index())
        result_dir = (self._config or {}).get('result_dir')
        if result_dir is not None:
            quality_dir = Path(result_dir) / 'quality'
            quality_dir.mkdir(parents=True, exist_ok=True)
            report.to_csv(quality_dir / 'slc_coverage.csv')
        empty = report.index[report.valid_slc_pixels == 0]
        if len(empty):
            dates = ', '.join(pd.to_datetime(empty).strftime('%Y-%m-%d'))
            raise GaiaDataError(
                f'Aligned SLC has no valid samples in the processing AOI on: {dates}. '
                'Check burst completeness and alignment, or explicitly exclude the affected dates. '
                'See quality/slc_coverage.csv when result_dir is configured.',
                self.logger,
            )

    def _unwrap_phase(self, corr_limit=0.20, unwrap_m=10.0):
        """Unwrap phases using SNAPHU.

        :param float corr_limit: Minimum correlation threshold for masking. Defaults to 0.20.
        :param float unwrap_m: Target spatial resolution for unwrapping in meters. Defaults to 10.0.
        :return: None
        """
        if self.intf is None or self.corr is None:
            raise GaiaDataError(
                'Interferograms and correlation must be computed before unwrapping.',
                self.logger,
            )

        # Decimate to target unwrap spacing
        dec_u = self.sbas.decimator(unwrap_m)
        # Wrapped angles must be averaged on the unit circle, not arithmetically.
        corr_u, phasor_u = dask.persist(dec_u(self.corr), dec_u(np.exp(1j * self.intf)))
        intf_u = xr.apply_ufunc(np.angle, phasor_u, dask='allowed')

        # Build Correlation Mask
        valid = np.isfinite(corr_u) & (corr_u >= corr_limit) & np.isfinite(intf_u)
        corr_mask = corr_u.where(valid)
        self.corr_unwrap = corr_mask
        if self._checkpoints is not None:
            wrapped = xr.Dataset(
                {
                    'wrapped_phase': intf_u,
                    'coherence': corr_u,
                    'snaphu_phase': intf_u.where(valid),
                    'snaphu_coherence': corr_mask,
                    'valid_mask': valid.astype('uint8'),
                }
            )
            for name in ('wrapped_phase', 'snaphu_phase'):
                wrapped[name].attrs['units'] = 'rad'
            for name in ('coherence', 'snaphu_coherence'):
                wrapped[name].attrs['units'] = '1'
            self._checkpoints.manifest['unwrapping'] = {
                'coherence_threshold': corr_limit,
                'target_spacing_m': unwrap_m,
                'snaphu_configuration': self.sbas.snaphu_config(),
            }
            self._checkpoints.write('wrapped', wrapped)
        if self._diagnostics is not None:
            self._diagnostics.summary['unwrapping'] = {
                'coherence_threshold': corr_limit,
                'target_spacing_m': unwrap_m,
            }
            self._diagnostics.save()
            self._diagnostics.pairs(intf_u.where(valid), corr_mask, 'wrapped_phase')

        # Verify we have valid pixels to unwrap
        n_valid = int(np.isfinite(corr_mask).sum().compute())
        if n_valid == 0:
            raise GaiaDataError(
                f'No pixels found above corr_limit={corr_limit}. Unwrapping aborted.',
                self.logger,
            )

        # Load the inputs once; SNAPHU is an external process (see _local_threads).
        phase_in, corr_in = dask.compute(intf_u.where(valid), corr_mask)
        self.logger.info(f'Unwrapping phases ({len(phase_in)} pairs).')
        with self._local_threads():
            self.unwrap = self.sbas.unwrap_snaphu(
                phase_in, corr_in, conncomp=True
            ).compute()
        self.unwrap['phase'] = self.unwrap.phase.where(valid)
        if self._checkpoints is not None:
            unwrapped = self.unwrap.rename(
                {'phase': 'unwrapped_phase', 'conncomp': 'snaphu_component'}
            )
            unwrapped['unwrapped_phase'].attrs['units'] = 'rad'
            # Preserve raw SNAPHU labels (including NaNs for failed pairs).
            unwrapped['snaphu_component'].attrs['description'] = (
                'Pair-local SNAPHU label; 0 unassigned; inspect valid_mask in wrapped checkpoint'
            )
            self._checkpoints.write('unwrapped', unwrapped)
        if self._diagnostics is not None:
            self._diagnostics.pairs(self.unwrap.phase, corr_mask, 'unwrapped_phase')
        if not bool(np.isfinite(self.unwrap.phase).any()):
            raise GaiaDataError(
                'SNAPHU returned no valid unwrapped phase.', self.logger
            )

    def _detrend_phase(self, chunksize=256):
        """Preserve deformation and optionally subtract a stable-area pair offset.

        A local Gaussian high-pass removes embankment-scale deformation along
        with atmosphere. No spatial trend is fitted without stable-ground data.
        The historical method name is retained for pipeline callers.
        """
        if self.unwrap is None:
            raise GaiaDataError(
                'Phase must be unwrapped before detrending.', self.logger
            )

        # Ensure Dask chunking
        phase_data = self.unwrap.phase
        chunk_spec = {d: chunksize for d in phase_data.dims if d in ('y', 'x')}
        if chunk_spec:
            phase_data = phase_data.chunk(chunk_spec)

        # loaded and validated (EPSG:4326, inside AOI) at the start of the run
        polygon = self._reference_geometry
        if polygon is not None:
            from shapely import contains_xy

            # PyGMTSAR.geocode supports Polygon, but not MultiPolygon.
            polygons = (
                list(polygon.geoms) if isinstance(polygon, MultiPolygon) else [polygon]
            )
            xx, yy = np.meshgrid(phase_data.x.values, phase_data.y.values)
            reference_pixels = np.zeros(xx.shape, dtype=bool)
            for part in polygons:
                reference_pixels |= contains_xy(self.sbas.geocode(part), xx, yy)
            mask = xr.DataArray(
                reference_pixels,
                dims=('y', 'x'),
                coords={'y': phase_data.y, 'x': phase_data.x},
            )
            reference_phase = phase_data.where(mask)
            diagnostics = xr.Dataset(
                {
                    'reference_valid_phase_pixels': reference_phase.count(('y', 'x')),
                    'all_valid_phase_pixels': phase_data.count(('y', 'x')),
                    'reference_mean_phase_rad': reference_phase.mean(('y', 'x')),
                }
            )
            if self.corr_unwrap is not None:
                _, corr = self._align_exact(phase_data, self.corr_unwrap)
                diagnostics['reference_coherent_pixels'] = corr.where(mask).count(
                    ('y', 'x')
                )
            else:
                corr = xr.ones_like(phase_data)
            comp = (
                self.unwrap.conncomp
                if 'conncomp' in self.unwrap
                else xr.ones_like(phase_data, dtype=int)
            )
            # core dimensions must be a single chunk
            whole = {'y': -1, 'x': -1}
            offset, label, used, median_corr = xr.apply_ufunc(
                self._reference_offset,
                phase_data.chunk(whole),
                corr.chunk(whole),
                comp.chunk(whole),
                mask,
                input_core_dims=[['y', 'x']] * 4,
                output_core_dims=[[]] * 4,
                vectorize=True,
                dask='parallelized',
                output_dtypes=[float, int, int, float],
            )
            # pixels outside the reference component have an unknown 2π offset relative to it
            in_component = comp == label
            diagnostics = diagnostics.assign(
                reference_offset_rad=offset,
                reference_component=label,
                reference_used_pixels=used,
                reference_median_coherence=median_corr,
                outside_reference_component_pixels=phase_data.where(
                    ~in_component
                ).count(('y', 'x')),
            )
            report = diagnostics.compute().to_dataframe()
            report['reference_mask_pixels'] = int(reference_pixels.sum())
            coherent = report.get(
                'reference_coherent_pixels', report['reference_valid_phase_pixels']
            )
            report['reference_coherent_fraction'] = (
                coherent / report['reference_mask_pixels']
                if report['reference_mask_pixels'].iloc[0] > 0
                else 0.0
            )
            cfg = self._config or {}
            rejected = (
                (report['reference_used_pixels'] < cfg.get('reference_min_pixels', 10))
                | (
                    report['reference_coherent_fraction']
                    < cfg.get('reference_min_coherent_fraction', 0.3)
                )
                | ~(
                    report['reference_median_coherence']
                    >= cfg.get('reference_min_coherence', 0.35)
                )
            )
            report['reference_ok'] = ~rejected
            if self._diagnostics is not None:
                self._diagnostics.reference(report)
            result_dir = cfg.get('result_dir')
            if result_dir is not None:
                quality_dir = Path(result_dir) / 'quality'
                quality_dir.mkdir(parents=True, exist_ok=True)
                report.to_csv(quality_dir / 'reference_phase_diagnostics.csv')
            if rejected.all():
                raise GaiaDataError(
                    f'Stable reference area fails the quality checks for all {len(report)} pairs; '
                    f'reference mask has {int(reference_pixels.sum())} pixels. '
                    'See quality/reference_phase_diagnostics.csv when result_dir is configured.',
                    self.logger,
                )
            if rejected.any():
                self.logger.warning(
                    f'Dropping {int(rejected.sum())} of {len(report)} pairs with an unreliable '
                    f'stable reference: {report.index[rejected].astype(str).tolist()}'
                )
                self._check_reference_network(report, rejected)
            ok = xr.DataArray(
                ~rejected.to_numpy(), dims='pair', coords={'pair': phase_data.pair}
            )
            phase_data = (phase_data - offset).where(ok & in_component)
        else:
            self.logger.warning(
                'No stable-ground reference configured; preserving unwrapped phase without spatial detrending.'
            )
        self.detrend = phase_data.persist()

        # Trigger computation
        _ = float(self.detrend.isel(pair=0).mean().compute())

    def _check_reference_network(self, report, rejected, max_listed=10):
        """Fail when rejected reference pairs disconnect the SBAS network.

        Displacements are solved relative to the first acquisition; dates the
        accepted pairs no longer connect to it would be nodata at every pixel.

        :param pandas.DataFrame report: Per-pair reference diagnostics indexed by pair.
        :param pandas.Series rejected: Boolean rejection flag per pair.
        :param int max_listed: Maximum number of bridging pairs listed in the error.
        :return: None
        """
        if {'ref', 'rep'} <= set(report.columns):
            pairs = report[['ref', 'rep']].reset_index(drop=True)
        else:
            try:
                parts = report.index.astype(str).str.split(' ', expand=True)
                pairs = pd.DataFrame(
                    {
                        'ref': pd.to_datetime(parts.get_level_values(0)),
                        'rep': pd.to_datetime(parts.get_level_values(1)),
                    }
                )
            except (IndexError, TypeError, ValueError):
                return  # pair labels carry no dates
        pairs['ref'] = pd.to_datetime(pairs['ref']).dt.normalize()
        pairs['rep'] = pd.to_datetime(pairs['rep']).dt.normalize()
        dates = sorted(set(pairs['ref']) | set(pairs['rep']))
        accepted = pairs[~rejected.to_numpy()]
        components = sorted(self._network_components(dates, accepted), key=min)
        if len(components) == 1:
            return
        group = {d: i for i, c in enumerate(components) for d in c}
        bridging = [
            f'{r.ref.date()} {r.rep.date()}'
            for r in pairs[rejected.to_numpy()].itertuples()
            if group[r.ref] != group[r.rep]
        ]
        groups = '; '.join(
            f'{min(c).date()}..{max(c).date()} ({len(c)} dates)' for c in components
        )
        listed = ', '.join(bridging[:max_listed]) + (
            f', ... ({len(bridging)} in total)' if len(bridging) > max_listed else ''
        )
        raise GaiaDataError(
            f'Rejecting {int(rejected.sum())} pairs with an unreliable stable reference '
            f'splits the SBAS network into {len(components)} disconnected groups: '
            f'{groups}. Rejected pairs that would connect them: {listed}. '
            'Dates outside the first group cannot be referenced to the first '
            'acquisition. See quality/reference_phase_diagnostics.csv when '
            'result_dir is configured; consider other stable reference polygons '
            'or unwrapping settings.',
            self.logger,
        )

    @staticmethod
    def _reference_offset(phase, corr, comp, mask):
        """Coherence-weighted median phase of reference pixels in their dominant SNAPHU component.

        :return: offset (rad), component label, used pixel count, median coherence
        """
        use = mask & np.isfinite(phase) & np.isfinite(corr) & (corr > 0) & (comp > 0)
        if not use.any():
            return np.nan, 0, 0, np.nan
        # the offset is only meaningful within one connected component
        labels, counts = np.unique(comp[use], return_counts=True)
        label = labels[np.argmax(counts)]
        use &= comp == label
        values, weights = phase[use], corr[use]
        order = np.argsort(values)
        values, weights = values[order], weights[order]
        cumulative = np.cumsum(weights)
        half = cumulative[-1] / 2
        i = int(np.searchsorted(cumulative, half))
        # average the two middle values when the weights split exactly in half
        if np.isclose(cumulative[i], half) and i + 1 < len(values):
            offset = (values[i] + values[i + 1]) / 2
        else:
            offset = values[i]
        return offset, label, int(use.sum()), float(np.median(weights))

    def _align_exact(self, phase, corr):
        """Require phase and coherence grids to share identical pixel coordinates."""
        try:
            return xr.align(phase, corr, join='exact')
        except ValueError as e:
            raise GaiaDataError(
                f'Phase and coherence grids do not align: {e}', self.logger
            ) from e

    def _compute_displacement(self, target_m=10.0):
        """Compute cumulative LOS displacement and error metrics.

        :param float target_m: Target spatial resolution. Defaults to 10.0.
        :return: None
        """
        if self.detrend is None or self.corr is None:
            raise GaiaDataError(
                'Missing detrended phase or correlation data.', self.logger
            )

        # Grid Alignment & SBAS Solve
        corr_ra = self.corr_unwrap
        if corr_ra is None:
            corr_ra = self.sbas.decimator(float(target_m))(self.corr).persist()
        # Matching shapes alone does not establish matching pixel coordinates.
        phase_ra, corr_ra = self._align_exact(self.detrend, corr_ra)
        corr_ra = corr_ra.where(np.isfinite(phase_ra))

        with ProgressBar():
            sol = self.sbas.lstsq(phase_ra, corr_ra)
            # PyGMTSAR's least-squares solver returns minimum-norm values even
            # when masking disconnects a pixel's temporal network. Those dates
            # have no displacement relative to the first epoch and are nodata.
            pairs, dates = self.sbas.get_pairs(phase_ra, dates=True)
            dates = pd.to_datetime(dates)
            refs = dates.get_indexer(pd.to_datetime(pairs.ref))
            reps = dates.get_indexer(pd.to_datetime(pairs.rep))
            connected = xr.apply_ufunc(
                self._reference_connected,
                (np.isfinite(phase_ra) & np.isfinite(corr_ra) & (corr_ra > 0)).chunk(
                    {'pair': -1}
                ),
                input_core_dims=[['pair']],
                output_core_dims=[['date']],
                kwargs={'refs': refs, 'reps': reps, 'n_dates': len(dates)},
                vectorize=True,
                dask='parallelized',
                output_dtypes=[bool],
                dask_gufunc_kwargs={'output_sizes': {'date': len(dates)}},
            ).assign_coords(date=dates)
            sol = sol.where(connected)
            disp_ra = self.sbas.los_displacement_mm(sol).persist()

        # Reference to Zero (Inline Time-Dim Selection)
        t_dim = next(
            (d for d in disp_ra.dims if d in ('date', 'time', 'epoch', 'pair')), None
        )
        if t_dim:
            disp_ra = disp_ra - disp_ra.isel({t_dim: 0})
        vel_ra = self.sbas.velocity(disp_ra).persist()

        # Geocoding & Coordinate Transformation
        with self._local_threads():  # see _geocoding_transform
            self.sbas.compute_geocode(float(target_m))
        self.logger.info('Computing displacements.')
        self.disp_ll = self.sbas.cropna(self._ra2ll(disp_ra))
        self.vel_ll = self.sbas.cropna(self._ra2ll(vel_ra))
        self.disp_ll.attrs.update(
            units='mm',
            spatial_reference='stable_area'
            if self._reference_geometry is not None
            else 'unreferenced',
        )
        self.disp_ll.attrs['temporal_reference_utc'] = str(
            pd.to_datetime(self.disp_ll.date.values[0])
        )
        self.vel_ll.attrs['units'] = 'mm/year'

        # RMSE Calculation
        disp_pairs_ra = self.sbas.los_displacement_mm(self.detrend).persist()
        # PyGMTSAR.rmse wraps residuals to [-pi, pi]; that is unsuitable for mm.
        rep_disp = disp_ra.sel(date=phase_ra.rep).drop_vars('date')
        ref_disp = disp_ra.sel(date=phase_ra.ref).drop_vars('date')
        residual = disp_pairs_ra - (rep_disp - ref_disp)
        weights = corr_ra.where(np.isfinite(residual))
        weight_sum = weights.sum('pair')
        self.rmse = np.sqrt(
            (weights * residual**2).sum('pair', min_count=1)
            / weight_sum.where(weight_sum > 0)
        ).persist()
        self.quality_ll = {
            'pair_rmse_mm': self._ra2ll(self.rmse),
            'mean_coherence': self._ra2ll(self.corr.mean('pair')),
            'valid_pair_fraction': self._ra2ll(np.isfinite(phase_ra).mean('pair')),
        }
        # Retain pair-level evidence rather than only temporal summaries.
        valid_pair = np.isfinite(phase_ra) & np.isfinite(corr_ra) & (corr_ra > 0)
        self.pair_products_ll = {
            'coherence': self._ra2ll(corr_ra),
            'valid_coverage': self._ra2ll(valid_pair.astype(float)),
            'pair_residuals': self._ra2ll(residual),
        }
        if self._diagnostics is not None:
            self._diagnostics.displacement(self.disp_ll)

    @staticmethod
    def _reference_connected(valid, refs, reps, n_dates):
        """Find acquisition dates connected to the first epoch at one pixel."""
        parents = list(range(n_dates))

        def root(i):
            while parents[i] != i:
                parents[i] = parents[parents[i]]
                i = parents[i]
            return i

        for a, b in zip(refs[valid], reps[valid]):
            parents[root(b)] = root(a)
        first = root(0)
        connected = np.array([root(i) == first for i in range(n_dates)])
        # An isolated reference epoch is not an observed zero-displacement pixel.
        if connected.sum() == 1:
            connected[:] = False
        return connected

    def _compute_risk(self):
        """Compute risk map based on displacements, velocity and slope.

        :return: None
        """
        if self.disp_ll is None:
            raise GaiaDataError(
                'Missing displacement data. Run _compute_displacement first.',
                self.logger,
            )

        self.logger.info('Computing risk map..')
        # Setup Data Layers
        disp = self.disp_ll
        t_dim = next((d for d in disp.dims if d in ('date', 'time', 'epoch')), 'date')

        # Velocity (mm/day)
        vel_map = np.abs(self.sbas.velocity(disp))

        # Recent Change (dlos) - Difference between last two acquisitions
        dlos_map = np.abs(disp.isel({t_dim: -1}) - disp.isel({t_dim: -2}))

        # Cumulative Displacement (los)
        max_disp = np.abs(disp.isel({t_dim: -1}))

        # Extract Slope from DEM
        try:
            temp_disp = disp.copy(deep=True).rio.write_crs('EPSG:4326')

            # Standardize the template dimensions to 'x' and 'y' for the reprojection engine
            if 'lon' in temp_disp.dims and 'lat' in temp_disp.dims:
                temp_disp = temp_disp.rename({'lon': 'x', 'lat': 'y'})

            temp_disp = temp_disp.rio.set_spatial_dims(x_dim='x', y_dim='y')

            # Fetch and Prepare DEM
            dem = self.sbas.get_dem()
            if dem.rio.crs is None:
                dem = dem.rio.write_crs('EPSG:4326')

            # Standardize DEM dims as well
            d_x = (
                'lon'
                if 'lon' in dem.dims
                else ('longitude' if 'longitude' in dem.dims else 'x')
            )
            d_y = (
                'lat'
                if 'lat' in dem.dims
                else ('latitude' if 'latitude' in dem.dims else 'y')
            )
            dem = dem.rename({d_x: 'x', d_y: 'y'}).rio.set_spatial_dims(
                x_dim='x', y_dim='y'
            )

            # Match DEM to InSAR grid
            dem_match = dem.rio.reproject_match(temp_disp).squeeze(drop=True)

            # Extract Coordinates for Gradient
            y_coords = dem_match.coords['y'].values
            x_coords = dem_match.coords['x'].values

            # Geodetic distance approximation (meters)
            lat0 = np.nanmean(y_coords)
            dy = abs(np.nanmedian(np.diff(y_coords))) * self.METERS_PER_DEGREE
            dx = (
                abs(np.nanmedian(np.diff(x_coords)))
                * self.METERS_PER_DEGREE
                * np.cos(np.deg2rad(lat0))
            )

            # Calculate slope on the underlying values
            arr = dem_match.ffill('x').bfill('x').values
            dz_dy, dz_dx = np.gradient(arr, dy, dx)
            slope_deg = np.degrees(np.arctan(np.sqrt(dz_dx**2 + dz_dy**2)))

            sample = disp.isel({t_dim: 0}, drop=True)
            slope_da = xr.DataArray(
                slope_deg, coords=sample.coords, dims=sample.dims, name='slope'
            )

        except Exception as e:
            self.logger.error(f'[RISK] Slope extraction failed: {e}')
            sample = disp.isel({t_dim: 0}, drop=True)
            slope_da = xr.DataArray(
                np.zeros(sample.shape), coords=sample.coords, dims=sample.dims
            )

        risk_score = xr.where(vel_map >= 2.0, 3, 0)  # |vel| >= 2 mm/day
        risk_score += xr.where(dlos_map >= 10.0, 3, 0)  # |dlos| >= 10 mm
        risk_score += xr.where(max_disp >= 50.0, 2, 0)  # |los| >= 50 mm
        risk_score += xr.where(slope_da >= 15.0, 1, 0)  # slope >= 15°

        self.risk_map = risk_score.rename('risk_score').persist()
        self.failure_flag = (
            xr.where(self.risk_map >= 6, 1, 0).rename('failure_flag').persist()
        )

    def _environmental_database(
        self, aoi, output_dir, cache_dir, grid_rows=3, grid_cols=3, model='era5'
    ):
        """Extracts daily climate and air quality data for the provided AOI.

        :param str | BaseGeometry aoi: WKT string or Shapely Polygon representing the area of interest.
        :param Path output_dir: Directory path where final results will be saved.
        :param Path cache_dir: Weather cache shared by all runs using it (decoded data, HTTP cache, request pacing).
        :param int grid_rows: Number of horizontal sampling points across the AOI. Defaults to 3.
        :param int grid_cols: Number of vertical sampling points across the AOI. Defaults to 3.
        :param str model: The atmospheric reanalysis model to use for historical climate data. Defaults to "era5".
        :return: None
        """
        self.logger.info('Creating environmental database.')
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        # Temporal & Spatial Setup
        stack_df = self.sbas.to_dataframe()
        dt_index = pd.to_datetime(stack_df.index)
        start_date, stop_date = dt_index.min().date(), dt_index.max().date()

        aoi = loads(aoi) if isinstance(aoi, str) else aoi
        bounds = aoi.bounds
        center_lon, center_lat = (
            (bounds[0] + bounds[2]) / 2,
            (bounds[1] + bounds[3]) / 2,
        )

        tf = TimezoneFinder()
        tz_name = tf.timezone_at(lng=center_lon, lat=center_lat) or 'UTC'

        # Entries are keyed by coordinates, so one cache can serve many runs.
        weather_store = WeatherStore(cache_dir)

        # API Client Setup
        cache_session = requests_cache.CachedSession(
            str(weather_store.root / 'openmeteo_http'), expire_after=3600
        )
        retry_session = retry(cache_session, retries=0, backoff_factor=0.3)
        om_client = openmeteo_requests.Client(session=retry_session)

        # Build Grid & Sample Altitudes
        lats, lons = (
            np.linspace(bounds[1], bounds[3], grid_rows),
            np.linspace(bounds[0], bounds[2], grid_cols),
        )
        locations = {'center': {'lat': center_lat, 'lon': center_lon}}
        for i, lat in enumerate(lats):
            for j, lon in enumerate(lons):
                locations[f'grid_{i}_{j}'] = {'lat': float(lat), 'lon': float(lon)}

        try:
            dem = self.sbas.get_dem()
            for k, v in locations.items():
                try:
                    val = dem.sel(lat=v['lat'], lon=v['lon'], method='nearest').values
                    locations[k]['alt'] = float(np.nan_to_num(val))
                except Exception:
                    locations[k]['alt'] = 0
        except Exception as e:
            self.logger.error(f'[ENVDB] Altitude sampling skipped: {e}')

        # Fetch & Process Climate Data
        climate_url = 'https://archive-api.open-meteo.com/v1/archive'
        climate_vars = [
            'temperature_2m_max',
            'precipitation_sum',
            'et0_fao_evapotranspiration',
            'wind_gusts_10m_max',
        ]
        all_climate = []

        for name, loc in locations.items():
            params = {
                'latitude': loc['lat'],
                'longitude': loc['lon'],
                'start_date': start_date.isoformat(),
                'end_date': stop_date.isoformat(),
                'daily': climate_vars,
                'timezone': tz_name,
                'models': model,
            }
            df = weather_store.fetch(
                om_client, cache_session, climate_url, params, tz_name, self.logger
            )
            df['location'] = name

            # Rainfall indicators
            df['precip_7d_mm'] = df['precipitation_sum'].rolling(7, min_periods=1).sum()
            df['precip_30d_mm'] = (
                df['precipitation_sum'].rolling(30, min_periods=1).sum()
            )
            df['wet_days_30d'] = (
                (df['precipitation_sum'] > 1.0).rolling(30, min_periods=1).sum()
            )

            # Hydrological balance (Precip - Evapotranspiration)
            df['daily_wb'] = df['precipitation_sum'] - df['et0_fao_evapotranspiration']
            df['water_balance_30d_mm'] = df['daily_wb'].rolling(30, min_periods=1).sum()

            # Wind Gusts
            df['wind_gust_kmh'] = df['wind_gusts_10m_max']

            # Temperature Anomaly (Current Max vs 30-day average)
            df['temp_max_C_month_anom'] = (
                df['temperature_2m_max']
                - df['temperature_2m_max'].rolling(30, min_periods=1).mean()
            )

            all_climate.append(df)

        climate_df = pd.concat(all_climate).reset_index(drop=True)

        # Preserve completed climate data even if the air-quality service fails.
        climate_df.to_csv(output_dir / 'climate_daily_db.csv', index=False)

        # Fetch & Process Air Quality Data
        aq_url = 'https://air-quality-api.open-meteo.com/v1/air-quality'
        aq_vars = ['pm10', 'pm2_5']
        all_aq = []

        # Helper: US-AQI calculation for PM2.5
        def calculate_aqi(pm25):
            if pm25 < 0:
                return 0
            if pm25 <= 12.0:
                return ((50 - 0) / (12.0 - 0)) * (pm25 - 0) + 0
            if pm25 <= 35.4:
                return ((100 - 51) / (35.4 - 12.1)) * (pm25 - 12.1) + 51
            if pm25 <= 55.4:
                return ((150 - 101) / (55.4 - 35.5)) * (pm25 - 35.5) + 101
            return 200  # Cap for simplified model

        for name, loc in locations.items():
            params = {
                'latitude': loc['lat'],
                'longitude': loc['lon'],
                'start_date': start_date.isoformat(),
                'end_date': stop_date.isoformat(),
                'hourly': aq_vars,
                'timezone': tz_name,
            }
            df_h = weather_store.fetch(
                om_client, cache_session, aq_url, params, tz_name, self.logger
            )

            # Resample to daily max and calculate AQI
            df_aq = df_h.resample('D', on='datetime').max().reset_index()
            df_aq['us_aqi'] = df_aq['pm2_5'].apply(calculate_aqi)
            df_aq['location'] = name
            # Fix column name for resample consistency
            df_aq = df_aq.rename(columns={'datetime': 'date'})
            all_aq.append(df_aq)

        air_df = pd.concat(all_aq).reset_index(drop=True)

        # Save and Manifest
        climate_df.to_csv(output_dir / 'climate_daily_db.csv', index=False)
        air_df.to_csv(output_dir / 'air_quality_daily_db.csv', index=False)

        manifest = {
            'created_utc': datetime.now(timezone.utc).isoformat(),
            'detected_timezone': tz_name,
            'date_range': [start_date.isoformat(), stop_date.isoformat()],
            'locations': locations,
        }
        with open(output_dir / 'envdb_manifest.json', 'w') as f:
            json.dump(manifest, f, indent=2)

    def _compute_risk_database(self, output_dir):
        """Merges InSAR monitoring data with environmental data and computes
        a multi-hazard composite risk score for every measurement point.

        :param Path output_dir: Directory path where final results will be saved and 'climate_daily_db.csv'
                                and 'air_quality_daily_db.csv' are already stored.
        :return: None
        """
        # Extract and Merge InSAR Layers
        if self.disp_ll is None or self.risk_map is None:
            raise GaiaDataError(
                'InSAR displacement or risk map not found. Run previous steps first.',
                self.logger,
            )

        self.logger.info('Computing risk database.')
        # Convert xarray datasets to long-form DataFrames
        df_disp = self.disp_ll.to_dataframe().reset_index()
        df_risk = self.risk_map.to_dataframe().reset_index()

        if 'date' in df_risk.columns:
            df_risk = df_risk.drop(columns=['date'])

        # Merge on spatial coordinates (lat, lon)
        df_base = df_disp.merge(df_risk, on=['lat', 'lon'])

        # Normalize and Calculate Missing Motion Columns
        rename_map = {
            'displacement': 'los_mm',
            'los': 'los_mm',
            'slope': 'slope_deg',
            'risk_score': 'insar_risk_score_base',
        }
        df_base = df_base.rename(
            columns={k: v for k, v in rename_map.items() if k in df_base.columns}
        )

        # Suffix Fallback: If 'date' was somehow still renamed by pandas
        if 'date' not in df_base.columns:
            if 'date_x' in df_base.columns:
                df_base = df_base.rename(columns={'date_x': 'date'})
            elif 'date_y' in df_base.columns:
                df_base = df_base.rename(columns={'date_y': 'date'})

        # Ensure cell_id exists for time-series grouping
        df_base['cell_id'] = (
            df_base['lat'].astype(str) + '_' + df_base['lon'].astype(str)
        )
        df_base['date'] = pd.to_datetime(df_base['date']).dt.normalize()

        # Calculate dlos (daily change) and velocity (rate)
        df_base = df_base.sort_values(['cell_id', 'date'])
        df_base['dlos_mm'] = df_base.groupby('cell_id')['los_mm'].diff().fillna(0)

        # Calculate days between acquisitions to get true velocity
        date_diff = df_base.groupby('cell_id')['date'].diff().dt.days.fillna(1)
        date_diff = date_diff.replace(0, 1)  # Prevent division by zero
        df_base['vel_mm_per_day'] = (df_base['dlos_mm'] / date_diff).abs()

        # Load Environmental Data
        clim = pd.read_csv(output_dir / 'climate_daily_db.csv')
        air = pd.read_csv(output_dir / 'air_quality_daily_db.csv')

        clim['date'] = pd.to_datetime(clim['date']).dt.normalize()
        air['date'] = pd.to_datetime(air['date']).dt.normalize()

        # Risk Thresholds and Weights
        th = {
            'VEL_DAY_LO': 0.5,
            'VEL_DAY_HI': 2.0,
            'DLOS_DAY_LO': 0.5,
            'DLOS_DAY_HI': 2.0,
            'LOS_LO': 20.0,
            'LOS_HI': 60.0,
            'SLOPE_LO': 10.0,
            'SLOPE_HI': 20.0,
            'P7_LO': 20.0,
            'P7_HI': 60.0,
            'P30_LO': 60.0,
            'P30_HI': 150.0,
            'PM25_LO': 15.0,
            'PM25_HI': 35.0,
            'RISK_MODERATE': 35.0,
            'RISK_HIGH': 60.0,
            'RISK_CRITICAL': 80.0,
        }
        w = {'motion': 0.45, 'terrain': 0.15, 'hydroclimate': 0.25, 'atmosphere': 0.15}

        def _lin_score(x, lo, hi):
            return np.clip(
                (np.asarray(x, dtype='float64') - lo) / (hi - lo + 1e-12), 0.0, 1.0
            )

        # Spatial Matching (Robust Nearest Neighbor)
        cell_lut = df_base[['cell_id', 'lat', 'lon']].drop_duplicates('cell_id')

        # Check if environmental data has coordinates for distance matching
        has_env_coords = 'lat' in clim.columns and 'lon' in clim.columns

        if has_env_coords:
            env_pts = clim[['location', 'lat', 'lon']].drop_duplicates('location')
            p_lat, p_lon = env_pts['lat'].values, env_pts['lon'].values
            c_lat, c_lon = cell_lut['lat'].values, cell_lut['lon'].values

            dist = (c_lat[:, None] - p_lat[None, :]) ** 2 + (
                c_lon[:, None] - p_lon[None, :]
            ) ** 2
            cell_lut['env_location'] = env_pts['location'].values[dist.argmin(axis=1)]
        else:
            # Fallback: Map to the first location name if coordinates are missing
            primary_loc = clim['location'].iloc[0]
            cell_lut['env_location'] = primary_loc

        # Merge Databases
        df_merged = df_base.merge(cell_lut[['cell_id', 'env_location']], on='cell_id')

        # Prefix columns to avoid collisions
        clim_cols = {
            c: f'climate_{c}' for c in clim.columns if c not in ['date', 'location']
        }
        air_cols = {c: f'air_{c}' for c in air.columns if c not in ['date', 'location']}

        df_merged = df_merged.merge(
            clim.rename(columns=clim_cols),
            left_on=['date', 'env_location'],
            right_on=['date', 'location'],
            how='left',
        )
        df_merged = df_merged.merge(
            air.rename(columns=air_cols),
            left_on=['date', 'env_location'],
            right_on=['date', 'location'],
            how='left',
        )

        # Compute Composite Risk Score
        # Motion
        v_s = _lin_score(
            df_merged['vel_mm_per_day'], th['VEL_DAY_LO'], th['VEL_DAY_HI']
        )
        d_s = _lin_score(
            np.abs(df_merged['dlos_mm']), th['DLOS_DAY_LO'], th['DLOS_DAY_HI']
        )
        l_s = _lin_score(np.abs(df_merged['los_mm']), th['LOS_LO'], th['LOS_HI'])
        motion_comp = 0.40 * v_s + 0.35 * d_s + 0.25 * l_s

        # Other Components
        hydro_comp = _lin_score(
            df_merged.get('climate_precip_7d_mm', 0), th['P7_LO'], th['P7_HI']
        )
        terrain_comp = _lin_score(
            df_merged.get('slope_deg', 0), th['SLOPE_LO'], th['SLOPE_HI']
        )
        atmos_comp = _lin_score(
            df_merged.get('air_pm2_5', 0), th['PM25_LO'], th['PM25_HI']
        )

        # Final Risk Score (0-100)
        total_risk = 100.0 * (
            w['motion'] * motion_comp
            + w['terrain'] * terrain_comp
            + w['hydroclimate'] * hydro_comp
            + w['atmosphere'] * atmos_comp
        )

        df_merged['risk_score_0to100'] = total_risk.astype('float32')

        # Classification
        level = np.full(len(df_merged), 'Low', dtype=object)
        level[total_risk >= th['RISK_MODERATE']] = 'Moderate'
        level[total_risk >= th['RISK_HIGH']] = 'High'
        level[total_risk >= th['RISK_CRITICAL']] = 'Critical'
        df_merged['risk_class'] = pd.Categorical(
            level, categories=['Low', 'Moderate', 'High', 'Critical'], ordered=True
        )

        # UTM Projection
        mean_lat, mean_lon = df_merged['lat'].mean(), df_merged['lon'].mean()
        utm_zone = int(np.floor((mean_lon + 180.0) / 6.0) + 1)
        epsg = 32700 + utm_zone if mean_lat < 0 else 32600 + utm_zone

        transformer = Transformer.from_crs('EPSG:4326', f'EPSG:{epsg}', always_xy=True)
        xe, yn = transformer.transform(df_merged['lon'].values, df_merged['lat'].values)
        df_merged['UTM_E'], df_merged['UTM_N'] = xe, yn

        # Export
        df_merged.to_csv(output_dir / 'final_risk_database.csv', index=False)

        # Save Metadata
        governance = {
            'calculated_at': datetime.now(timezone.utc).isoformat(),
            'thresholds': th,
            'weights': w,
            'utm_epsg': int(epsg),
        }
        with open(output_dir / 'risk_governance.json', 'w') as f:
            json.dump(governance, f, indent=2)

    def _export_displacements(self, output_dir):
        """Export displacement time-series and velocity maps.

        :param Path output_dir: Base output directory.
        :return: None
        """
        base_path = Path(output_dir)
        for product, data in getattr(self, 'pair_products_ll', {}).items():
            product_path = base_path / product
            product_path.mkdir(parents=True, exist_ok=True)
            for i in range(data.sizes['pair']):
                ref = pd.to_datetime(data.ref.isel(pair=i).values)
                rep = pd.to_datetime(data.rep.isel(pair=i).values)
                grid = data.isel(pair=i).rename({'lat': 'y', 'lon': 'x'}).copy()
                grid.attrs.update(
                    units='mm' if product == 'pair_residuals' else '1',
                    interval_start=ref.isoformat(),
                    interval_end=rep.isoformat(),
                    product_type=product,
                )
                grid.rio.write_crs('EPSG:4326', inplace=True)
                grid.rio.write_nodata(np.nan, inplace=True)
                grid.rio.to_raster(
                    product_path / f'{product}_{ref:%Y%m%d}_{rep:%Y%m%d}.tif'
                )
        disp_path = base_path / 'displacements'
        vel_path = base_path / 'velocity'

        disp_path.mkdir(parents=True, exist_ok=True)
        vel_path.mkdir(parents=True, exist_ok=True)

        quality_path = base_path / 'quality'
        quality_path.mkdir(parents=True, exist_ok=True)
        for name, data in getattr(self, 'quality_ll', {}).items():
            grid = data.rename({'lat': 'y', 'lon': 'x'})
            grid.rio.write_crs('EPSG:4326', inplace=True)
            grid.rio.write_nodata(np.nan, inplace=True)
            grid.rio.to_raster(quality_path / f'{name}.tif')

        self.logger.info('Exporting displacements and velocity.')
        if hasattr(self, 'vel_ll') and self.vel_ll is not None:
            vel_to_export = self.vel_ll.rename({'lat': 'y', 'lon': 'x'})

            if vel_to_export.rio.crs is None:
                vel_to_export.rio.write_crs('EPSG:4326', inplace=True)

            vel_filename = vel_path / 'velocity.tif'
            vel_to_export.rio.write_nodata(np.nan, inplace=True)
            vel_to_export.rio.to_raster(vel_filename)

        if self.disp_ll is not None:
            t_dim = next(
                (
                    d
                    for d in self.disp_ll.dims
                    if d in ('date', 'time', 'epoch', 'pair')
                ),
                None,
            )

            if not t_dim:
                raise GaiaDataError(
                    'Could not find a valid time/date dimension in self.disp_ll.',
                    self.logger,
                )

            data_to_export = self.disp_ll.rename({'lat': 'y', 'lon': 'x'})
            num_dates = len(data_to_export[t_dim])
            dates = pd.to_datetime(data_to_export[t_dim].values)
            if dates.isna().any() or np.any(np.diff(dates.asi8) <= 0):
                raise GaiaDataError(
                    'LOS acquisition dates must be valid and strictly increasing.',
                    self.logger,
                )
            for name in ('los_cumulative', 'los_incremental', 'velocity_interval'):
                (base_path / name).mkdir(parents=True, exist_ok=True)

            for i in range(num_dates):
                slice_data = data_to_export.isel({t_dim: i})

                date_val = pd.to_datetime(slice_data[t_dim].values)
                date_str = date_val.strftime('%Y%m%d')
                filename = disp_path / f'disp_{date_str}.tif'

                if slice_data.rio.crs is None:
                    slice_data.rio.write_crs('EPSG:4326', inplace=True)

                slice_data.rio.write_nodata(np.nan, inplace=True)
                slice_data.rio.to_raster(filename)
                # Displacement is already LOS in mm. Copy the exported raster
                # to the explicit LOS product directory without recomputation.
                shutil.copyfile(
                    filename, base_path / 'los_cumulative' / f'los_{date_str}.tif'
                )
                if i == 0:
                    continue
                previous = data_to_export.isel({t_dim: i - 1})
                # Drop scalar date coordinates to avoid conflicting endpoints.
                interval = slice_data.drop_vars(t_dim) - previous.drop_vars(t_dim)
                interval = interval.where(
                    np.isfinite(slice_data) & np.isfinite(previous)
                )
                days = (dates[i] - dates[i - 1]).total_seconds() / 86400.0
                for name, values, units in (
                    ('los_incremental', interval, 'mm'),
                    ('velocity_interval', interval / days, 'mm/day'),
                ):
                    values = values.copy()
                    values.attrs.update(
                        units=units,
                        interval_start=dates[i - 1].isoformat(),
                        interval_end=dates[i].isoformat(),
                        interval_days=days,
                        product_type=name,
                    )
                    values.rio.write_crs('EPSG:4326', inplace=True)
                    values.rio.write_nodata(np.nan, inplace=True)
                    prefix = 'los' if name == 'los_incremental' else 'velocity'
                    values.rio.to_raster(base_path / name / f'{prefix}_{date_str}.tif')

    def _rasterize_tsf_mask(self, tsf_mask_gpkg, target_crs):
        self.logger.info('Rasterizing TSF mask.')
        result_dir = (self._config or {}).get('result_dir')
        output_tif = Path(result_dir) / 'tsf_mask_utm.tif'
        resolution = 10

        # Open the GeoPackage
        vector_ds = ogr.Open(tsf_mask_gpkg, 0)
        if vector_ds is None:
            raise GaiaConfigError(
                f'Cannot open TSF mask GeoPackage: {tsf_mask_gpkg}', self.logger
            )

        layer = vector_ds.GetLayer(0)
        if layer is None:
            raise GaiaConfigError(
                f'No layer found in the TSF mask GeoPackage: {tsf_mask_gpkg}',
                self.logger,
            )

        # Get the spatial reference
        spatial_ref = layer.GetSpatialRef()
        if spatial_ref is None:
            raise GaiaConfigError(
                f'The TSF mask layer has no defined CRS: {tsf_mask_gpkg}', self.logger
            )

        # Require a projected CRS in meters
        if not spatial_ref.IsProjected():
            raise GaiaConfigError(
                'The CRS of input TSF mask must be projected and use meters.',
                self.logger,
            )
        spatial_ref.AutoIdentifyEPSG()
        epsg_code = spatial_ref.GetAuthorityCode(None)
        if int(epsg_code) != int(target_crs):
            raise GaiaConfigError(
                f'The CRS of input TSF mask (EPSG:{epsg_code}) differs from config CRS '
                f'(EPSG:{target_crs}).',
                self.logger,
            )

        # Get polygon bounds: minX, maxX, minY, maxY
        minx, maxx, miny, maxy = layer.GetExtent()

        # Align raster boundaries to multiples of resolution
        left = math.floor(minx / resolution) * resolution
        right = math.ceil(maxx / resolution) * resolution
        bottom = math.floor(miny / resolution) * resolution
        top = math.ceil(maxy / resolution) * resolution

        # Calculate raster dimensions
        width = int(round((right - left) / resolution))
        height = int(round((top - bottom) / resolution))

        # Create output raster
        driver = gdal.GetDriverByName('GTiff')
        raster_ds = driver.Create(
            output_tif, width, height, 1, gdal.GDT_Byte, options=['COMPRESS=LZW']
        )

        if raster_ds is None:
            raise GaiaDataError(
                f'Cannot create output raster: {output_tif}', self.logger
            )

        # Set georeferencing
        raster_ds.SetGeoTransform(
            (
                left,  # upper-left X
                resolution,  # pixel width
                0,  # rotation
                top,  # upper-left Y
                0,  # rotation
                -resolution,  # pixel height
            )
        )
        raster_ds.SetProjection(spatial_ref.ExportToWkt())

        # Initialize background to 0
        band = raster_ds.GetRasterBand(1)
        band.Fill(0)
        band.SetNoDataValue(0)

        # Rasterize the polygon with value 1
        gdal.RasterizeLayer(raster_ds, [1], layer, burn_values=[1])

        # Flush and close datasets
        raster_ds = None
        vector_ds = None

    def _reproject_raster(self, output_dir: Path, target_crs):
        self.logger.info('Reprojecting raster outputs.')
        result_dir = (self._config or {}).get('result_dir')
        reference_path = Path(result_dir) / 'tsf_mask_utm.tif'
        nodata = -9999.0
        input_dirs = [
            output_dir / 'los_cumulative',
            output_dir / 'los_incremental',
            output_dir / 'displacements',
        ]
        with rasterio.open(reference_path) as reference:
            if reference.crs is None:
                raise GaiaDataError(
                    f'Reference raster has no CRS: {reference_path}', self.logger
                )
            if reference.crs == target_crs:
                transform = reference.transform
                width = reference.width
                height = reference.height
            else:
                results = calculate_default_transform(
                    reference.crs,
                    target_crs,
                    reference.width,
                    reference.height,
                    *reference.bounds,
                )
                transform = results[0]
                width = results[1]
                height = results[2]

            # Process each input directory.
        for input_dir in input_dirs:
            if not input_dir.is_dir():
                raise GaiaDataError(
                    f'Input directory does not exist: {input_dir}', self.logger
                )

            output_subdir = input_dir.with_name(f'{input_dir.name}_utm')
            output_subdir.mkdir(parents=True, exist_ok=True)

            files = sorted(input_dir.glob('*.tif'))

            if not files:
                self.logger.warning(f'No TIFF files found in {input_dir}')
                continue

            self.logger.debug(
                f'Processing {len(files)} rasters from {input_dir} -> {output_subdir}'
            )

            for src_path in files:
                dst_path = output_subdir / src_path.name

                if src_path.resolve() == dst_path.resolve():
                    raise GaiaDataError(
                        f'Input and output raster paths must differ: {src_path}',
                        self.logger,
                    )

                with rasterio.open(src_path) as src:
                    if src.crs != CRS.from_epsg(4326):
                        raise GaiaDataError(
                            f'Expected WGS-84 (EPSG:4326) input: '
                            f'{src_path}; got {src.crs}',
                            self.logger,
                        )

                    if src.count != 1:
                        raise GaiaDataError(
                            f'Expected a single LOS band: {src_path}', self.logger
                        )

                    source = src.read(1, masked=True).astype('float32').filled(np.nan)
                    source[~np.isfinite(source)] = np.nan

                    destination = np.full(
                        (height, width),
                        nodata,
                        dtype=np.float32,
                    )

                    reproject(
                        source=source,
                        destination=destination,
                        src_transform=src.transform,
                        src_crs=src.crs,
                        src_nodata=np.nan,
                        dst_transform=transform,
                        dst_crs=target_crs,
                        dst_nodata=nodata,
                        resampling=Resampling.bilinear,
                    )

                    with rasterio.open(
                        dst_path,
                        'w',
                        driver='GTiff',
                        dtype='float32',
                        count=1,
                        width=width,
                        height=height,
                        crs=target_crs,
                        transform=transform,
                        nodata=nodata,
                        compress='deflate',
                    ) as dst:
                        dst.write(destination, 1)

                        # Preserve source metadata.
                        dst.update_tags(**src.tags())
                        dst.update_tags(1, **src.tags(1))
                        dst.scales = src.scales
                        dst.offsets = src.offsets

                        if src.descriptions[0]:
                            dst.set_band_description(1, src.descriptions[0])

                        if src.units[0]:
                            dst.set_band_unit(1, src.units[0])

    def _cleanup(self, workdir):
        """Remove unnecessary directory with files after computation is done.

        :param Path workdir: Directory path where interim results were stored.
        :return: None
        """
        if os.path.exists(workdir) and os.path.isdir(workdir):
            shutil.rmtree(workdir)

    def _run_stage(self, method, *args, **kwargs):
        if self._diagnostics is None:
            return method(*args, **kwargs)
        record = {
            'name': method.__name__,
            'status': 'running',
            'started_utc': datetime.now(timezone.utc).isoformat(),
        }
        self._diagnostics.summary['stages'].append(record)
        self._diagnostics.save()
        start = time.monotonic()
        try:
            result = method(*args, **kwargs)
            record['status'] = 'complete'
            return result
        except Exception as exc:
            record.update(
                status='failed', error_type=type(exc).__name__, error=str(exc)
            )
            raise
        finally:
            record['elapsed_seconds'] = round(time.monotonic() - start, 3)
            self._diagnostics.save()

    def _run(self):
        if self._config.get('retain_pair_checkpoints', True):
            root = self._config['result_dir']
            self._checkpoints = PairCheckpoints(root, self._config)
            self.logger.info(f'Per-pair checkpoints: {self._checkpoints.path}')
        if self._config.get('diagnostics', True):
            self._diagnostics = InSARDiagnostics(
                self._config['result_dir'], self._config
            )
            self.logger.info(f'Intermediate diagnostics: {self._diagnostics.path}')
            if self._checkpoints is not None:
                self._diagnostics.summary['pair_checkpoints'] = str(
                    self._checkpoints.path
                )
                self._diagnostics.save()
        try:
            result = self._run_processing()
        except Exception as exc:
            if self._checkpoints is not None:
                self._checkpoints.manifest.update(
                    status='failed', error_type=type(exc).__name__, error=str(exc)
                )
            if self._diagnostics is not None:
                self._diagnostics.summary.update(
                    status='failed', error_type=type(exc).__name__, error=str(exc)
                )
            raise
        else:
            if self._checkpoints is not None:
                self._checkpoints.manifest['status'] = 'complete'
            if self._diagnostics is not None:
                self._diagnostics.summary['status'] = 'complete'
            return result
        finally:
            if self._checkpoints is not None:
                self._checkpoints.save()
            if self._diagnostics is not None:
                self._diagnostics.summary['finished_utc'] = datetime.now(
                    timezone.utc
                ).isoformat()
                self._diagnostics.save()
            self.close()

    def _run_processing(self):
        glob_config = SettingsReader()
        dask_kwargs = {
            'silence_logs': glob_config['dask_parameters']['silence_logs'],
            'n_workers': glob_config['dask_parameters']['n_workers'],
            'threads_per_worker': glob_config['dask_parameters']['threads_per_worker'],
            'memory_limit': glob_config['dask_parameters']['memory_limit'],
        }
        self.logger.debug(f'Dask parameters: {dask_kwargs}')

        start = time.time()

        # fail before any expensive processing if the stable reference is unusable
        reference_path = self._config.get('reference_stable_area')
        if reference_path is not None:
            self._reference_geometry = self._load_reference_area(
                reference_path, self._config.get('aoi')
            )
            if self._diagnostics is not None:
                self._diagnostics.summary['reference_area'] = {
                    'path': str(reference_path),
                    'wkt_epsg4326': self._reference_geometry.wkt,
                }
                self._diagnostics.save()
        else:
            self.logger.warning(
                'No stable reference area configured: displacements are unreferenced.'
            )

        step = self._run_stage
        dem_path = self._config['dem_path']
        convert_dem = dem_path.suffix.lower() != '.nc'
        if convert_dem:
            # first stage: fail before any download if the DEM is unusable; stored
            # in datadir (as the SRTM DEM), workdir is reset when stacking scenes
            dem_path = step(
                self._prepare_dem,
                self._config['aoi'],
                dem_path,
                Path(self._config['datadir']) / 'dem_wgs84.tif',
                self._config['target_resolution'],
            )
        step(self._download_orbits, self._config['datadir'])
        if not convert_dem:
            step(self._download_dem, self._config['aoi'], dem_path)
        step(
            self._download_landmask, self._config['aoi'], self._config['landmask_path']
        )
        step(self._run_dask_cluster, **dask_kwargs)
        step(self._stack_scenes, self._config['datadir'], self._config['workdir'])
        step(self._reframe_scenes, self._config['aoi'])
        step(
            self._load_dem_and_landmask,
            self._config['aoi'],
            dem_path,
            self._config['landmask_path'],
        )
        step(self._align_images)
        step(self._geocoding_transform)
        step(
            self._find_optimal_network,
            self._config['basedays'],
            self._config['basemeters'],
        )
        step(self._compute_interferograms)
        step(self._unwrap_phase)
        step(self._detrend_phase)
        step(self._compute_displacement)
        # Save InSAR products before optional external environmental requests.
        step(self._export_displacements, self._config['result_dir'])
        if not self._config.get('insar_only', False):
            step(self._compute_risk)
            step(
                self._environmental_database,
                self._config['aoi'],
                self._config['result_dir'],
                # Shared by all epochs and full runs of the site.
                Path(self._config['datadir']) / 'weather_cache',
            )
            step(self._compute_risk_database, self._config['result_dir'])
        if (
            self._config.get('reference') is not None
            and self._config.get('crs') is not None
        ):
            step(
                self._rasterize_tsf_mask,
                self._config['reference'],
                self._config['crs'],
            )
            step(
                self._reproject_raster,
                self._config['result_dir'],
                self._config['crs'],
            )
        step(self._cleanup, self._config['workdir'])

        elapsed_minutes = (time.time() - start) / 60
        self.logger.info(f'Computation completed in {elapsed_minutes:.2f} minutes.')
