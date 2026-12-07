"""Generate causal multi-band temporal features from Sentinel-1 LOS data."""

from __future__ import annotations

from datetime import date, datetime, timezone

UTC = timezone.utc
import logging
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import yaml

import subsystems.dag.plugins  # noqa: F401
from subsystems.dag.core.interfaces import Pipeline
from subsystems.dag.core.registry import PLUGIN_REGISTRY
from subsystems.dag.plugins.features.slope_features import SlopeFeatureExtractor
from subsystems.dag.plugins.features.temporal_features import TemporalFeatureExtractor
from subsystems.dag.plugins.ingestion.sentinel1_loader import Sentinel1LOSLoader
from subsystems.dag.utils.io import write_feature_rasters, write_json
from subsystems.dag.utils.missing_values import handle_missing_values
from subsystems.dag.utils.normalization import normalize_features
from subsystems.dag.utils.outliers import transform_outliers
from subsystems.dag.utils.plotting import save_temporal_feature_summary_plot
from subsystems.dag.utils.raster import RasterProfile, apply_mask, load_tsf_mask
from subsystems.dag.utils.statistics import feature_statistics

LOGGER = logging.getLogger(__name__)


class SlopeTemporalFeaturePipeline(Pipeline):
    """Scenario 2b pipeline for generic temporal features."""

    def __init__(self, config_path: Path) -> None:
        self.config_path = config_path
        self.config = self._load_config(config_path)
        self.project_dir = self._project_dir()
        self.loader = self._create_loader()
        self.extractor = self._create_extractor()

    def run(self) -> dict[str, Any]:
        """Run temporal feature engineering for the slope key variable."""
        LOGGER.info('Processing temporal features.')
        scenario_config = self._scenario_config()
        result_config = scenario_config['results']['temporal_features']
        if not bool(result_config.get('enabled', False)):
            LOGGER.info('Temporal features are disabled in config.')
            return {
                'pipeline': 'slope_temporal_features',
                'features': [],
                'output_dir': None,
                'metadata': None,
            }

        input_config = scenario_config['inputs']
        static_config = scenario_config['static']
        output_dir = self._resolve_path(result_config['output_dir'])
        output_dir.mkdir(parents=True, exist_ok=True)

        LOGGER.info('Starting slope temporal feature pipeline.')
        series = self.loader.load(
            self._resolve_path(input_config['los']['directory']),
            str(input_config['los']['filename_pattern']),
        )
        mask = self._load_mask(
            self._resolve_path(static_config['tsf_mask']),
            series.data.shape[1:],
            series.profile,
        )
        tsf_mask = mask.astype(bool, copy=True)
        mask = self._include_stable_reference(mask, static_config, series.profile)
        masked_data = apply_mask(series.data, mask)
        stable_diagnostics, masked_data = self._stable_reference(
            masked_data,
            static_config,
            tsf_mask,
        )
        base_stacks = self._build_base_feature_stacks(
            masked_data,
            series.dates,
            result_config,
        )
        temporal_features = self.extractor.compute(
            base_stacks,
            series.dates,
            result_config,
        )
        temporal_features.update(
            self._build_current_features(base_stacks, result_config),
        )
        temporal_features.update(
            self._build_calendar_features(
                dates=series.dates,
                spatial_shape=masked_data.shape[1:],
                mask=mask,
                result_config=result_config,
            ),
        )
        temporal_features = handle_missing_values(
            temporal_features,
            self.config.get('preprocessing', {}).get('missing_values'),
            mask,
        )
        temporal_features = transform_outliers(
            temporal_features,
            self.config.get('preprocessing', {}).get('outliers'),
        )
        temporal_features = normalize_features(
            temporal_features,
            self.config.get('preprocessing', {}).get('normalization'),
        )
        output_paths = write_feature_rasters(
            features=temporal_features,
            output_dir=output_dir,
            filenames=self._filenames(result_config, temporal_features),
            profile=series.profile,
            raster_format=str(result_config.get('raster_format', 'GTiff')),
            band_names=tuple(
                acquisition_date.isoformat() for acquisition_date in series.dates
            ),
        )
        plot_paths = self._write_summary_plots(
            temporal_features,
            series.dates,
            result_config,
        )
        metadata_path = output_dir / str(result_config['metadata_filename'])
        write_json(
            metadata_path,
            self._build_metadata(
                result_config=result_config,
                base_feature_names=sorted(base_stacks),
                temporal_features=temporal_features,
                output_paths=output_paths,
                input_files=series.source_paths,
                dates=series.dates,
                profile=series.profile,
                plot_paths=plot_paths,
                stable_reference=stable_diagnostics,
            ),
        )

        return {
            'pipeline': 'slope_temporal_features',
            'features': sorted(temporal_features),
            'output_dir': str(output_dir),
            'metadata': str(metadata_path),
            'plots': plot_paths,
        }

    def _write_summary_plots(
        self,
        temporal_features: dict[str, np.ndarray],
        dates: tuple[date, ...],
        result_config: dict[str, object],
    ) -> dict[str, str]:
        """Write one temporal-behaviour graph per temporal feature."""
        plot_config = result_config.get('summary_plots', {})
        if not isinstance(plot_config, dict):
            raise TypeError('temporal_features.summary_plots must be a mapping.')
        if not bool(plot_config.get('enabled', False)):
            return {}
        output_dir = self._resolve_path(
            str(plot_config.get('output_dir', 'results/temporal_features/plots'))
        )
        units = plot_config.get('units', {})
        if not isinstance(units, dict):
            raise TypeError('temporal_features.summary_plots.units must be a mapping.')
        paths: dict[str, str] = {}
        for feature_name, values in temporal_features.items():
            unit = self._temporal_feature_unit(feature_name, units)
            path = output_dir / f'{feature_name}.png'
            save_temporal_feature_summary_plot(
                values,
                dates,
                path,
                feature_name,
                unit=unit,
                dpi=int(plot_config.get('dpi', 200)),
                lower_percentile=float(plot_config.get('lower_percentile', 5.0)),
                upper_percentile=float(plot_config.get('upper_percentile', 95.0)),
                style=(
                    str(plot_config['style'])
                    if plot_config.get('style') is not None
                    else None
                ),
            )
            paths[feature_name] = str(path)
        return paths

    @staticmethod
    def _temporal_feature_unit(
        feature_name: str,
        units: dict[object, object],
    ) -> str:
        """Resolve an exact feature unit or its configured feature-family unit."""
        if feature_name in units:
            return str(units[feature_name])
        for family, unit in units.items():
            family_name = str(family)
            if feature_name == family_name or feature_name.startswith(
                f'{family_name}_'
            ):
                return str(unit)
        return ''

    def _build_base_feature_stacks(
        self,
        data: np.ndarray,
        dates: tuple[date, ...],
        result_config: dict[str, object],
    ) -> dict[str, np.ndarray]:
        configured_features = result_config.get('input_features', ['velocity'])
        if not isinstance(configured_features, list) or not configured_features:
            raise ValueError('temporal_features.input_features must be a list.')

        stacks: dict[str, np.ndarray] = {}
        derivative_method = str(
            result_config.get('derivative_method', 'causal')
        ).lower()
        if derivative_method != 'causal':
            raise ValueError(
                'Only causal derivative_method is supported for cumulative LOS.'
            )
        for feature_name in [str(value) for value in configured_features]:
            if feature_name in {'cumulative_los', 'displacement'}:
                stacks['cumulative_los'] = data.astype(np.float32, copy=True)
            elif feature_name == 'displacement_increment':
                stacks[feature_name] = (
                    SlopeFeatureExtractor.compute_displacement_increment(data)
                )
            elif feature_name == 'velocity':
                stacks[feature_name] = SlopeFeatureExtractor.compute_velocity(
                    data, dates
                )
            elif feature_name == 'acceleration':
                stacks[feature_name] = SlopeFeatureExtractor.compute_acceleration(
                    data, dates
                )
            elif feature_name == 'jerk':
                stacks[feature_name] = SlopeFeatureExtractor.compute_jerk(data, dates)
            else:
                raise ValueError(f'Unsupported temporal input feature: {feature_name}')
        return stacks

    def _include_stable_reference(
        self,
        mask: np.ndarray,
        static_config: dict[str, object],
        profile: RasterProfile,
    ) -> np.ndarray:
        """Retain calibration pixels as well as TSF pixels in engineered features."""
        config = static_config.get('stable_reference', {})
        if not isinstance(config, dict):
            raise TypeError(
                'slope_stability.static.stable_reference must be a mapping.'
            )
        filename = str(config.get('file', 'tsf_stable.tif'))
        path = self._resolve_path(f'static/{filename}')
        if not path.exists():
            return mask
        with rasterio.open(path) as source:
            grid = (source.height, source.width, source.transform, source.crs)
            expected = (profile.height, profile.width, profile.transform, profile.crs)
            if grid != expected:
                raise ValueError(
                    'Stable reference mask grid does not match LOS rasters.'
                )
            values = source.read(1, masked=True).filled(0)
        if not np.all(np.isin(values, [0, 1])):
            raise ValueError('Stable reference mask must be binary (0/1).')
        stable = values == 1
        LOGGER.info(
            'Including %d stable reference pixels outside the TSF in temporal features.',
            np.count_nonzero(stable & ~mask.astype(bool)),
        )
        return mask.astype(bool) | stable

    def _stable_reference(
        self,
        data: np.ndarray,
        static_config: dict[str, object],
        tsf_mask: np.ndarray | None = None,
    ) -> tuple[dict[str, object], np.ndarray]:
        """Optional per-date common-mode correction of cumulative LOS.

        ``stable_reference.common_mode_correction`` subtracts, on every date,
        the median LOS of a reference area from all pixels. The area is set by
        ``stable_reference.common_mode_reference``:

        - ``stable`` (default): pixels of the stable reference mask
          (``stable_reference.file``) outside the TSF.
        - ``tsf``: pixels of the TSF mask. This also removes motion shared by
          the whole TSF (real or atmospheric); results describe motion relative
          to the TSF as a whole.

        Per-date medians and MADs of the stable area are always reported when
        the stable mask exists; LOS is unchanged unless the correction is on.
        """
        config = static_config.get('stable_reference', {})
        if not isinstance(config, dict):
            raise TypeError(
                'slope_stability.static.stable_reference must be a mapping.'
            )
        correction = bool(config.get('common_mode_correction', False))
        reference = str(config.get('common_mode_reference', 'stable')).lower()
        if reference not in ('stable', 'tsf'):
            raise ValueError(
                'stable_reference.common_mode_reference must be stable or tsf.'
            )
        filename = str(config.get('file', 'tsf_stable.tif'))
        path = self._resolve_path(f'static/{filename}')
        stable_mask = None
        if path.exists():
            with rasterio.open(path) as source:
                stable_mask = source.read(1).astype(bool)
            if stable_mask.shape != data.shape[1:]:
                raise ValueError('tsf_stable.tif dimensions do not match LOS rasters.')

        diagnostics: dict[str, object] = {'available': stable_mask is not None}
        if stable_mask is not None:
            medians, mads = self._per_date_median(data, stable_mask)
            diagnostics.update(
                file=str(path),
                per_date_median=medians.tolist(),
                per_date_mad=mads.tolist(),
            )
        diagnostics['common_mode_correction_applied'] = correction
        if not correction:
            return diagnostics, data

        if reference == 'stable':
            if stable_mask is None:
                raise FileNotFoundError(
                    f'common_mode_reference: stable needs the stable mask {path}.'
                )
            area = stable_mask
        else:
            if tsf_mask is None or tsf_mask.shape != data.shape[1:]:
                raise ValueError(
                    'common_mode_reference: tsf needs the TSF mask on the LOS grid.'
                )
            area = tsf_mask.astype(bool)
        medians, mads = self._per_date_median(data, area)
        missing = int(np.count_nonzero(~np.isfinite(medians)))
        if missing:
            LOGGER.warning(
                'Common-mode reference has no valid pixels on %d dates; '
                'those dates become NaN.',
                missing,
            )
        LOGGER.info(
            'Common-mode correction: subtracting the per-date median of %d %s '
            'pixels (median shift std %.3f).',
            int(np.count_nonzero(area)),
            reference,
            float(np.nanstd(medians)),
        )
        diagnostics.update(
            common_mode_reference=reference,
            common_mode_pixel_count=int(np.count_nonzero(area)),
            common_mode_per_date_median=medians.tolist(),
            common_mode_per_date_mad=mads.tolist(),
        )
        corrected = data - medians[:, np.newaxis, np.newaxis]
        return diagnostics, corrected.astype(np.float32, copy=False)

    @staticmethod
    def _per_date_median(
        data: np.ndarray, area: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Per-date median and MAD of finite values inside ``area``."""
        medians = np.full(data.shape[0], np.nan, dtype=np.float64)
        mads = np.full(data.shape[0], np.nan, dtype=np.float64)
        for index, layer in enumerate(data):
            values = layer[area & np.isfinite(layer)]
            if values.size:
                medians[index] = np.median(values)
                mads[index] = np.median(np.abs(values - medians[index]))
        return medians, mads

    def _build_current_features(
        self,
        base_stacks: dict[str, np.ndarray],
        result_config: dict[str, object],
    ) -> dict[str, np.ndarray]:
        """Expose selected current base stacks as unlagged model targets."""
        current_config = result_config.get('current', {})
        if not isinstance(current_config, dict):
            raise TypeError('temporal_features.current must be a mapping.')
        if not bool(current_config.get('enabled', False)):
            return {}
        configured = current_config.get('features', [])
        if not isinstance(configured, list) or not configured:
            raise ValueError(
                'temporal_features.current.features must be a non-empty list.'
            )
        suffix = str(current_config.get('suffix', 'current')).strip()
        if not suffix:
            raise ValueError('temporal_features.current.suffix must not be empty.')
        names = [str(value) for value in configured]
        missing = [name for name in names if name not in base_stacks]
        if missing:
            raise ValueError(
                'Current feature requested without a configured base stack: '
                + ', '.join(missing)
            )
        return {f'{name}_{suffix}': base_stacks[name].copy() for name in names}

    def _build_calendar_features(
        self,
        dates: tuple[date, ...],
        spatial_shape: tuple[int, int],
        mask: np.ndarray,
        result_config: dict[str, object],
    ) -> dict[str, np.ndarray]:
        """Create date-only annual seasonal feature stacks.

        The values depend solely on the acquisition date, so they are available
        at inference time and do not leak observations from the future.  Each
        one-dimensional calendar signal is broadcast over the TSF raster grid.

        Args:
            dates: Acquisition dates ordered along the temporal axis.
            spatial_shape: Raster height and width.
            mask: TSF mask aligned with the raster grid.
            result_config: Temporal-feature configuration section.

        Returns:
            Mapping of configured calendar feature names to stacks with shape
            ``(time, height, width)``.

        Raises:
            ValueError: If the calendar configuration is invalid.
        """
        calendar_config = result_config.get('calendar', {})
        if not isinstance(calendar_config, dict):
            raise TypeError('temporal_features.calendar must be a mapping.')
        if not bool(calendar_config.get('enabled', False)):
            return {}

        configured_features = calendar_config.get('features', [])
        if not isinstance(configured_features, list) or not configured_features:
            raise ValueError(
                'temporal_features.calendar.features must be a non-empty list '
                'when calendar features are enabled.',
            )

        period_days = calendar_config.get('annual_period_days')
        if not isinstance(period_days, (int, float)) or period_days <= 0:
            raise ValueError(
                'temporal_features.calendar.annual_period_days must be positive.',
            )

        requested_features = [str(feature) for feature in configured_features]
        supported_features = {'annual_sin', 'annual_cos'}
        unsupported = set(requested_features) - supported_features
        if unsupported:
            raise ValueError(
                f'Unsupported calendar feature(s): {", ".join(sorted(unsupported))}.',
            )

        day_of_year = np.asarray(
            [acquisition_date.timetuple().tm_yday for acquisition_date in dates],
            dtype=np.float64,
        )
        phase = 2.0 * np.pi * (day_of_year - 1.0) / float(period_days)
        feature_values = {
            'annual_sin': np.sin(phase),
            'annual_cos': np.cos(phase),
        }
        tsf_mask = mask.astype(bool, copy=False)
        if tsf_mask.shape != spatial_shape:
            raise ValueError('TSF mask shape does not match the feature grid.')

        features: dict[str, np.ndarray] = {}
        for feature_name in requested_features:
            values = np.broadcast_to(
                feature_values[feature_name][:, np.newaxis, np.newaxis],
                (len(dates), *spatial_shape),
            )
            features[feature_name] = np.where(
                tsf_mask[np.newaxis, :, :],
                values,
                np.nan,
            ).astype(np.float32)
        return features

    def _filenames(
        self,
        result_config: dict[str, object],
        temporal_features: dict[str, np.ndarray],
    ) -> dict[str, str]:
        configured = result_config.get('filenames', {})
        if configured and not isinstance(configured, dict):
            raise TypeError('Temporal feature filenames must be a mapping.')
        filenames = {name: f'{name}.tif' for name in temporal_features}
        filenames.update({str(key): str(value) for key, value in configured.items()})
        return filenames

    def _load_config(self, config_path: Path) -> dict[str, Any]:
        if not config_path.exists():
            raise FileNotFoundError(f'Config file does not exist: {config_path}')
        with config_path.open('r', encoding='utf-8') as file:
            config = yaml.safe_load(file)
        if not isinstance(config, dict):
            raise TypeError('DAG config must be a mapping.')
        return config

    def _scenario_config(self) -> dict[str, Any]:
        try:
            scenario_config = self.config['slope_stability']
        except KeyError as exc:
            raise KeyError(
                'Missing slope_stability section in config.yaml.',
            ) from exc
        if not isinstance(scenario_config, dict):
            raise TypeError('slope_stability config must be a mapping.')
        return scenario_config

    def _create_loader(self) -> Sentinel1LOSLoader:
        plugin = PLUGIN_REGISTRY.create('sentinel1_los_loader')
        if not isinstance(plugin, Sentinel1LOSLoader):
            raise TypeError('sentinel1_los_loader plugin has invalid type.')
        return plugin

    def _create_extractor(self) -> TemporalFeatureExtractor:
        plugin = PLUGIN_REGISTRY.create('temporal_feature_extractor')
        if not isinstance(plugin, TemporalFeatureExtractor):
            raise TypeError('temporal_feature_extractor plugin has invalid type.')
        return plugin

    def _resolve_path(self, value: str) -> Path:
        path = Path(value).expanduser()
        if path.is_absolute():
            return path
        return (self.project_dir / path).resolve()

    def _project_dir(self) -> Path:
        project_dir = self.config.get('project_dir')
        if not isinstance(project_dir, str) or not project_dir.strip():
            raise KeyError('Missing required project_dir in config.yaml.')
        return Path(project_dir).expanduser().resolve()

    @staticmethod
    def _load_mask(
        mask_path: Path,
        expected_shape: tuple[int, int],
        profile: RasterProfile,
    ) -> np.ndarray:
        return load_tsf_mask(mask_path, expected_shape, profile)

    def _build_metadata(
        self,
        result_config: dict[str, object],
        base_feature_names: list[str],
        temporal_features: dict[str, np.ndarray],
        output_paths: dict[str, str],
        input_files: tuple[Path, ...],
        dates: tuple[date, ...],
        profile: RasterProfile,
        plot_paths: dict[str, str],
        stable_reference: dict[str, object],
    ) -> dict[str, object]:
        return {
            'feature_names': sorted(temporal_features),
            'base_feature_names': base_feature_names,
            'acquisition_dates': [
                acquisition_date.isoformat() for acquisition_date in dates
            ],
            'creation_date': datetime.now(tz=UTC).isoformat(),
            'processing_parameters': result_config,
            'normalization': self.config.get('preprocessing', {}).get(
                'normalization', {'enabled': False}
            ),
            'missing_values': self.config.get('preprocessing', {}).get(
                'missing_values', {'enabled': False}
            ),
            'outliers': self.config.get('preprocessing', {}).get(
                'outliers', {'enabled': False}
            ),
            'input_files': [str(path) for path in input_files],
            'output_files': output_paths,
            'plot_files': plot_paths,
            'stable_reference_diagnostics': stable_reference,
            'spatial_reference': str(profile.crs),
            'statistics': {
                feature_name: feature_statistics(values)
                for feature_name, values in temporal_features.items()
            },
        }
