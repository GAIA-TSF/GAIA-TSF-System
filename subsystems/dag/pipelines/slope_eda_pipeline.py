"""Configuration-driven exploratory analysis pipeline for Sentinel-1 LOS."""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

import subsystems.dag.plugins  # noqa: F401
from subsystems.dag.core.interfaces import Pipeline
from subsystems.dag.core.registry import PLUGIN_REGISTRY
from subsystems.dag.plugins.eda.slope_eda import SlopeEDA, SlopeEDAResult
from subsystems.dag.plugins.ingestion.sentinel1_loader import Sentinel1LOSLoader
from subsystems.dag.utils.plotting import save_pixel_time_series_plot
from subsystems.dag.utils.raster import (
    RasterProfile,
    apply_mask,
    load_tsf_mask,
    write_single_band_raster,
)

LOGGER = logging.getLogger(__name__)


class SlopeEDAPipeline(Pipeline):
    """Scenario 1 pipeline for Sentinel-1 LOS EDA."""

    def __init__(self, config_path: Path) -> None:
        self.config_path = config_path
        self.config = self._load_config(config_path)
        self.project_dir = self._project_dir()
        self.loader = self._create_loader()
        self.eda = self._create_eda()

    def run(self) -> dict[str, Any]:
        """Run the Sentinel-1 LOS EDA pipeline."""
        scenario_config = self._scenario_config()
        input_config = scenario_config['inputs']
        static_config = scenario_config['static']
        result_config = scenario_config['results']['eda']

        los_dir = self._resolve_path(input_config['los']['directory'])
        mask_path = self._resolve_path(static_config['tsf_mask'])
        output_dir = self._resolve_path(result_config['output_dir'])
        filename_pattern = str(input_config['los']['filename_pattern'])

        LOGGER.info('Starting slope EDA pipeline.')
        series = self.loader.load(los_dir, filename_pattern)
        mask = self._load_mask(mask_path, series.data.shape[1:], series.profile)
        masked_data = apply_mask(series.data, mask)

        result = self.eda.run(
            data=masked_data,
            dates=series.dates,
            output_dir=output_dir,
            options=result_config,
        )
        self._write_map_outputs(result, result_config, output_dir, series.profile)
        pixel_outputs = self._write_pixel_time_series(
            masked_data,
            mask,
            series.dates,
            series.profile,
            result_config,
            output_dir,
        )

        return {
            'pipeline': 'slope_eda',
            'acquisitions': len(series.dates),
            'output_dir': str(output_dir),
            'statistics': str(result.paths.statistics),
            'pixel_time_series': pixel_outputs,
        }

    def _write_pixel_time_series(
        self,
        data: np.ndarray,
        mask: np.ndarray,
        dates: tuple[date, ...],
        profile: RasterProfile,
        result_config: dict[str, Any],
        output_dir: Path,
    ) -> dict[str, str]:
        """Plot every TSF pixel's LOS series with the median; export the data.

        The median, quartiles and count are over all TSF pixels with a finite
        value on each date. The plot draws at most ``max_lines`` pixels (a
        reproducible random sample) so large masks stay readable; the export
        always holds every pixel.
        """
        config = result_config.get('pixel_time_series', {})
        if not isinstance(config, dict):
            raise TypeError('eda.pixel_time_series must be a mapping.')
        if not bool(config.get('enabled', False)):
            return {}
        filenames = {
            'plot': 'pixel_time_series.png',
            'pixels_csv': 'pixel_time_series.csv',
            'median_csv': 'median_time_series.csv',
            'metadata': 'pixel_time_series.json',
            **(config.get('filenames') or {}),
        }
        rows, cols = np.nonzero(mask.astype(bool))
        values = data[:, rows, cols].T.astype(np.float64)  # (pixels, time)
        keep = np.any(np.isfinite(values), axis=1)
        rows, cols, values = rows[keep], cols[keep], values[keep]
        if values.size == 0:
            raise ValueError('No TSF pixel has a finite LOS value.')
        relative = bool(config.get('relative_to_first', False))
        if relative:
            # Shift each pixel to 0 at its own first valid acquisition.
            first = np.argmax(np.isfinite(values), axis=1)
            values = values - values[np.arange(len(values)), first][:, None]
        iso = [value.isoformat() for value in dates]
        with np.errstate(all='ignore'):
            median = np.nanmedian(values, axis=0)
            q25, q75 = np.nanpercentile(values, [25, 75], axis=0)
        count = np.isfinite(values).sum(axis=0)
        window = int(config.get('median_smoothing', 1))
        if window < 1:
            raise ValueError('eda.pixel_time_series.median_smoothing must be >= 1.')
        smoothed = (
            pd.Series(median).rolling(window, center=True, min_periods=1).mean()
        ).to_numpy()
        units = str(config.get('units', 'mm'))

        paths: dict[str, str] = {}
        output_dir.mkdir(parents=True, exist_ok=True)
        if bool(config.get('plot', True)):
            max_lines = config.get('max_lines', 500)
            drawn = np.arange(len(values))
            if max_lines is not None and len(values) > int(max_lines):
                drawn = np.sort(
                    np.random.default_rng(int(config.get('random_seed', 42))).choice(
                        len(values), size=int(max_lines), replace=False
                    )
                )
            path = output_dir / str(filenames['plot'])
            save_pixel_time_series_plot(
                dates,
                values[drawn],
                smoothed,
                path,
                dpi=int(result_config.get('dpi', 300)),
                style=result_config.get('style'),
                median_label=(
                    f'Median of {len(values)} TSF pixels'
                    + (f' (MA={window})' if window > 1 else '')
                ),
                title=config.get('title'),
                ylabel=(
                    f'LOS displacement ({units})'
                    + (', relative to first date' if relative else '')
                ),
                ylim=config.get('ylim'),
                line_alpha=float(config.get('line_alpha', 0.25)),
            )
            paths['plot'] = str(path)

        if bool(config.get('export', True)):
            transform = profile.transform
            x, y = transform * (cols + 0.5, rows + 0.5)
            pixels = pd.DataFrame(values, columns=iso)
            pixels.insert(0, 'y', y)
            pixels.insert(0, 'x', x)
            pixels.insert(0, 'col', cols)
            pixels.insert(0, 'row', rows)
            pixels.insert(0, 'series_id', rows.astype(np.int64) * profile.width + cols)
            path = output_dir / str(filenames['pixels_csv'])
            pixels.to_csv(path, index=False, float_format='%.4f')
            paths['pixels_csv'] = str(path)
            path = output_dir / str(filenames['median_csv'])
            pd.DataFrame(
                {
                    'date': iso,
                    'median': median,
                    f'median_ma{window}': smoothed,
                    'q25': q25,
                    'q75': q75,
                    'valid_count': count,
                }
            ).to_csv(path, index=False, float_format='%.4f')
            paths['median_csv'] = str(path)
            path = output_dir / str(filenames['metadata'])
            path.write_text(
                json.dumps(
                    {
                        'description': (
                            'LOS time series of every TSF-mask pixel with a finite '
                            'value; median/quartiles per date over those pixels.'
                        ),
                        'units': units,
                        'pixel_count': int(len(values)),
                        'acquisition_dates': iso,
                        'crs': str(profile.crs),
                        'transform': list(tuple(transform)[:6]),
                        'width': int(profile.width),
                        'height': int(profile.height),
                        'columns': {
                            'series_id': 'row * width + col on the LOS grid',
                            'row, col': 'grid indices',
                            'x, y': 'pixel centre in crs',
                            '<date>': (
                                f'LOS displacement in {units}'
                                + (
                                    ', relative to the pixel\'s first valid date'
                                    if relative
                                    else ''
                                )
                                + '; empty = no data'
                            ),
                        },
                        'median_smoothing': window,
                        'relative_to_first': relative,
                        'files': paths,
                    },
                    indent=2,
                ),
                encoding='utf-8',
            )
            paths['metadata'] = str(path)
        LOGGER.info('Pixel time series of %d TSF pixels written.', len(values))
        return paths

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

    def _create_eda(self) -> SlopeEDA:
        plugin = PLUGIN_REGISTRY.create('slope_eda')
        if not isinstance(plugin, SlopeEDA):
            raise TypeError('slope_eda plugin has invalid type.')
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

    def _write_map_outputs(
        self,
        result: SlopeEDAResult,
        result_config: dict[str, Any],
        output_dir: Path,
        profile: object,
    ) -> None:
        filenames = result_config['filenames']
        if not isinstance(filenames, dict):
            raise TypeError('EDA filenames configuration must be a mapping.')
        raster_format = str(result_config.get('raster_format', 'GTiff'))
        write_single_band_raster(
            output_dir / str(filenames['mean_map']),
            result.mean_map,
            profile,
            driver=raster_format,
        )
        write_single_band_raster(
            output_dir / str(filenames['std_map']),
            result.std_map,
            profile,
            driver=raster_format,
        )
