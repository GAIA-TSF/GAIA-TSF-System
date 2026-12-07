from datetime import date

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from subsystems.dag.pipelines.slope_eda_pipeline import SlopeEDAPipeline
from subsystems.dag.utils.raster import RasterProfile, apply_mask
from subsystems.dag.utils.statistics import time_series_statistics


def test_eda_statistics_exclude_mask_background_and_nodata(tmp_path):
    path = tmp_path / 'tsf_mask.tif'
    transform = from_origin(0, 20, 10, 10)
    with rasterio.open(
        path,
        'w',
        driver='GTiff',
        width=2,
        height=2,
        count=1,
        dtype='float32',
        crs='EPSG:32633',
        transform=transform,
        nodata=-9999,
    ) as source:
        source.write(np.array([[1, 0], [-9999, np.nan]], dtype='float32'), 1)
    profile = RasterProfile('EPSG:32633', transform, 2, 2, 'float32', -9999)
    pipeline = SlopeEDAPipeline.__new__(SlopeEDAPipeline)
    mask = pipeline._load_mask(path, (2, 2), profile)
    data = np.array([[[2, 100], [200, 300]], [[4, 400], [500, 600]]])
    statistics = time_series_statistics(
        apply_mask(data, mask),
        (date(2020, 1, 1), date(2020, 1, 2)),
        2,
    )
    assert statistics['overall']['overall_mean'] == 3
    assert statistics['overall']['global_max'] == 4
    assert sum(statistics['overall']['global_histogram']['counts']) == 2
    assert statistics['per_acquisition']['2020-01-01']['mean'] == 2

    shifted = RasterProfile(
        profile.crs,
        from_origin(10, 20, 10, 10),
        2,
        2,
        'float32',
        -9999,
    )
    with pytest.raises(ValueError, match='grid does not match'):
        pipeline._load_mask(path, (2, 2), shifted)


def test_pixel_time_series_plot_and_export(tmp_path):
    import json

    import pandas as pd

    transform = from_origin(100, 200, 10, 10)
    profile = RasterProfile('EPSG:32633', transform, 3, 2, 'float32', None)
    mask = np.array([[True, True, False], [True, False, False]])
    data = np.full((3, 2, 3), 99.0)
    data[:, 0, 0] = [0.0, -1.0, -2.0]
    data[:, 0, 1] = [0.0, -3.0, np.nan]
    data[:, 1, 0] = [np.nan, np.nan, np.nan]  # no data: excluded
    data = apply_mask(data, mask)
    dates = (date(2020, 1, 1), date(2020, 1, 13), date(2020, 1, 25))
    pipeline = SlopeEDAPipeline.__new__(SlopeEDAPipeline)
    paths = pipeline._write_pixel_time_series(
        data,
        mask,
        dates,
        profile,
        {
            'dpi': 50,
            'pixel_time_series': {'enabled': True, 'median_smoothing': 3},
        },
        tmp_path,
    )
    assert set(paths) == {'plot', 'pixels_csv', 'median_csv', 'metadata'}
    pixels = pd.read_csv(paths['pixels_csv'])
    assert list(pixels['series_id']) == [0, 1]
    assert pixels.loc[0, 'x'] == 105 and pixels.loc[0, 'y'] == 195
    assert pixels.loc[1, '2020-01-13'] == -3.0
    assert np.isnan(pixels.loc[1, '2020-01-25'])
    median = pd.read_csv(paths['median_csv'])
    np.testing.assert_allclose(median['median'], [0.0, -2.0, -2.0])
    np.testing.assert_allclose(median['median_ma3'], [-1.0, -4.0 / 3.0, -2.0], atol=1e-4)
    assert list(median['valid_count']) == [2, 2, 1]
    assert json.loads(open(paths['metadata']).read())['pixel_count'] == 2
    assert (tmp_path / 'pixel_time_series.png').stat().st_size > 0


def test_pixel_time_series_disabled_by_default(tmp_path):
    pipeline = SlopeEDAPipeline.__new__(SlopeEDAPipeline)
    assert pipeline._write_pixel_time_series(
        np.zeros((1, 1, 1)), np.ones((1, 1), bool), (date(2020, 1, 1),), None, {}, tmp_path
    ) == {}


def test_pixel_time_series_relative_to_first(tmp_path):
    import pandas as pd

    profile = RasterProfile('EPSG:32633', from_origin(0, 20, 10, 10), 2, 1, 'float32', None)
    mask = np.array([[True, True]])
    data = np.array([[[5.0, np.nan]], [[3.0, 10.0]], [[1.0, 7.0]]])
    dates = (date(2020, 1, 1), date(2020, 1, 13), date(2020, 1, 25))
    paths = SlopeEDAPipeline.__new__(SlopeEDAPipeline)._write_pixel_time_series(
        data,
        mask,
        dates,
        profile,
        {'pixel_time_series': {'enabled': True, 'relative_to_first': True, 'plot': False}},
        tmp_path,
    )
    pixels = pd.read_csv(paths['pixels_csv'])
    np.testing.assert_allclose(pixels.loc[0, ['2020-01-01', '2020-01-13', '2020-01-25']], [0, -2, -4])
    # The second pixel starts at its own first valid date.
    assert np.isnan(pixels.loc[1, '2020-01-01'])
    np.testing.assert_allclose(pixels.loc[1, ['2020-01-13', '2020-01-25']], [0, -3])
    median = pd.read_csv(paths['median_csv'])
    np.testing.assert_allclose(median['median'], [0.0, -1.0, -3.5])
