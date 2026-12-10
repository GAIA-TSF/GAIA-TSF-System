"""UTM output grid: built from the processing AOI, not from the TSF polygon."""

from unittest.mock import Mock

import numpy as np
import pytest
from pyproj import Transformer
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Polygon, box

from lib.exceptions import GaiaConfigError
from subsystems.dpr.preprocessing_pipelines.sentinel1 import Sentinel1Pipeline

# ~9 x 11 km in UTM 29N
AOI = box(-7.15, 37.55, -7.05, 37.65)
UTM = 32629
# 1 km x 1 km TSF around the AOI centre
_CX, _CY = Transformer.from_crs(4326, UTM, always_xy=True).transform(
    *AOI.centroid.coords[0]
)
TSF = box(_CX - 500, _CY - 500, _CX + 500, _CY + 500)


@pytest.fixture
def pipeline(tmp_path):
    p = Sentinel1Pipeline()
    p._configure()
    p._config = {'aoi': AOI, 'result_dir': tmp_path, 'tsf_aoi_buffer_m': 2000.0}
    p.sbas = Mock()
    return p


def write_tsf(path, geometry, crs=UTM):
    import geopandas as gpd

    gpd.GeoDataFrame(geometry=[geometry], crs=crs).to_file(path)
    return path


def write_wgs84_product(path, value=5.0):
    """A 0.001° EPSG:4326 raster covering the whole AOI."""
    minx, miny, maxx, maxy = AOI.bounds
    res = 0.001
    width, height = round((maxx - minx) / res), round((maxy - miny) / res)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        'w',
        driver='GTiff',
        width=width,
        height=height,
        count=1,
        dtype='float32',
        crs='EPSG:4326',
        transform=from_origin(minx, maxy, res, res),
        nodata=np.nan,
    ) as dst:
        dst.write(np.full((height, width), value, dtype='float32'), 1)


def test_grid_covers_aoi_and_is_snapped(pipeline):
    grid = pipeline._target_grid(AOI, UTM)
    left, bottom, right, top = grid['bounds']
    assert grid['crs'].to_epsg() == UTM
    assert all(v % 10 == 0 for v in grid['bounds'])
    assert grid['width'] * 10 == right - left
    assert grid['height'] * 10 == top - bottom
    # far larger than the 1 km TSF
    assert right - left > 8000 and top - bottom > 10000


def test_grid_requires_projected_crs(pipeline):
    with pytest.raises(GaiaConfigError, match='projected'):
        pipeline._target_grid(AOI, 4326)


def test_tsf_mask_uses_aoi_grid_without_nodata(pipeline, tmp_path):
    grid = pipeline._target_grid(AOI, UTM)
    path = pipeline._rasterize_tsf_mask(
        write_tsf(tmp_path / 'tsf.gpkg', TSF), UTM, grid
    )
    with rasterio.open(path) as src:
        assert src.nodata is None
        assert (src.width, src.height) == (grid['width'], grid['height'])
        assert src.transform == grid['transform']
        mask = src.read(1)
    assert set(np.unique(mask)) == {0, 1}
    # 1 km x 1 km TSF at 10 m
    assert mask.sum() == pytest.approx(100 * 100, rel=0.05)


def test_tsf_too_close_to_aoi_edge_fails(pipeline, tmp_path):
    grid = pipeline._target_grid(AOI, UTM)
    left, bottom, _, _ = grid['bounds']
    edge = box(left + 500, bottom + 500, left + 1500, bottom + 1500)
    with pytest.raises(GaiaConfigError, match='tsf_aoi_buffer_m'):
        pipeline._rasterize_tsf_mask(write_tsf(tmp_path / 'tsf.gpkg', edge), UTM, grid)


def test_tsf_mask_crs_must_match(pipeline, tmp_path):
    grid = pipeline._target_grid(AOI, UTM)
    path = write_tsf(tmp_path / 'tsf.gpkg', TSF, crs=32630)
    with pytest.raises(GaiaConfigError, match='differs from config CRS'):
        pipeline._rasterize_tsf_mask(path, UTM, grid)


def test_reprojection_keeps_off_tsf_pixels(pipeline, tmp_path):
    for name in ('los_cumulative', 'los_incremental', 'displacements'):
        write_wgs84_product(tmp_path / name / f'{name}_20200101.tif')
    grid = pipeline._target_grid(AOI, UTM)
    mask_path = pipeline._rasterize_tsf_mask(
        write_tsf(tmp_path / 'tsf.gpkg', TSF), UTM, grid
    )
    pipeline._reproject_raster(tmp_path, UTM, grid)
    with rasterio.open(mask_path) as src:
        tsf = src.read(1) == 1
    with rasterio.open(tmp_path / 'displacements_utm/displacements_20200101.tif') as src:
        assert src.crs.to_epsg() == UTM
        assert src.transform == grid['transform']
        data = src.read(1, masked=True)
    valid = ~np.ma.getmaskarray(data)
    # pixels outside the TSF are kept, far more of them than inside
    assert valid[~tsf].sum() > 10 * valid[tsf].sum()
    assert valid[tsf].all()
    np.testing.assert_allclose(data.compressed(), 5.0)


def test_tsf_margin_uses_aoi_polygon_not_bbox(pipeline, tmp_path):
    # Triangle with the same bounding box as AOI: its diagonal passes ~1 km
    # from the TSF, which is ~4 km from every bounding-box side.
    minx, miny, maxx, maxy = (v + 0.012 for v in AOI.bounds)
    shifted = Polygon([(minx, miny), (maxx, miny), (minx, maxy)])
    pipeline._config['aoi'] = shifted
    grid = pipeline._target_grid(shifted, UTM)
    with pytest.raises(GaiaConfigError, match='tsf_aoi_buffer_m'):
        pipeline._rasterize_tsf_mask(write_tsf(tmp_path / 'tsf.gpkg', TSF), UTM, grid)
