from unittest.mock import Mock
from types import SimpleNamespace

import pytest

from lib.exceptions import GaiaConfigError
from subsystems.dpr.base_pipeline import BasePipeline


def validate(params, values):
    pipeline = SimpleNamespace(metadata={'params': params}, _config=values, logger=Mock())
    BasePipeline._check_config(pipeline)
    return pipeline._config


def test_absent_optional_fields_become_none():
    assert validate({'reference': {'dtype': str, 'required': False},
                     'crs': {'dtype': int, 'required': False}}, {}) == {'reference': None, 'crs': None}


def test_optional_type_is_still_checked():
    with pytest.raises(GaiaConfigError):
        validate({'crs': {'dtype': int, 'required': False}}, {'crs': '4326'})


def test_missing_required_parameter_still_fails():
    with pytest.raises(GaiaConfigError):
        validate({'datadir': {'dtype': str}}, {})


def test_defaults_and_explicit_optional_values():
    params = {'enabled': {'dtype': bool, 'default': False}, 'crs': {'dtype': int, 'required': False}}
    assert validate(params, {'crs': 4326}) == {'enabled': False, 'crs': 4326}
    assert validate(params, {'crs': None}) == {'enabled': False, 'crs': None}
