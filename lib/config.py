from typing import Any, Dict, List
from logging import LoggerAdapter

import yaml
import tempfile
from pathlib import Path

from shapely import wkt
from shapely.errors import ShapelyError
from shapely.geometry.base import BaseGeometry
from shapely.geometry import box
from osgeo import gdal, osr

gdal.UseExceptions()

from lib.exceptions import GaiaConfigError


class ConfigReader(dict):
    def __init__(self, config_path: str):
        """Initialize config reader.

        :param str config_path: path to config file
        """
        self.config_path = Path(config_path)
        super().__init__()

        with open(self.config_path, 'r', encoding='utf-8') as f:
            _config = yaml.safe_load(f)
            self.update(_config)

        self._root = None  # used by __getattr__

    def __getattr__(self, item: str):
        """
        Return a configuration value using attribute-style access.

        The value is retrieved either from the top-level mapping or from the
        configured root section. Dictionary values are automatically wrapped
        into a configuration object.

        :param item: Name of the configuration key.
        :type item: str

        :returns: Configuration value associated with ``item``.
        :rtype: Any

        :raises GaiaConfigError: If the requested key does not exist.
        """
        try:
            if self._root is None:
                value = self[item]
            else:
                # if requesting the root node itself (e.g. cfg.project) return
                # the root mapping; otherwise return the key inside the root.
                if item == self._root:
                    value = self[self._root]
                else:
                    value = self[self._root][item]
        except KeyError:
            raise GaiaConfigError(item, None)

        return self._wrap(value)

    def _wrap(self, value: str):
        """
        Recursively wrap dictionary values into ``ConfigNode`` instances.

        Dictionaries are converted to ``ConfigNode`` objects to enable
        attribute-style access. Lists are processed recursively so that any
        nested dictionaries they contain are wrapped as well. All other
        values are returned unchanged.

        :param value: Value to wrap.
        :type value: Any

        :returns: Wrapped value.
        :rtype: Any
        """
        if isinstance(value, dict):
            # pass directory of the YAML config so ConfigNode can resolve
            # relative filesystem references (e.g. './...') when accessed.
            return ConfigNode(value, base_path=self.config_path.parent)
        if isinstance(value, list):
            return [self._wrap(v) for v in value]
        return value


class ConfigNode(dict):
    """
    Dictionary wrapper providing attribute-style access to configuration
    values.

    Nested dictionaries are automatically converted to ``ConfigNode``
    instances, allowing recursive access using dot notation. Lists are
    processed so that any dictionary elements they contain are wrapped as
    ``ConfigNode`` objects as well.

    Example::

        cfg = ConfigNode({"database": {"host": "localhost"}})
        cfg.database.host  # returns "localhost"
    """

    def __init__(self, *args, base_path: Path | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._base_path = base_path

    def __getattr__(self, item: str):
        """
        Return a configuration value using attribute-style access.

        Nested dictionaries are automatically wrapped into
        ``ConfigNode`` instances. Lists are traversed and any dictionary
        elements are wrapped as well.

        :param item: Name of the configuration key.
        :type item: str

        :returns: Configuration value associated with ``item``.
        :rtype: Any

        :raises GaiaConfigError: If the requested key does not exist.
        """
        try:
            value = self[item]
        except KeyError:
            raise GaiaConfigError(item, None)

        if isinstance(value, str) and self._base_path is not None:
            path = Path(value)
            if not path.is_absolute():
                resolved_path = (self._base_path / path).resolve()
                if value.startswith('./') or resolved_path.exists():
                    return resolved_path

        if isinstance(value, dict):
            return ConfigNode(value, base_path=self._base_path)
        if isinstance(value, list):
            return [
                ConfigNode(v, base_path=self._base_path) if isinstance(v, dict) else v
                for v in value
            ]
        return value


class YamlValidator:
    def __init__(self, required_options):
        """Initialize YamlValidator.

        :param dict required_options: required options to be validated
        """
        self.required_options = required_options

    def validate(self, config: Dict[str, Any]) -> List[str]:
        """
        Validates YAML dictionary against required_options schema.

        :param Dict[str, Any] config: YAML directory

        :returns list: list of error messages. Empty list = valid.
        """
        self.errors = []
        self._validate_recursive(
            schema=self.required_options, data=config, path='', errors=self.errors
        )
        return self.errors

    def _validate_recursive(
        self, schema: Dict[str, Any], data: Dict[str, Any], path: str, errors: List[str]
    ):
        """
        Recursively validate a configuration dictionary against a required schema.

        The method traverses the provided ``schema`` and verifies that required
        keys exist in ``data``. Nested dictionaries are validated recursively.
        Validation errors are appended to the ``errors`` list instead of raising
        exceptions.

        Validation rules:

        - Missing required keys are reported.
        - Nested dictionaries are validated recursively.
        - If a schema value is ``None``, only key existence is checked.
        - Other schema values may represent additional type or semantic
          constraints enforced by the caller. Currently only WKT is checked.

        :param Dict[str, Any] schema: Dictionary defining required keys and nested structure.

        :param Dict[str, Any] data: Configuration dictionary being validated.

        :param str path: Dot-delimited path of the current validation context,
                 used for error reporting.

        :param List[str] errors: Mutable list used to collect validation error messages.

        :returns: None. Validation errors are accumulated in ``errors``.
        :rtype: None
        """
        for key, opt in schema.items():
            current_path = f'{path}.{key}' if path else key

            # check key
            if key not in data:
                errors.append(f"Missing required key: '{current_path}'")
                continue

            value = data[key]

            # if nested structure is required
            if isinstance(opt, dict):
                if not isinstance(value, dict):
                    errors.append(f"Key '{current_path}' must be a dictionary.")
                else:
                    self._validate_recursive(opt, value, current_path, errors)

            # opt == None -> only check existence
            if value is None:
                errors.append(f"Key '{current_path}' must not be None.")
            if key == 'aoi':
                if Path(self.config_path.parent / value).exists() is False:
                    errors.append(f"AOI '{current_path}' not found.")
                else:
                    if self._is_valid_geom(self.aoi()) is False:
                        errors.append(f"Geometry in '{current_path}' is not valid.")

    @staticmethod
    def _is_valid_geom(geom: BaseGeometry) -> bool:
        """Check WKT by shapely if it's valid.

        :param BaseGeometry geom: geometry to be validated

        :return: validity flag (True/False)
        :rtype: bool
        """
        try:
            return geom.is_valid
        except (ShapelyError, TypeError):
            return False

    def is_valid(self):
        """Check if config is valid.

        Rules to be checked:
         - No required options are missing
         - Geom WKT valid

        :return: True when config is valid otherwise False
        :rtype: bool
        """
        return len(self.errors) < 1


class ProjectConfigReader(ConfigReader, YamlValidator):
    # path of the first project configuration read in this process,
    # used by GaiaBase as a fallback when no project path is given
    _default_path: Path | None = None

    def __init__(self, config_path: str | Path, logger: LoggerAdapter | None = None):
        """Initialize project config reader.

        Raise GaiaConfigError when project definition is not valid.

        :param str config_path: path to config file
        :param LoggerAdapter logger: logger to be used or None
        """
        ConfigReader.__init__(self, config_path)
        self._logger = logger
        YamlValidator.__init__(self, {'project': {'name': None, 'aoi': None}})

        self.validate(dict(self))
        if self.is_valid() is False:
            raise GaiaConfigError(
                f'{config_path}: {";".join(self.errors)}', self._logger
            )

        self._root = 'project'  # used by __getattr__

        if ProjectConfigReader._default_path is None:
            ProjectConfigReader._default_path = self.config_path.resolve()

    @classmethod
    def default_path(cls) -> Path | None:
        """Get path of the first project configuration read in this process.

        :return: path to project configuration file or None
        :rtype: pathlib.Path
        """
        return ProjectConfigReader._default_path

    @classmethod
    def reset_default_path(cls):
        """Forget the default project configuration path."""
        ProjectConfigReader._default_path = None

    def aoi(self, target_epsg: int = 4326, roi: bool = False) -> BaseGeometry:
        """
        Get the area of interest (AOI) as a Shapely geometry in the specified CRS.

        The resulting geometry is reprojected to the requested coordinate reference
        system. By default, the full AOI geometry is returned. If ``roi`` is True,
        the bounding box (envelope) of the AOI is returned instead.

        :param target_epsg: EPSG code of the target coordinate reference system
                            (default is 4326, WGS84).
        :type target_epsg: int

        :param roi: If True, return the bounding box (bbox) of the AOI;
                    otherwise return the full AOI geometry.
        :type roi: bool

        :return: Area of interest as a Shapely geometry in the target CRS.
        :rtype: BaseGeometry
        """
        file_path = self.config_path.parent / self['project']['aoi']
        ds = gdal.OpenEx(file_path, gdal.OF_VECTOR)
        layer = ds.GetLayer(0)

        if layer.GetFeatureCount() > 1:
            raise GaiaConfigError('AOI: Only one feature expected', self._logger)

        srs = layer.GetSpatialRef()
        target_srs = osr.SpatialReference()
        target_srs.ImportFromEPSG(target_epsg)
        target_srs.SetAxisMappingStrategy(
            osr.OAMS_TRADITIONAL_GIS_ORDER
        )  # EODAG expects long, lat
        transform = None
        if not srs.IsSame(target_srs):
            transform = osr.CoordinateTransformation(srs, target_srs)

        feature = layer.GetNextFeature()
        if feature is None:
            ds = None
            raise GaiaConfigError('No features found', self._logger)

        geom = feature.GetGeometryRef().Clone()
        if transform is not None:
            geom.Transform(transform)

        aoi_geom = wkt.loads(geom.ExportToWkt())

        ds = None
        if roi:
            return box(*aoi_geom.bounds)

        return aoi_geom

    def data_dir(self):
        """
        Get the data directory for the project.

        The directory is created if it does not already exist.

        :return: Path to the project data directory.
        :rtype: pathlib.Path
        """
        root_dir = SettingsReader()['storage']['data_dir']

        project_dir = Path(root_dir, self.site_id)
        if not project_dir.exists():
            project_dir.mkdir()

        return project_dir


class SettingsReader(ConfigReader, YamlValidator):
    """Get internal settings.

    By default the system settings (``config.yaml`` in the repository root) are
    read; ``config_path`` selects another internal settings file instead, e.g.
    a subsystem tool configuration.
    """

    def __init__(self, config_path: str | Path | None = None):
        """Initialize settings reader.

        :param config_path: path to settings file, None for system settings
        """
        if config_path is None:
            ConfigReader.__init__(self, Path(__file__).parent.parent / 'config.yaml')
            YamlValidator.__init__(self, {'storage': {'data_dir': None}})
        else:
            ConfigReader.__init__(self, config_path)
            YamlValidator.__init__(self, {})

        self.validate(dict(self))

    def temp_file(self, extension: str | None = None) -> Path:
        """
        Create a temporary file in the configured temporary directory.

        The file is created under the ``tmp`` subdirectory of the configured
        data storage location. The returned path includes the requested file
        extension.

        :param extension: File extension including the leading dot
        (e.g. ``'.json'`` or ``'.tif'``) or ``None``.
        :type extension: str

        :returns: Path to the temporary file.
        :rtype: Path
        """
        temp_dir = Path(SettingsReader()['storage']['data_dir']) / 'tmp'
        if not temp_dir.exists():
            temp_dir.mkdir()
        return Path(tempfile.NamedTemporaryFile(dir=temp_dir, suffix=extension).name)
