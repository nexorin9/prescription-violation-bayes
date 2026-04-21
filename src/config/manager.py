"""Configuration manager for Prescription Violation System.

This module provides centralized configuration management for:
- Rule paths and rule engine settings
- Model paths and prediction thresholds
- Output format configuration
- Logging settings
- API settings

Usage:
    from src.config import ConfigManager

    # Initialize with default paths
    config = ConfigManager()

    # Or specify custom paths
    config = ConfigManager(
        config_dir="/path/to/config",
        data_dir="/path/to/data",
        model_dir="/path/to/model"
    )

    # Load configuration
    config.load()

    # Access configuration values
    model_path = config.get_model_config()['model_path']
    threshold = config.get_model_config()['thresholds']['high_risk_probability']

    # Get rule configuration
    rule_config = config.get_rule_config()

    # Update and save configuration
    config.set('model.thresholds.high_risk_probability', 0.6)
    config.save()

    # Get nested value with dot notation
    value = config.get('api.host', default='localhost')
"""

import os
import yaml
from pathlib import Path
from typing import Any, Dict, Optional, Union
from dataclasses import dataclass, field


@dataclass
class AppConfig:
    """Application-level configuration."""
    name: str = "prescription-violation-bayes"
    version: str = "1.0.0"
    description: str = ""


@dataclass
class ModelConfig:
    """Model configuration."""
    model_path: str = "model/prescription_model.pkl"
    scaler_path: str = "model/prescription_model_scaler.pkl"
    feature_encoder_path: str = "model/feature_encoder.pkl"
    thresholds: Dict[str, Any] = field(default_factory=lambda: {
        'high_risk_probability': 0.5,
        'critical_severity': 'critical'
    })
    behavior: Dict[str, Any] = field(default_factory=lambda: {
        'skip_advice_on_error': True,
        'use_scaler': True
    })


@dataclass
class RulesConfig:
    """Rule engine configuration."""
    config_dir: str = "config"
    rule_files: Dict[str, str] = field(default_factory=lambda: {
        'medical_rules': 'config/medical_rules.yaml',
        'drug_interactions': 'config/drug_interactions.yaml',
        'dosage_limits': 'config/dosage_limits.yaml'
    })
    behavior: Dict[str, Any] = field(default_factory=lambda: {
        'stop_on_first_critical': False,
        'include_warnings': True
    })


@dataclass
class DataConfig:
    """Data directories and formats configuration."""
    data_dir: str = "data"
    examples_dir: str = "data/examples"
    output_dir: str = "data/output"
    input_formats: list = field(default_factory=lambda: ["json", "csv"])
    output: Dict[str, Any] = field(default_factory=lambda: {
        'default_format': 'json',
        'include_timestamp': True,
        'pretty_print': True
    })


@dataclass
class LoggingConfig:
    """Logging configuration."""
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file: Dict[str, Any] = field(default_factory=lambda: {
        'enabled': True,
        'path': 'logs/app.log',
        'max_bytes': 10485760,
        'backup_count': 5
    })
    console: Dict[str, Any] = field(default_factory=lambda: {
        'enabled': True,
        'colorize': True
    })


@dataclass
class APIConfig:
    """FastAPI server configuration."""
    host: str = "0.0.0.0"
    port: int = 8000
    reload: bool = False
    workers: int = 1
    cors: Dict[str, Any] = field(default_factory=lambda: {
        'enabled': True,
        'origins': ['*']
    })


@dataclass
class CLIConfig:
    """CLI output configuration."""
    output: Dict[str, Any] = field(default_factory=lambda: {
        'colorize': True,
        'show_timestamp': False,
        'verbose': False,
        'show_probability_bar': True
    })
    reports: Dict[str, Any] = field(default_factory=lambda: {
        'html_template': 'templates/report_template.html',
        'export_formats': ['json', 'html', 'cli']
    })


@dataclass
class ComplianceConfig:
    """Compliance advisor configuration."""
    counterfactual: Dict[str, Any] = field(default_factory=lambda: {
        'max_candidates': 100,
        'min_probability_improvement': 0.1
    })
    advice: Dict[str, Any] = field(default_factory=lambda: {
        'max_suggestions': 5,
        'include_alternatives': True,
        'explain_reasoning': True
    })


@dataclass
class PerformanceConfig:
    """Performance settings."""
    parallel: Dict[str, Any] = field(default_factory=lambda: {
        'enabled': False,
        'max_workers': 4
    })
    cache: Dict[str, Any] = field(default_factory=lambda: {
        'enabled': True,
        'ttl': 3600
    })


@dataclass
class DevelopmentConfig:
    """Development settings."""
    debug: bool = False
    trace_errors: bool = True
    log_sql: bool = False


class ConfigManager:
    """Centralized configuration manager.

    Handles loading, saving, and accessing configuration from YAML files
    and provides dot-notation access to nested configuration values.

    Attributes:
        config_dir: Path to configuration directory
        data_dir: Path to data directory
        model_dir: Path to model directory
        config_file: Path to main app config file
    """

    DEFAULT_CONFIG_FILE = "config/app_config.yaml"

    def __init__(
        self,
        config_dir: Optional[str] = None,
        data_dir: Optional[str] = None,
        model_dir: Optional[str] = None,
        config_file: Optional[str] = None
    ):
        """Initialize configuration manager.

        Args:
            config_dir: Path to configuration directory (default: config/)
            data_dir: Path to data directory (default: data/)
            model_dir: Path to model directory (default: model/)
            config_file: Path to main config file (default: config/app_config.yaml)
        """
        # Determine base directory (parent of src/)
        src_dir = Path(__file__).parent
        project_root = src_dir.parent

        self.config_dir = Path(config_dir) if config_dir else project_root / "config"
        self.data_dir = Path(data_dir) if data_dir else project_root / "data"
        self.model_dir = Path(model_dir) if model_dir else project_root / "model"
        self.config_file = Path(config_file) if config_file else self.config_dir / "app_config.yaml"

        # Raw configuration data
        self._config: Dict[str, Any] = {}
        self._loaded: bool = False

        # Configuration sections
        self.app: Optional[AppConfig] = None
        self.model: Optional[ModelConfig] = None
        self.rules: Optional[RulesConfig] = None
        self.data: Optional[DataConfig] = None
        self.logging: Optional[LoggingConfig] = None
        self.api: Optional[APIConfig] = None
        self.cli: Optional[CLIConfig] = None
        self.compliance: Optional[ComplianceConfig] = None
        self.performance: Optional[PerformanceConfig] = None
        self.development: Optional[DevelopmentConfig] = None

    def load(self, config_file: Optional[str] = None) -> bool:
        """Load configuration from YAML file.

        Args:
            config_file: Optional path to config file (overrides default)

        Returns:
            True if loaded successfully, False otherwise
        """
        if config_file:
            self.config_file = Path(config_file)

        if not self.config_file.exists():
            print(f"Warning: Config file not found at {self.config_file}, using defaults")
            self._load_defaults()
            return False

        try:
            with open(self.config_file, 'r', encoding='utf-8') as f:
                self._config = yaml.safe_load(f) or {}

            self._parse_config()
            self._loaded = True
            return True
        except Exception as e:
            print(f"Error loading config: {e}")
            self._load_defaults()
            return False

    def _load_defaults(self) -> None:
        """Load default configuration values."""
        self._config = {
            'app': {'name': 'prescription-violation-bayes', 'version': '1.0.0'},
            'model': {
                'model_path': 'model/prescription_model.pkl',
                'scaler_path': 'model/prescription_model_scaler.pkl',
                'thresholds': {'high_risk_probability': 0.5, 'critical_severity': 'critical'},
                'behavior': {'skip_advice_on_error': True, 'use_scaler': True}
            },
            'rules': {
                'config_dir': 'config',
                'rule_files': {
                    'medical_rules': 'config/medical_rules.yaml',
                    'drug_interactions': 'config/drug_interactions.yaml',
                    'dosage_limits': 'config/dosage_limits.yaml'
                },
                'behavior': {'stop_on_first_critical': False, 'include_warnings': True}
            },
            'data': {
                'data_dir': 'data',
                'examples_dir': 'data/examples',
                'output_dir': 'data/output',
                'input_formats': ['json', 'csv'],
                'output': {'default_format': 'json', 'include_timestamp': True, 'pretty_print': True}
            },
            'logging': {
                'level': 'INFO',
                'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                'file': {'enabled': True, 'path': 'logs/app.log', 'max_bytes': 10485760, 'backup_count': 5},
                'console': {'enabled': True, 'colorize': True}
            },
            'api': {
                'host': '0.0.0.0', 'port': 8000, 'reload': False, 'workers': 1,
                'cors': {'enabled': True, 'origins': ['*']}
            },
            'cli': {
                'output': {'colorize': True, 'show_timestamp': False, 'verbose': False, 'show_probability_bar': True},
                'reports': {'html_template': 'templates/report_template.html', 'export_formats': ['json', 'html', 'cli']}
            },
            'compliance': {
                'counterfactual': {'max_candidates': 100, 'min_probability_improvement': 0.1},
                'advice': {'max_suggestions': 5, 'include_alternatives': True, 'explain_reasoning': True}
            },
            'performance': {
                'parallel': {'enabled': False, 'max_workers': 4},
                'cache': {'enabled': True, 'ttl': 3600}
            },
            'development': {'debug': False, 'trace_errors': True, 'log_sql': False}
        }
        self._parse_config()

    def _parse_config(self) -> None:
        """Parse configuration into dataclass objects."""
        cfg = self._config

        self.app = AppConfig(**cfg.get('app', {}))
        self.model = ModelConfig(**cfg.get('model', {}))
        self.rules = RulesConfig(**cfg.get('rules', {}))
        self.data = DataConfig(**cfg.get('data', {}))
        self.logging = LoggingConfig(**cfg.get('logging', {}))
        self.api = APIConfig(**cfg.get('api', {}))
        self.cli = CLIConfig(**cfg.get('cli', {}))
        self.compliance = ComplianceConfig(**cfg.get('compliance', {}))
        self.performance = PerformanceConfig(**cfg.get('performance', {}))
        self.development = DevelopmentConfig(**cfg.get('development', {}))

    def save(self, config_file: Optional[str] = None) -> bool:
        """Save current configuration to YAML file.

        Args:
            config_file: Optional path to save config (overrides default)

        Returns:
            True if saved successfully, False otherwise
        """
        if config_file:
            self.config_file = Path(config_file)

        # Ensure parent directory exists
        self.config_file.parent.mkdir(parents=True, exist_ok=True)

        try:
            with open(self.config_file, 'w', encoding='utf-8') as f:
                yaml.dump(self._config, f, allow_unicode=True, default_flow_style=False, sort_keys=False)
            return True
        except Exception as e:
            print(f"Error saving config: {e}")
            return False

    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value using dot notation.

        Args:
            key: Configuration key in dot notation (e.g., 'model.thresholds.high_risk_probability')
            default: Default value if key not found

        Returns:
            Configuration value or default
        """
        keys = key.split('.')
        value = self._config

        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
                if value is None:
                    return default
            else:
                return default

        return value if value is not None else default

    def set(self, key: str, value: Any) -> None:
        """Set configuration value using dot notation.

        Args:
            key: Configuration key in dot notation (e.g., 'model.thresholds.high_risk_probability')
            value: Value to set
        """
        keys = key.split('.')
        config = self._config

        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]

        config[keys[-1]] = value

        # Update parsed dataclasses
        self._parse_config()

    def get_model_config(self) -> Dict[str, Any]:
        """Get model configuration as dictionary.

        Returns:
            Model configuration dictionary
        """
        return {
            'model_path': self._resolve_path(self.model.model_path, self.model_dir),
            'scaler_path': self._resolve_path(self.model.scaler_path, self.model_dir),
            'feature_encoder_path': self._resolve_path(self.model.feature_encoder_path, self.model_dir),
            'thresholds': self.model.thresholds,
            'behavior': self.model.behavior,
        }

    def get_rule_config(self) -> Dict[str, Any]:
        """Get rule engine configuration as dictionary.

        Returns:
            Rule engine configuration dictionary
        """
        return {
            'config_dir': self._resolve_path(self.rules.config_dir, self.config_dir),
            'rule_files': {
                name: self._resolve_path(path, self.config_dir)
                for name, path in self.rules.rule_files.items()
            },
            'behavior': self.rules.behavior,
        }

    def get_data_config(self) -> Dict[str, Any]:
        """Get data configuration as dictionary.

        Returns:
            Data configuration dictionary
        """
        return {
            'data_dir': self._resolve_path(self.data.data_dir, self.data_dir.parent),
            'examples_dir': self._resolve_path(self.data.examples_dir, self.data_dir.parent),
            'output_dir': self._resolve_path(self.data.output_dir, self.data_dir.parent),
            'input_formats': self.data.input_formats,
            'output': self.data.output,
        }

    def get_api_config(self) -> Dict[str, Any]:
        """Get API configuration as dictionary.

        Returns:
            API configuration dictionary
        """
        return {
            'host': self.api.host,
            'port': self.api.port,
            'reload': self.api.reload,
            'workers': self.api.workers,
            'cors': self.api.cors,
        }

    def get_logging_config(self) -> Dict[str, Any]:
        """Get logging configuration as dictionary.

        Returns:
            Logging configuration dictionary
        """
        return {
            'level': self.logging.level,
            'format': self.logging.format,
            'file': {
                'enabled': self.logging.file.get('enabled', True),
                'path': self._resolve_path(self.logging.file.get('path', 'logs/app.log'), self.data_dir.parent),
                'max_bytes': self.logging.file.get('max_bytes', 10485760),
                'backup_count': self.logging.file.get('backup_count', 5),
            },
            'console': {
                'enabled': self.logging.console.get('enabled', True),
                'colorize': self.logging.console.get('colorize', True),
            },
        }

    def get_compliance_config(self) -> Dict[str, Any]:
        """Get compliance advisor configuration as dictionary.

        Returns:
            Compliance configuration dictionary
        """
        return {
            'counterfactual': self.compliance.counterfactual,
            'advice': self.compliance.advice,
        }

    def _resolve_path(self, path: str, base_path: Path) -> Path:
        """Resolve relative path to absolute path.

        Args:
            path: Path (may be relative or absolute)
            base_path: Base path for relative resolution

        Returns:
            Resolved absolute path
        """
        p = Path(path)
        if p.is_absolute():
            return p
        return base_path / p

    def is_loaded(self) -> bool:
        """Check if configuration was loaded successfully.

        Returns:
            True if configuration is loaded
        """
        return self._loaded

    def reload(self) -> bool:
        """Reload configuration from file.

        Returns:
            True if reloaded successfully
        """
        return self.load()

    def to_dict(self) -> Dict[str, Any]:
        """Export configuration as dictionary.

        Returns:
            Complete configuration dictionary
        """
        return self._config.copy()


# Global configuration instance
_global_config: Optional[ConfigManager] = None


def load_config(
    config_dir: Optional[str] = None,
    data_dir: Optional[str] = None,
    model_dir: Optional[str] = None
) -> ConfigManager:
    """Load global configuration.

    Args:
        config_dir: Path to configuration directory
        data_dir: Path to data directory
        model_dir: Path to model directory

    Returns:
        ConfigManager instance
    """
    global _global_config
    _global_config = ConfigManager(
        config_dir=config_dir,
        data_dir=data_dir,
        model_dir=model_dir
    )
    _global_config.load()
    return _global_config


def get_config() -> ConfigManager:
    """Get global configuration instance.

    Returns:
        ConfigManager instance (loads default if not yet loaded)
    """
    global _global_config
    if _global_config is None:
        _global_config = load_config()
    return _global_config