"""Report generation modules for prescription violation analysis.

This package provides:
- HTML report generation
- CLI colored output reports
- JSON structured output
"""

from .html_report_generator import HTMLReportGenerator
from .cli_reporter import ColoredReporter
from .json_reporter import JSONReporter, JSONOutputOptions, format_json_output

__all__ = ['HTMLReportGenerator', 'ColoredReporter', 'JSONReporter', 'JSONOutputOptions', 'format_json_output']
