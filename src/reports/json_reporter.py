"""JSON output reporter for prescription violation analysis.

This module provides structured JSON output capabilities for:
- Single prescription prediction results
- Batch prediction results
- Rule checking results
- Model information
"""

import json
from typing import Dict, Any, List, Optional
from dataclasses import dataclass


@dataclass
class JSONOutputOptions:
    """Options for JSON output formatting.

    Attributes:
        indent: Number of spaces for JSON indentation (default: 2)
        ensure_ascii: If True, escape non-ASCII characters
        sort_keys: If True, sort dictionary keys
        include_metadata: Include metadata like timestamp, version
        include_summary: Include summary statistics
        pretty_print: Use pretty printing for better readability
    """
    indent: int = 2
    ensure_ascii: bool = False
    sort_keys: bool = False
    include_metadata: bool = True
    include_summary: bool = True
    pretty_print: bool = True


class JSONReporter:
    """Reporter for generating structured JSON output.

    This class provides methods to format various analysis results
    into standardized JSON output for integration with other systems.
    """

    VERSION = "1.0.0"

    def __init__(self, options: Optional[JSONOutputOptions] = None):
        """Initialize the JSON reporter.

        Args:
            options: Output formatting options.
        """
        self.options = options or JSONOutputOptions()

    def _get_metadata(self) -> Dict[str, Any]:
        """Get metadata for JSON output.

        Returns:
            Dictionary with metadata information.
        """
        from datetime import datetime
        return {
            'version': self.VERSION,
            'generated_at': datetime.now().isoformat(),
            'output_format': 'prescription-violation-analysis',
        }

    def _format_prescription_result(self, result) -> Dict[str, Any]:
        """Format a single prediction result.

        Args:
            result: PredictionResult instance.

        Returns:
            Formatted dictionary.
        """
        output = {
            'prescription_id': result.prescription_id,
            'prediction': {
                'violation_probability': result.violation_probability,
                'normal_probability': result.normal_probability,
                'is_high_risk': result.is_high_risk,
            },
            'rule_violations': {
                'has_violations': result.has_violations,
                'count': len(result.rule_violations),
                'violations': [v.to_dict() for v in result.rule_violations],
            },
            'violation_summary': result.get_violation_summary(),
            'prediction_timestamp': result.prediction_timestamp,
        }

        if result.compliance_report:
            output['compliance_report'] = result.compliance_report.to_dict()

        return output

    def output_prediction_json(
        self,
        result,
        include_metadata: bool = True
    ) -> str:
        """Output single prediction result as JSON.

        Args:
            result: PredictionResult instance.
            include_metadata: Include metadata in output.

        Returns:
            JSON string.
        """
        output = self._format_prescription_result(result)

        if include_metadata and self.options.include_metadata:
            output['_metadata'] = self._get_metadata()

        indent = self.options.indent if self.options.pretty_print else None
        return json.dumps(output, ensure_ascii=self.options.ensure_ascii, indent=indent)

    def output_batch_json(
        self,
        batch_result,
        include_metadata: bool = True
    ) -> str:
        """Output batch prediction results as JSON.

        Args:
            batch_result: BatchPredictionResult instance.
            include_metadata: Include metadata in output.

        Returns:
            JSON string.
        """
        results = [self._format_prescription_result(r) for r in batch_result.results]

        output = {
            'summary': {
                'total_count': batch_result.total_count,
                'high_risk_count': batch_result.high_risk_count,
                'violation_count': batch_result.violation_count,
                'high_risk_rate': batch_result.high_risk_count / batch_result.total_count if batch_result.total_count > 0 else 0,
                'violation_rate': batch_result.violation_count / batch_result.total_count if batch_result.total_count > 0 else 0,
            },
            'results': results,
        }

        if include_metadata and self.options.include_metadata:
            output['_metadata'] = self._get_metadata()

        indent = self.options.indent if self.options.pretty_print else None
        return json.dumps(output, ensure_ascii=self.options.ensure_ascii, indent=indent)

    def output_rule_check_json(
        self,
        violation_set,
        include_metadata: bool = True
    ) -> str:
        """Output rule check results as JSON.

        Args:
            violation_set: ViolationSet instance.
            include_metadata: Include metadata in output.

        Returns:
            JSON string.
        """
        output = violation_set.to_dict()

        if include_metadata and self.options.include_metadata:
            output['_metadata'] = self._get_metadata()

        indent = self.options.indent if self.options.pretty_print else None
        return json.dumps(output, ensure_ascii=self.options.ensure_ascii, indent=indent)

    def output_model_info_json(
        self,
        model_info: Dict[str, Any],
        include_metadata: bool = True
    ) -> str:
        """Output model information as JSON.

        Args:
            model_info: Model information dictionary.
            include_metadata: Include metadata in output.

        Returns:
            JSON string.
        """
        output = {'model_info': model_info}

        if include_metadata and self.options.include_metadata:
            output['_metadata'] = self._get_metadata()

        indent = self.options.indent if self.options.pretty_print else None
        return json.dumps(output, ensure_ascii=self.options.ensure_ascii, indent=indent)

    def output_error_json(
        self,
        error_message: str,
        error_code: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None
    ) -> str:
        """Output error information as JSON.

        Args:
            error_message: Error message.
            error_code: Optional error code.
            details: Optional additional error details.

        Returns:
            JSON string.
        """
        output = {
            'error': {
                'message': error_message,
                'code': error_code,
                'details': details or {},
            }
        }

        if self.options.include_metadata:
            output['_metadata'] = self._get_metadata()

        indent = self.options.indent if self.options.pretty_print else None
        return json.dumps(output, ensure_ascii=self.options.ensure_ascii, indent=indent)

    @staticmethod
    def load_json_schema(schema_path: str) -> Dict[str, Any]:
        """Load JSON schema from file.

        Args:
            schema_path: Path to schema file.

        Returns:
            Schema dictionary.
        """
        try:
            with open(schema_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            return {}
        except json.JSONDecodeError:
            return {}

    def validate_against_schema(self, data: Dict[str, Any], schema: Dict[str, Any]) -> bool:
        """Validate data against JSON schema.

        Note: This is a basic validation. For full JSON Schema validation,
        use the jsonschema package.

        Args:
            data: Data to validate.
            schema: Schema to validate against.

        Returns:
            True if valid, False otherwise.
        """
        if not schema:
            return True

        required_fields = schema.get('required', [])
        for field in required_fields:
            if field not in data:
                return False

        return True


def format_json_output(
    data: Dict[str, Any],
    indent: int = 2,
    ensure_ascii: bool = False
) -> str:
    """Format data as JSON string.

    Args:
        data: Dictionary to format.
        indent: Indentation spaces.
        ensure_ascii: Escape non-ASCII characters.

    Returns:
        Formatted JSON string.
    """
    return json.dumps(data, ensure_ascii=ensure_ascii, indent=indent)


def minify_json(json_str: str) -> str:
    """Minify JSON string (remove whitespace).

    Args:
        json_str: JSON string to minify.

    Returns:
        Minified JSON string.
    """
    return json.dumps(json.loads(json_str), separators=(',', ':'))


def is_valid_json(json_str: str) -> bool:
    """Check if string is valid JSON.

    Args:
        json_str: String to check.

    Returns:
        True if valid JSON, False otherwise.
    """
    try:
        json.loads(json_str)
        return True
    except (json.JSONDecodeError, TypeError):
        return False
