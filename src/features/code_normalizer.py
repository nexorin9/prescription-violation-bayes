"""Code normalization utilities for standardizing medical codes.

Provides functions to normalize and standardize various medical codes
from different coding systems used in Chinese hospitals.
"""

import re
from typing import Optional, Tuple


class CodeNormalizer:
    """Normalizer for medical codes.

    Handles normalization of:
    - ICD-10 codes (with and without dots)
    - Drug ATC codes
    - Insurance codes
    - Internal hospital codes
    """

    @staticmethod
    def normalize_icd10(code: str) -> str:
        """Normalize ICD-10 code by removing dots and uppercasing.

        Examples:
            'e11.0' -> 'E110'
            'i10' -> 'I10'
            'J18.9' -> 'J189'
        """
        if not code:
            return ''
        # Remove dots and uppercase
        normalized = code.replace('.', '').upper()
        # Validate format (letter + digits)
        if not re.match(r'^[A-Z]\d{2}(\d)?$', normalized):
            return normalized  # Return as-is if doesn't match pattern
        return normalized

    @staticmethod
    def normalize_atc(code: str) -> str:
        """Normalize ATC drug code to standard format.

        Examples:
            'N02BE01' -> 'N02BE01'
            'n02be01' -> 'N02BE01'
        """
        if not code:
            return ''
        return code.upper().strip()

    @staticmethod
    def normalize_insurance_code(code: str) -> str:
        """Normalize medical insurance code.

        Examples:
            'A001' -> 'A001'
            'a001' -> 'A001'
        """
        if not code:
            return ''
        return code.upper().strip()

    @staticmethod
    def extract_icd_category(code: str) -> Optional[str]:
        """Extract the category (first 3 chars) from ICD code.

        Examples:
            'E110' -> 'E11'
            'I10' -> 'I10'
            'J189' -> 'J18'
        """
        if not code:
            return None
        normalized = CodeNormalizer.normalize_icd10(code)
        if len(normalized) >= 3:
            return normalized[:3]
        return normalized

    @staticmethod
    def extract_atc_class(code: str) -> str:
        """Extract ATC classification (first character).

        Examples:
            'N02BE01' -> 'N'
            'J01DD04' -> 'J'
        """
        if not code:
            return ''
        code = CodeNormalizer.normalize_atc(code)
        return code[0] if code else ''

    @staticmethod
    def is_chronic_disease_code(code: str) -> bool:
        """Check if an ICD code represents a chronic disease.

        Common chronic disease prefixes:
        - E11: Type 2 diabetes
        - I10: Essential hypertension
        - I25: Chronic ischemic heart disease
        - N18: Chronic kidney disease
        - M10: Gout
        """
        category = CodeNormalizer.extract_icd_category(code)
        if not category:
            return False
        chronic_prefixes = {'E11', 'I10', 'I25', 'N18', 'M10'}
        return category in chronic_prefixes

    @staticmethod
    def is_infectious_disease_code(code: str) -> bool:
        """Check if an ICD code represents an infectious disease."""
        category = CodeNormalizer.extract_icd_category(code)
        if not category:
            return False
        infectious_prefixes = {'A00', 'A01', 'A09', 'B01', 'B05', 'B15', 'B16', 'J06', 'J11', 'J12', 'J18'}
        return category in infectious_prefixes

    @staticmethod
    def parse_dosage_unit(unit_str: str) -> Tuple[str, float]:
        """Parse dosage unit string and return standardized unit and multiplier.

        Examples:
            'mg' -> ('mg', 1.0)
            'g' -> ('mg', 1000.0)
            'IU' -> ('IU', 1.0)
            '万IU' -> ('IU', 10000.0)
        """
        if not unit_str:
            return ('mg', 1.0)

        unit_str = unit_str.strip()

        # Handle Chinese units
        if unit_str in ('克', 'g', 'G'):
            return ('mg', 1000.0)
        elif unit_str in ('毫克', 'mg', 'MG'):
            return ('mg', 1.0)
        elif unit_str in ('微克', 'ug', 'μg', 'UG'):
            return ('mg', 0.001)
        elif unit_str in ('千克', 'kg', 'KG'):
            return ('mg', 1000000.0)

        # Handle IU units
        if '万IU' in unit_str or '万IU' in unit_str:
            return ('IU', 10000.0)
        elif 'IU' in unit_str or 'iu' in unit_str:
            return ('IU', 1.0)

        # Handle other units
        if unit_str in ('ml', 'ML', '毫升'):
            return ('ml', 1.0)
        elif unit_str in ('L', '升'):
            return ('ml', 1000.0)

        return (unit_str, 1.0)


def normalize_code(code: str, code_type: str = 'icd10') -> str:
    """Convenience function to normalize a code based on type.

    Args:
        code: The code to normalize
        code_type: One of 'icd10', 'atc', 'insurance'

    Returns:
        Normalized code string
    """
    normalizer = CodeNormalizer()
    if code_type == 'icd10':
        return normalizer.normalize_icd10(code)
    elif code_type == 'atc':
        return normalizer.normalize_atc(code)
    elif code_type == 'insurance':
        return normalizer.normalize_insurance_code(code)
    return code


def get_code_category(code: str, code_type: str = 'icd10') -> Optional[str]:
    """Convenience function to extract category from a code.

    Args:
        code: The code
        code_type: One of 'icd10', 'atc'

    Returns:
        Category string or None
    """
    normalizer = CodeNormalizer()
    if code_type == 'icd10':
        return normalizer.extract_icd_category(code)
    elif code_type == 'atc':
        return normalizer.extract_atc_class(code)
    return None