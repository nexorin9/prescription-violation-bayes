"""Prescription feature extraction module.

Extracts features from prescription data for Bayesian model training:
- Drug features (codes, names, counts)
- Dosage features (amounts, unit conversions)
- Route features (administration routes)
- Diagnosis features (ICD codes)
- Patient features (age, gender, type)
"""

import json
from typing import Dict, List, Any, Optional, Tuple
from collections import Counter

from ..data.prescription_parser import Prescription, PrescriptionDrug


# ============================================================================
# Feature encoding mappings (used for categorical feature encoding)
# ============================================================================

# Drug route encoding
ROUTE_MAPPING = {
    '口服': 0,
    '静滴': 1,
    '静推': 2,
    '肌注': 3,
    '皮下': 4,
    '外用': 5,
    '含服': 6,
    '雾化吸入': 7,
    '其他': 8,
}

# Patient type encoding
PATIENT_TYPE_MAPPING = {
    'outpatient': 0,
    'inpatient': 1,
    'emergency': 2,
}

# Gender encoding
GENDER_MAPPING = {
    'M': 0,
    'F': 1,
}

# Frequency encoding
FREQUENCY_MAPPING = {
    'QD': 0,   # 每日一次
    'BID': 1,  # 每日两次
    'TID': 2,  # 每日三次
    'QID': 3,  # 每日四次
    'Q12H': 4, # 每12小时一次
    'Q8H': 5,  # 每8小时一次
    'Q6H': 6,  # 每6小时一次
    'Q4H': 7,  # 每4小时一次
    'PRN': 8,  # 按需
    'QN': 9,   # 每晚一次
    'Q2W': 10, # 每两周一次
}

# Drug ATC classification prefixes (first 3 characters of ATC code)
ATC_CLASS_MAPPING = {
    'A': 0,   # 消化系统/代谢类
    'B': 1,   # 血液系统
    'C': 2,   # 心血管系统
    'D': 3,   # 皮肤科
    'G': 4,   # 泌尿生殖系统
    'H': 5,   # 激素类
    'J': 6,   # 抗感染类
    'L': 7,   # 抗肿瘤
    'M': 8,   # 肌肉骨骼系统
    'N': 9,   # 神经系统
    'P': 10,  # 寄生虫
    'R': 11,  # 呼吸系统
    'S': 12,  # 感觉器官
    'V': 13,  # 其他
}


# ============================================================================
# Feature extraction functions
# ============================================================================

def extract_drug_features(prescription: Prescription) -> Dict[str, Any]:
    """Extract drug-related features from a prescription.

    Features include:
    - drug_count: number of drugs in prescription
    - drug_codes: list of drug ATC codes
    - drug_atc_classes: set of ATC class prefixes
    - has_duplicate_drug: whether same drug appears multiple times
    - drug_names: list of drug names
    - drug_code_set: unique drug codes
    """
    drug_codes = prescription.get_drug_codes()
    drug_names = [d.drug_name for d in prescription.drugs]
    atc_classes = set()
    for code in drug_codes:
        if code:
            atc_classes.add(code[0] if code[0] in ATC_CLASS_MAPPING else 'V')

    code_counts = Counter(drug_codes)

    return {
        'drug_count': len(drug_codes),
        'drug_codes': drug_codes,
        'drug_atc_classes': list(atc_classes),
        'has_duplicate_drug': any(count > 1 for count in code_counts.values()),
        'drug_names': drug_names,
        'drug_code_set': list(set(drug_codes)),
        'drug_code_counts': dict(code_counts),
        'atc_class_count': len(atc_classes),
    }


def extract_dosage_features(prescription: Prescription) -> Dict[str, Any]:
    """Extract dosage-related features from a prescription.

    Features include:
    - total_dosage: sum of all drug dosages
    - dosage_per_drug: average dosage per drug
    - max_single_dosage: maximum single drug dosage
    - min_single_dosage: minimum single drug dosage
    - dosage_std: standard deviation of dosages
    - has_high_dosage: whether any drug exceeds common thresholds
    - unit_diversity: number of different units used
    - total_daily_doses: estimated daily doses based on frequency
    """
    if not prescription.drugs:
        return {
            'total_dosage': 0.0,
            'dosage_per_drug': 0.0,
            'max_single_dosage': 0.0,
            'min_single_dosage': 0.0,
            'dosage_std': 0.0,
            'has_high_dosage': False,
            'unit_diversity': 0,
            'total_daily_doses': 0,
        }

    dosages = [d.dosage for d in prescription.drugs]
    units = [d.unit for d in prescription.drugs]
    total = sum(dosages)
    mean_dosage = total / len(dosages)

    # Calculate standard deviation
    variance = sum((d - mean_dosage) ** 2 for d in dosages) / len(dosages)
    std = variance ** 0.5

    # Frequency multipliers for daily dose estimation
    freq_multiplier = {
        'QD': 1, 'BID': 2, 'TID': 3, 'QID': 4,
        'Q12H': 2, 'Q8H': 3, 'Q6H': 4, 'Q4H': 6,
        'PRN': 2, 'QN': 1, 'Q2W': 0.07,
    }

    daily_doses = 0
    for drug in prescription.drugs:
        mult = freq_multiplier.get(drug.frequency, 1)
        daily_doses += drug.dosage * mult

    # High dosage threshold (arbitrary, can be adjusted based on domain knowledge)
    high_threshold = 1000.0  # mg or IU depending on drug

    return {
        'total_dosage': total,
        'dosage_per_drug': mean_dosage,
        'max_single_dosage': max(dosages),
        'min_single_dosage': min(dosages),
        'dosage_std': std,
        'has_high_dosage': any(d > high_threshold for d in dosages),
        'unit_diversity': len(set(units)),
        'total_daily_doses': daily_doses,
        'dosage_range': max(dosages) - min(dosages),
    }


def extract_route_features(prescription: Prescription) -> Dict[str, Any]:
    """Extract route/administration features from a prescription.

    Features include:
    - route_distribution: count of each route type
    - has_iv_route: whether any IV administration (静滴/静推)
    - has_injection: whether any injection route
    - route_diversity: number of different routes used
    - routes_list: list of all routes
    """
    routes = [d.route for d in prescription.drugs]
    route_counts = Counter(routes)

    iv_routes = {'静滴', '静推'}
    injection_routes = {'肌注', '皮下', '静滴', '静推'}

    return {
        'route_distribution': dict(route_counts),
        'has_iv_route': any(r in iv_routes for r in routes),
        'has_injection': any(r in injection_routes for r in routes),
        'route_diversity': len(set(routes)),
        'routes_list': routes,
        'is_all_oral': all(r == '口服' for r in routes),
        'is_all_topical': all(r in {'外用', '含服'} for r in routes),
    }


def extract_diagnosis_features(prescription: Prescription) -> Dict[str, Any]:
    """Extract diagnosis-related features from a prescription.

    Features include:
    - diagnosis_count: number of diagnoses
    - diagnosis_codes: list of ICD-like codes
    - diagnosis_code_prefixes: first 3 chars of codes
    - has_chronic_diagnosis: whether contains chronic disease codes
    - diagnosis_categories: categorized by system (digestive, cardiovascular, etc.)
    """
    codes = prescription.diagnosis_codes
    code_prefixes = [c[:3] if c else '' for c in codes]

    # Chronic disease prefixes (common chronic conditions in Chinese HIS)
    chronic_prefixes = {'E11', 'I10', 'I25', 'N18', 'M10'}

    return {
        'diagnosis_count': len(codes),
        'diagnosis_codes': codes,
        'diagnosis_code_prefixes': code_prefixes,
        'has_chronic_diagnosis': any(p[:3] in chronic_prefixes for p in code_prefixes if p),
        'has_multiple_diagnoses': len(codes) > 1,
        'diagnosis_name_count': len(prescription.diagnosis_names),
    }


def extract_patient_features(prescription: Prescription) -> Dict[str, Any]:
    """Extract patient-related features from a prescription.

    Features include:
    - patient_age: patient age
    - patient_gender: encoded gender
    - patient_type: encoded patient type
    - is_elderly: age >= 65
    - is_pediatric: age < 18
    - is_adult: age 18-64
    - is_emergency: emergency patient type
    - is_inpatient: inpatient type
    """
    age = prescription.patient_age

    return {
        'patient_age': age,
        'patient_gender': prescription.patient_gender,
        'patient_type': prescription.patient_type,
        'is_elderly': age >= 65,
        'is_pediatric': age < 18,
        'is_adult': 18 <= age < 65,
        'is_emergency': prescription.patient_type == 'emergency',
        'is_inpatient': prescription.patient_type == 'inpatient',
        'is_outpatient': prescription.patient_type == 'outpatient',
        'age_group': _get_age_group(age),
    }


def _get_age_group(age: int) -> str:
    """Get age group category."""
    if age < 18:
        return 'pediatric'
    elif age < 65:
        return 'adult'
    else:
        return 'elderly'


def encode_categorical(value: str, mapping: Dict[str, int]) -> int:
    """Encode a categorical value using a predefined mapping.

    Args:
        value: The categorical value to encode
        mapping: Dictionary mapping categories to integer indices

    Returns:
        Encoded integer, or -1 if not found in mapping
    """
    return mapping.get(value, -1)


def encode_prescription(prescription: Prescription) -> List[float]:
    """Encode a prescription into a feature vector for model input.

    The feature vector includes:
    - Patient features (5 dims)
    - Drug count features (3 dims)
    - Dosage features (6 dims)
    - Route features (4 dims)
    - Diagnosis features (4 dims)
    - Drug interaction features (2 dims)

    Total: 24 dimensions

    Returns:
        List of float features suitable for sklearn input
    """
    features = []

    # Patient features (5)
    patient_feats = extract_patient_features(prescription)
    features.append(float(patient_feats['patient_age']))
    features.append(float(encode_categorical(patient_feats['patient_gender'], GENDER_MAPPING)))
    features.append(float(encode_categorical(patient_feats['patient_type'], PATIENT_TYPE_MAPPING)))
    features.append(1.0 if patient_feats['is_elderly'] else 0.0)
    features.append(1.0 if patient_feats['is_pediatric'] else 0.0)

    # Drug features (3)
    drug_feats = extract_drug_features(prescription)
    features.append(float(drug_feats['drug_count']))
    features.append(float(drug_feats['atc_class_count']))
    features.append(1.0 if drug_feats['has_duplicate_drug'] else 0.0)

    # Dosage features (6)
    dosage_feats = extract_dosage_features(prescription)
    features.append(float(dosage_feats['total_dosage']))
    features.append(float(dosage_feats['dosage_per_drug']))
    features.append(float(dosage_feats['max_single_dosage']))
    features.append(float(dosage_feats['dosage_std']))
    features.append(1.0 if dosage_feats['has_high_dosage'] else 0.0)
    features.append(float(dosage_feats['unit_diversity']))

    # Route features (4)
    route_feats = extract_route_features(prescription)
    features.append(float(route_feats['route_diversity']))
    features.append(1.0 if route_feats['has_iv_route'] else 0.0)
    features.append(1.0 if route_feats['has_injection'] else 0.0)
    features.append(1.0 if route_feats['is_all_oral'] else 0.0)

    # Diagnosis features (4)
    diag_feats = extract_diagnosis_features(prescription)
    features.append(float(diag_feats['diagnosis_count']))
    features.append(1.0 if diag_feats['has_chronic_diagnosis'] else 0.0)
    features.append(1.0 if diag_feats['has_multiple_diagnoses'] else 0.0)
    features.append(float(diag_feats['diagnosis_name_count']))

    # Drug interaction approximation (2) - based on drug count and route
    # More drugs + IV route = higher interaction risk
    interaction_risk = drug_feats['drug_count'] * (1.5 if route_feats['has_iv_route'] else 1.0)
    features.append(float(interaction_risk))
    features.append(float(route_feats['route_diversity'] * drug_feats['drug_count']))

    return features


class PrescriptionFeatureExtractor:
    """Feature extractor for prescription data.

    Provides a unified interface for extracting features from prescriptions,
    with support for both individual feature extraction and full vector encoding.
    """

    def __init__(self, config_dir: str = "config"):
        self.config_dir = config_dir
        self._feature_names = [
            # Patient (5)
            'patient_age', 'gender_encoded', 'patient_type_encoded', 'is_elderly', 'is_pediatric',
            # Drug (3)
            'drug_count', 'atc_class_count', 'has_duplicate_drug',
            # Dosage (6)
            'total_dosage', 'dosage_per_drug', 'max_single_dosage', 'dosage_std',
            'has_high_dosage', 'unit_diversity',
            # Route (4)
            'route_diversity', 'has_iv_route', 'has_injection', 'is_all_oral',
            # Diagnosis (4)
            'diagnosis_count', 'has_chronic_diagnosis', 'has_multiple_diagnoses', 'diagnosis_name_count',
            # Interaction (2)
            'interaction_risk', 'route_drug_interaction',
        ]
        assert len(self._feature_names) == 24, f"Expected 24 features, got {len(self._feature_names)}"

    def extract_all(self, prescription: Prescription) -> Dict[str, Any]:
        """Extract all features from a prescription as a dictionary."""
        result = {}

        # Patient features
        patient_feats = extract_patient_features(prescription)
        for key, value in patient_feats.items():
            result[f'patient_{key}'] = value

        # Drug features
        drug_feats = extract_drug_features(prescription)
        for key, value in drug_feats.items():
            result[f'drug_{key}'] = value

        # Dosage features
        dosage_feats = extract_dosage_features(prescription)
        for key, value in dosage_feats.items():
            result[f'dosage_{key}'] = value

        # Route features
        route_feats = extract_route_features(prescription)
        for key, value in route_feats.items():
            result[f'route_{key}'] = value

        # Diagnosis features
        diag_feats = extract_diagnosis_features(prescription)
        for key, value in diag_feats.items():
            result[f'diagnosis_{key}'] = value

        return result

    def extract_vector(self, prescription: Prescription) -> List[float]:
        """Encode prescription as feature vector."""
        return encode_prescription(prescription)

    def extract_matrix(self, prescriptions: List[Prescription]) -> List[List[float]]:
        """Encode multiple prescriptions as feature matrix."""
        return [self.extract_vector(p) for p in prescriptions]

    def get_feature_names(self) -> List[str]:
        """Get the names of features in the encoded vector."""
        return self._feature_names.copy()

    def to_dict(self, prescription: Prescription) -> Dict[str, float]:
        """Convert feature vector to dictionary with named features."""
        vector = self.extract_vector(prescription)
        return dict(zip(self._feature_names, vector))
