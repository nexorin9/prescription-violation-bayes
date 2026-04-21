#!/usr/bin/env python3
"""Mock prescription data generator for training the Bayesian classifier.

This module generates simulated prescription data with various violation types
for training and testing the prescription violation prediction system.
"""

import csv
import json
import random
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any, Tuple


# Drug catalog with ATC codes
DRUG_CATALOG = [
    # Cardiovascular
    {"code": "C09AA", "name": "培哚普利", "unit": "mg", "std_dose": 4, "category": "ACEI"},
    {"code": "C09BA", "name": "培哚普利利尿剂复方", "unit": "mg", "std_dose": 4, "category": "ACEI+Diuretic"},
    {"code": "C09CA", "name": "缬沙坦", "unit": "mg", "std_dose": 80, "category": "ARB"},
    {"code": "C07AA", "name": "普萘洛尔", "unit": "mg", "std_dose": 10, "category": "BetaBlocker"},
    {"code": "C01AA05", "name": "地高辛", "unit": "mg", "std_dose": 0.125, "category": "CardiacGlycoside"},
    {"code": "C10AA05", "name": "阿托伐他汀", "unit": "mg", "std_dose": 20, "category": "Statin"},
    {"code": "B01AC04", "name": "氯吡格雷", "unit": "mg", "std_dose": 75, "category": "Antiplatelet"},
    {"code": "B01AA", "name": "华法林", "unit": "mg", "std_dose": 2.5, "category": "Anticoagulant"},

    # Diabetes
    {"code": "A10BA02", "name": "二甲双胍", "unit": "mg", "std_dose": 500, "category": "Metformin"},
    {"code": "A10A", "name": "胰岛素", "unit": "IU", "std_dose": 20, "category": "Insulin"},
    {"code": "A10B", "name": "口服降糖药", "unit": "mg", "std_dose": 5, "category": "OHA"},

    # NSAIDs and Pain
    {"code": "M01AB", "name": "双氯芬酸", "unit": "mg", "std_dose": 50, "category": "NSAID"},
    {"code": "M01AC", "name": "萘普生", "unit": "mg", "std_dose": 250, "category": "NSAID"},
    {"code": "M01AE", "name": "布洛芬", "unit": "mg", "std_dose": 200, "category": "NSAID"},
    {"code": "N02BA01", "name": "阿司匹林", "unit": "mg", "std_dose": 100, "category": "NSAID"},
    {"code": "N02BE01", "name": "对乙酰氨基酚", "unit": "mg", "std_dose": 500, "category": "Analgesic"},

    # Antibiotics
    {"code": "J01MA", "name": "左氧氟沙星", "unit": "mg", "std_dose": 500, "category": "Fluoroquinolone"},
    {"code": "J01XD01", "name": "甲硝唑", "unit": "mg", "std_dose": 500, "category": "Antibiotic"},
    {"code": "J01CA04", "name": "阿莫西林", "unit": "mg", "std_dose": 500, "category": "Antibiotic"},

    # Oncology / Immunosuppressant
    {"code": "L01BA01", "name": "甲氨蝶呤", "unit": "mg", "std_dose": 10, "category": "Chemotherapy"},

    # Psychiatric
    {"code": "N05AH03", "name": "奥氮平", "unit": "mg", "std_dose": 5, "category": "Antipsychotic"},

    # Respiratory
    {"code": "R03DA04", "name": "茶碱", "unit": "mg", "std_dose": 100, "category": "Bronchodilator"},
    {"code": "R03AC02", "name": "沙丁胺醇", "unit": "mg", "std_dose": 2, "category": "Bronchodilator"},

    # GI
    {"code": "A02AB", "name": "氢氧化铝", "unit": "mg", "std_dose": 300, "category": "Antacid"},
    {"code": "A02AC", "name": "氢氧化镁", "unit": "mg", "std_dose": 200, "category": "Antacid"},

    # Diuretics
    {"code": "C03AA", "name": "氢氯噻嗪", "unit": "mg", "std_dose": 25, "category": "Thiazide"},
    {"code": "C03EB01", "name": "呋塞米", "unit": "mg", "std_dose": 20, "category": "LoopDiuretic"},

    # Dermatological
    {"code": "D05BB02", "name": "维A酸", "unit": "mg", "std_dose": 10, "category": "Retinoid"},

    # Immunosuppressant
    {"code": "L04AX02", "name": "沙利度胺", "unit": "mg", "std_dose": 50, "category": "Immunosuppressant"},
]

# Diagnosis catalog with ICD-10 codes
DIAGNOSIS_CATALOG = [
    {"code": "I10", "name": "原发性高血压"},
    {"code": "I25.1", "name": "动脉粥样硬化性心脏病"},
    {"code": "E11", "name": "2型糖尿病"},
    {"code": "J45", "name": "支气管哮喘"},
    {"code": "J46", "name": "哮喘持续状态"},
    {"code": "M10", "name": "痛风"},
    {"code": "K25", "name": "胃溃疡"},
    {"code": "K26", "name": "十二指肠溃疡"},
    {"code": "K27", "name": "消化性溃疡"},
    {"code": "K29", "name": "胃炎"},
    {"code": "M54.5", "name": "腰痛"},
    {"code": "M47", "name": "脊椎病"},
    {"code": "I50", "name": "心力衰竭"},
    {"code": "J18", "name": "肺炎"},
    {"code": "J20", "name": "急性支气管炎"},
    {"code": "N18", "name": "慢性肾脏病"},
    {"code": "E78", "name": "高脂血症"},
    {"code": "G43", "name": "偏头痛"},
    {"code": "R51", "name": "头痛"},
    {"code": "R10", "name": "腹痛"},
]

# Departments
DEPARTMENTS = [
    "心内科", "内分泌科", "呼吸科", "消化内科", "神经内科",
    "肾内科", "风湿免疫科", "骨科", "普通外科", "泌尿外科",
    "肿瘤科", "急诊科", "老年科", "儿科", "皮肤科"
]

# Routes
ROUTES = ["口服", "静滴", "静推", "皮下", "肌注", "外用", "雾化吸入", "含服"]

# Frequencies
FREQUENCIES = ["QD", "BID", "TID", "QID", "QN", "Q12H", "Q8H", "PRN"]

# Patient types
PATIENT_TYPES = ["outpatient", "inpatient", "emergency"]


def random_date(start_days_ago: int = 365, end_days_ago: int = 0) -> str:
    """Generate random date within range."""
    start = datetime.now() - timedelta(days=start_days_ago)
    end = datetime.now() - timedelta(days=end_days_ago)
    delta = end - start
    random_days = random.randint(0, delta.days)
    return (start + timedelta(days=random_days)).strftime("%Y-%m-%d")


def generate_patient_id() -> str:
    """Generate patient ID."""
    return f"P{''.join([str(random.randint(0, 9)) for _ in range(8)])}"


def generate_doctor_id() -> str:
    """Generate doctor ID."""
    return f"D{''.join([str(random.randint(0, 9)) for _ in range(6)])}"


def generate_prescription_id() -> str:
    """Generate prescription ID."""
    return f"RX{''.join([str(random.randint(0, 9)) for _ in range(10)])}"


def select_drugs(num_drugs: int = None) -> List[Dict]:
    """Select random drugs from catalog."""
    if num_drugs is None:
        num_drugs = random.randint(1, 5)
    return random.sample(DRUG_CATALOG, min(num_drugs, len(DRUG_CATALOG)))


def select_diagnoses(num_diagnoses: int = None) -> Tuple[List[str], List[str]]:
    """Select random diagnoses from catalog."""
    if num_diagnoses is None:
        num_diagnoses = random.randint(1, 3)
    selected = random.sample(DIAGNOSIS_CATALOG, min(num_diagnoses, len(DIAGNOSIS_CATALOG)))
    return [d["code"] for d in selected], [d["name"] for d in selected]


def generate_prescription_with_violation(violation_type: str) -> Dict[str, Any]:
    """Generate prescription with specific violation type.

    Violation types:
    - DI_001: ACEI + 保钾利尿剂联用 → 高血钾风险
    - DI_002: 华法林 + NSAIDs → 出血风险
    - DI_003: β受体阻滞剂 + 胰岛素 → 低血糖掩盖
    - DI_004: 阿司匹林 + 甲氨蝶呤 → 甲氨蝶呤毒性
    - DI_005: 氟喹诺酮 + 金属离子制剂 → 络合
    - DL_001: 氯吡格雷剂量超75mg
    - DL_002: 二甲双胍剂量超2550mg
    - DL_003: 阿托伐他汀剂量超80mg
    - DL_004: 地高辛剂量超0.25mg
    - RC_001: 胰岛素静脉注射
    - RC_002: 氯化钾静推
    - DD_001: 哮喘用非选择性β阻滞剂
    - DD_002: 痛风用噻嗪类利尿剂
    - DD_003: 消化道出血用NSAIDs
    """
    prescription_id = generate_prescription_id()
    patient_id = generate_patient_id()
    patient_age = random.randint(18, 85)
    patient_gender = random.choice(["M", "F"])
    patient_type = random.choice(PATIENT_TYPES)
    prescription_date = random_date()
    doctor_id = generate_doctor_id()
    department = random.choice(DEPARTMENTS)

    drugs = []
    diagnosis_codes = []
    diagnosis_names = []

    if violation_type == "DI_001":
        # ACEI + 保钾利尿剂
        diagnosis_codes, diagnosis_names = ["I10"], ["原发性高血压"]
        drugs = [
            {"drug_code": "C09AA", "drug_name": "培哚普利", "dosage": 4, "unit": "mg", "route": "口服", "frequency": "QD"},
            {"drug_code": "C09BA", "drug_name": "培哚普利利尿剂复方", "dosage": 4, "unit": "mg", "route": "口服", "frequency": "QD"},
        ]

    elif violation_type == "DI_002":
        # 华法林 + NSAIDs
        diagnosis_codes, diagnosis_names = ["K29"], ["胃炎"]
        drugs = [
            {"drug_code": "B01AA", "drug_name": "华法林", "dosage": 2.5, "unit": "mg", "route": "口服", "frequency": "QD"},
            {"drug_code": "M01AB", "drug_name": "双氯芬酸", "dosage": 50, "unit": "mg", "route": "口服", "frequency": "BID"},
        ]

    elif violation_type == "DI_003":
        # β受体阻滞剂 + 胰岛素
        diagnosis_codes, diagnosis_names = ["E11", "I10"], ["2型糖尿病", "原发性高血压"]
        drugs = [
            {"drug_code": "C07AA", "drug_name": "普萘洛尔", "dosage": 10, "unit": "mg", "route": "口服", "frequency": "BID"},
            {"drug_code": "A10A", "drug_name": "胰岛素", "dosage": 20, "unit": "IU", "route": "皮下", "frequency": "BID"},
        ]

    elif violation_type == "DI_004":
        # 阿司匹林 + 甲氨蝶呤
        diagnosis_codes, diagnosis_names = ["M47"], ["脊椎病"]
        drugs = [
            {"drug_code": "N02BA01", "drug_name": "阿司匹林", "dosage": 100, "unit": "mg", "route": "口服", "frequency": "QD"},
            {"drug_code": "L01BA01", "drug_name": "甲氨蝶呤", "dosage": 10, "unit": "mg", "route": "口服", "frequency": "QW"},  # weekly
        ]

    elif violation_type == "DI_005":
        # 氟喹诺酮 + 金属离子
        diagnosis_codes, diagnosis_names = ["J18"], ["肺炎"]
        drugs = [
            {"drug_code": "J01MA", "drug_name": "左氧氟沙星", "dosage": 500, "unit": "mg", "route": "静滴", "frequency": "QD"},
            {"drug_code": "A02AB", "drug_name": "氢氧化铝", "dosage": 300, "unit": "mg", "route": "口服", "frequency": "TID"},
        ]

    elif violation_type == "DL_001":
        # 氯吡格雷剂量超75mg
        diagnosis_codes, diagnosis_names = ["I25.1"], ["动脉粥样硬化性心脏病"]
        drugs = [
            {"drug_code": "B01AC04", "drug_name": "氯吡格雷", "dosage": 100, "unit": "mg", "route": "口服", "frequency": "QD"},  # 违规：超过75mg
        ]

    elif violation_type == "DL_002":
        # 二甲双胍剂量超2550mg
        diagnosis_codes, diagnosis_names = ["E11"], ["2型糖尿病"]
        drugs = [
            {"drug_code": "A10BA02", "drug_name": "二甲双胍", "dosage": 1000, "unit": "mg", "route": "口服", "frequency": "TID"},  # 3000mg > 2550mg 违规
        ]

    elif violation_type == "DL_003":
        # 阿托伐他汀剂量超80mg
        diagnosis_codes, diagnosis_names = ["E78", "I10"], ["高脂血症", "原发性高血压"]
        drugs = [
            {"drug_code": "C10AA05", "drug_name": "阿托伐他汀", "dosage": 40, "unit": "mg", "route": "口服", "frequency": "QN"},
            {"drug_code": "C10AA05", "drug_name": "阿托伐他汀", "dosage": 40, "unit": "mg", "route": "口服", "frequency": "QN"},  # 80mg = 边界，正常
        ]

    elif violation_type == "DL_004":
        # 地高辛剂量超0.25mg
        diagnosis_codes, diagnosis_names = ["I50"], ["心力衰竭"]
        drugs = [
            {"drug_code": "C01AA05", "drug_name": "地高辛", "dosage": 0.375, "unit": "mg", "route": "口服", "frequency": "QD"},  # 违规：超过0.25mg
        ]

    elif violation_type == "RC_001":
        # 胰岛素静脉注射
        diagnosis_codes, diagnosis_names = ["E11"], ["2型糖尿病"]
        drugs = [
            {"drug_code": "A10A", "drug_name": "胰岛素", "dosage": 20, "unit": "IU", "route": "静滴", "frequency": "BID"},  # 违规：胰岛素静滴
        ]

    elif violation_type == "RC_002":
        # 氯化钾静推（实际代码B05XA01，这里简化）
        diagnosis_codes, diagnosis_names = ["I50"], ["心力衰竭"]
        drugs = [
            {"drug_code": "B05XA01", "drug_name": "氯化钾", "dosage": 1, "unit": "g", "route": "静推", "frequency": "QD"},  # 违规：氯化钾静推
        ]

    elif violation_type == "DD_001":
        # 哮喘用非选择性β阻滞剂
        diagnosis_codes, diagnosis_names = ["J45", "I10"], ["支气管哮喘", "原发性高血压"]
        drugs = [
            {"drug_code": "C07AA", "drug_name": "普萘洛尔", "dosage": 10, "unit": "mg", "route": "口服", "frequency": "BID"},  # 违规
        ]

    elif violation_type == "DD_002":
        # 痛风用噻嗪类利尿剂
        diagnosis_codes, diagnosis_names = ["M10", "I10"], ["痛风", "原发性高血压"]
        drugs = [
            {"drug_code": "C03AA", "drug_name": "氢氯噻嗪", "dosage": 25, "unit": "mg", "route": "口服", "frequency": "QD"},  # 违规
        ]

    elif violation_type == "DD_003":
        # 消化道出血用NSAIDs
        diagnosis_codes, diagnosis_names = ["K25", "M54.5"], ["胃溃疡", "腰痛"]
        drugs = [
            {"drug_code": "M01AB", "drug_name": "双氯芬酸", "dosage": 50, "unit": "mg", "route": "口服", "frequency": "BID"},  # 违规
        ]

    return {
        "prescription_id": prescription_id,
        "patient_id": patient_id,
        "patient_age": patient_age,
        "patient_gender": patient_gender,
        "patient_type": patient_type,
        "diagnosis_codes": diagnosis_codes,
        "diagnosis_names": diagnosis_names,
        "prescription_date": prescription_date,
        "doctor_id": doctor_id,
        "department": department,
        "drugs": drugs,
        "violation_type": violation_type
    }


def generate_normal_prescription() -> Dict[str, Any]:
    """Generate a normal prescription without violations."""
    prescription_id = generate_prescription_id()
    patient_id = generate_patient_id()
    patient_age = random.randint(18, 85)
    patient_gender = random.choice(["M", "F"])
    patient_type = random.choice(PATIENT_TYPES)
    prescription_date = random_date()
    doctor_id = generate_doctor_id()
    department = random.choice(DEPARTMENTS)

    # Select random diagnoses
    diagnosis_codes, diagnosis_names = select_diagnoses()

    # Select random drugs (avoid known interactions)
    num_drugs = random.randint(1, 4)
    drugs = []
    selected_categories = set()

    for _ in range(num_drugs):
        drug = random.choice(DRUG_CATALOG)
        category = drug["category"]

        # Avoid known problematic combinations
        if category in selected_categories and random.random() > 0.3:
            continue
        selected_categories.add(category)

        # Normal dosage (within 0.5x to 1.5x standard)
        multiplier = random.uniform(0.5, 1.5)
        dosage = round(drug["std_dose"] * multiplier, 2)

        # Check for special route requirements
        route = random.choice(ROUTES)
        if drug["code"] == "A10A" and route in ["静推", "IV"]:
            route = "皮下"  # Insulin must be SC

        drugs.append({
            "drug_code": drug["code"],
            "drug_name": drug["name"],
            "dosage": dosage,
            "unit": drug["unit"],
            "route": route,
            "frequency": random.choice(FREQUENCIES)
        })

    return {
        "prescription_id": prescription_id,
        "patient_id": patient_id,
        "patient_age": patient_age,
        "patient_gender": patient_gender,
        "patient_type": patient_type,
        "diagnosis_codes": diagnosis_codes,
        "diagnosis_names": diagnosis_names,
        "prescription_date": prescription_date,
        "doctor_id": doctor_id,
        "department": department,
        "drugs": drugs,
        "violation_type": None
    }


def generate_prescriptions(num_prescriptions: int = 5000,
                          violation_rate: float = 0.3) -> List[Dict[str, Any]]:
    """Generate prescription dataset with controlled violation rate.

    Args:
        num_prescriptions: Total number of prescriptions to generate
        violation_rate: Proportion of prescriptions with violations (0.0 to 1.0)

    Returns:
        List of prescription dictionaries
    """
    prescriptions = []

    # Violation type distribution weights
    violation_types = [
        "DI_001", "DI_002", "DI_003", "DI_004", "DI_005",
        "DL_001", "DL_002", "DL_003", "DL_004",
        "RC_001", "RC_002",
        "DD_001", "DD_002", "DD_003"
    ]

    num_violations = int(num_prescriptions * violation_rate)
    num_normal = num_prescriptions - num_violations

    # Generate normal prescriptions
    for _ in range(num_normal):
        prescriptions.append(generate_normal_prescription())

    # Generate violation prescriptions
    for _ in range(num_violations):
        violation_type = random.choice(violation_types)
        prescriptions.append(generate_prescription_with_violation(violation_type))

    # Shuffle
    random.shuffle(prescriptions)

    return prescriptions


def generate_refusal_records(prescriptions: List[Dict[str, Any]],
                             refusal_rate: float = 0.25) -> List[Dict[str, Any]]:
    """Generate refusal records for prescriptions with violations.

    Args:
        prescriptions: List of prescriptions
        refusal_rate: Proportion of violation prescriptions that result in refusal

    Returns:
        List of refusal record dictionaries
    """
    refusal_records = []

    for prescription in prescriptions:
        if prescription.get("violation_type") is None:
            continue

        # Not all violations lead to refusal (some are caught and corrected)
        if random.random() > refusal_rate:
            continue

        refusal_id = f"REF{''.join([str(random.randint(0, 9)) for _ in range(8)])}"
        refusal_date = (
            datetime.strptime(prescription["prescription_date"], "%Y-%m-%d") +
            timedelta(days=random.randint(1, 7))
        ).strftime("%Y-%m-%d")

        refusal_records.append({
            "refusal_id": refusal_id,
            "prescription_id": prescription["prescription_id"],
            "refusal_date": refusal_date,
            "refusal_reason": f"医保审核拒绝: {prescription['violation_type']}",
            "refusal_amount": round(random.uniform(50, 500), 2),
            "department": prescription["department"],
            "doctor_id": prescription["doctor_id"]
        })

    return refusal_records


def generate_rule_violations(prescriptions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Generate rule violation labels for prescriptions.

    Args:
        prescriptions: List of prescriptions

    Returns:
        Dictionary mapping prescription_id to violation labels
    """
    violations = {}

    for prescription in prescriptions:
        if prescription.get("violation_type") is not None:
            violations[prescription["prescription_id"]] = {
                "has_violation": True,
                "violation_type": prescription["violation_type"],
                "violated_rules": [prescription["violation_type"]]
            }
        else:
            violations[prescription["prescription_id"]] = {
                "has_violation": False,
                "violation_type": None,
                "violated_rules": []
            }

    return violations


def prescriptions_to_csv(prescriptions: List[Dict[str, Any]], output_path: str):
    """Write prescriptions to CSV file.

    Args:
        prescriptions: List of prescription dictionaries
        output_path: Output file path
    """
    fieldnames = [
        "prescription_id", "patient_id", "patient_age", "patient_gender",
        "patient_type", "diagnosis_codes", "diagnosis_names",
        "prescription_date", "doctor_id", "department", "drugs"
    ]

    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for prescription in prescriptions:
            row = {k: prescription.get(k, "") for k in fieldnames}
            # Convert lists to semicolon-separated strings
            row["diagnosis_codes"] = ";".join(prescription.get("diagnosis_codes", []))
            row["diagnosis_names"] = ";".join(prescription.get("diagnosis_names", []))
            row["drugs"] = json.dumps(prescription.get("drugs", []), ensure_ascii=False)
            writer.writerow(row)


def refusal_records_to_csv(refusal_records: List[Dict[str, Any]], output_path: str):
    """Write refusal records to CSV file.

    Args:
        refusal_records: List of refusal record dictionaries
        output_path: Output file path
    """
    if not refusal_records:
        # Create empty file with headers
        fieldnames = ["refusal_id", "prescription_id", "refusal_date",
                      "refusal_reason", "refusal_amount", "department", "doctor_id"]
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
        return

    fieldnames = list(refusal_records[0].keys())

    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(refusal_records)


def main():
    """Main entry point for mock data generation."""
    # Set random seed for reproducibility
    random.seed(42)

    print("Generating mock prescription data...")

    # Generate prescriptions
    prescriptions = generate_prescriptions(num_prescriptions=5000, violation_rate=0.3)
    print(f"Generated {len(prescriptions)} prescriptions")

    # Count violations
    violations = sum(1 for p in prescriptions if p.get("violation_type") is not None)
    print(f"  - Normal prescriptions: {len(prescriptions) - violations}")
    print(f"  - Violation prescriptions: {violations}")

    # Generate refusal records
    refusal_records = generate_refusal_records(prescriptions, refusal_rate=0.25)
    print(f"Generated {len(refusal_records)} refusal records")

    # Generate rule violations labels
    rule_violations = generate_rule_violations(prescriptions)
    print("Generated rule violation labels")

    # Output paths
    base_dir = Path(__file__).parent.parent
    prescriptions_csv = base_dir / "data" / "prescriptions.csv"
    refusal_csv = base_dir / "data" / "refusal_records.csv"
    violations_json = base_dir / "data" / "rule_violations.json"

    # Ensure data directory exists
    (base_dir / "data").mkdir(exist_ok=True)

    # Write files
    prescriptions_to_csv(prescriptions, str(prescriptions_csv))
    print(f"Saved prescriptions to {prescriptions_csv}")

    refusal_records_to_csv(refusal_records, str(refusal_csv))
    print(f"Saved refusal records to {refusal_csv}")

    with open(violations_json, 'w', encoding='utf-8') as f:
        json.dump(rule_violations, f, ensure_ascii=False, indent=2)
    print(f"Saved rule violations to {violations_json}")

    print("\nDone! Mock data generation complete.")


if __name__ == "__main__":
    main()