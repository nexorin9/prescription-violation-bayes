# Pharmacist Prescription Violation Probability Bayesian Inference and Compliance Advisory System

## Project Overview

This system reads historical medical insurance rejection records and prescription features, builds a Bayesian probability model, calculates violation probability for new prescriptions, enumerates minimum-modification paths to generate compliance suggestions, and helps pharmacists predict rejection risk before dispensing.

## Core Features

- **Bayesian Violation Probability Prediction**: Model trained on historical data to predict prescription violation probability
- **Medical Insurance Rule Engine**: Checks drug interactions, dosage limits, route contraindications, and other rules
- **Counterfactual Reasoning**: Enumerates minimum-modification paths to generate compliance suggestions
- **Multi-format Reports**: Supports CLI color output, HTML visualization reports, and JSON structured output

## Tech Stack

- **Python**: Core engine (Bayesian classifier, rule engine, counterfactual reasoning)
- **TypeScript/Node.js**: CLI tool and Web visualization
- **scikit-learn**: Bayesian classifier implementation
- **FastAPI**: Web API service (optional)

## Project Structure

```
prescription-violation-bayes/
├── src/                    # Python source code
│   ├── data/               # Data adapter layer
│   ├── features/           # Feature extraction
│   ├── models/             # Bayesian models
│   ├── engine/             # Rule engine and counterfactual reasoning
│   ├── reports/            # Report generators
│   ├── api/                # FastAPI service
│   ├── config/             # Configuration management
│   └── utils/              # Utility modules
├── config/                 # Medical insurance audit rules YAML
├── data/                   # Data files
├── scripts/                # Training and batch scripts
├── templates/              # HTML report templates
├── ts-cli/                 # TypeScript CLI
├── tests/                  # Test code
├── requirements.txt        # Python dependencies
└── README.md
```

## Quick Start

### Installation

```bash
# Python dependencies
pip install -r requirements.txt

# TypeScript CLI
cd ts-cli && npm install && npm run build
```

### Usage

```bash
# Single prescription prediction
python src/cli.py predict --prescription data/examples/prescription_normal.json

# Batch prediction
python src/cli.py batch --input data/sample_batch.csv --output report.html

# Rule check
python src/cli.py rules-check --prescription data/examples/prescription_violation_dosage.json
```

## Core Module Description

### Bayesian Classifier (src/models/)

Based on scikit-learn's Naive Bayes classifier, training the P(violation|prescription features) probability model.

### Rule Engine (src/engine/rule_engine.py)

Loads YAML rules as executable rules, checking:
- Drug-drug interactions
- Drug-dosage upper limits
- Drug-route contraindications
- Diagnosis-drug contraindications
- Time window exclusions

### Counterfactual Reasoning Engine (src/engine/counterfactual_engine.py)

Given a violating prescription, enumerates minimum-modification paths:
- Dosage modification
- Route change
- Drug replacement
- Combined modifications

### Compliance Advisor Generator (src/engine/compliance_advisor.py)

Based on counterfactual reasoning results, generates output like:
"Change dosage from X to Y, expected compliance probability increases from 23% to 78%"

## Output Example

```
========== Prescription Compliance Prediction ==========
Patient: Zhang San, Male, 45 years old
Diagnosis: I10 (Essential Hypertension)

Violation Probability: 23.5%

Rule Detection:
  [Severe] Dosage exceeded: Amlodipine 10mg/day (limit: 5mg/day)
  [Warning] Drug interaction: Aspirin + Warfarin

Compliance Suggestions:
  1. Reduce amlodipine dosage to 5mg/day (expected compliance probability increase to 78%)
  2. Consider replacing warfarin with clopidogrel (requires physician evaluation)
```

## Applicable Scenarios

- Hospital pharmacy pre-review before dispensing
- Medical insurance office prescription review assistance
- Clinical pharmacist prescription auditing
- Medical quality control department prescription analysis

## Installation Guide

### Environment Requirements

- Python 3.10+
- Node.js 18+ (optional, for TypeScript CLI)
- pip or pipenv

### Python Dependency Installation

```bash
# Clone the project
git clone <repository-url>
cd prescription-violation-bayes

# Use virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Optional: Install development dependencies
pip install -r requirements-dev.txt
```

### Pre-trained Models

The project includes pre-trained Bayesian models in the `model/` directory:

- `prescription_model.pkl` - Bayesian classifier model
- `feature_encoder.pkl` - Feature encoder
- `prescription_model_scaler.pkl` - Data scaler

To retrain the model:

```bash
python scripts/train_model.py
```

### TypeScript CLI Installation (Optional)

```bash
cd ts-cli
npm install
npm run build
```

## Usage Examples

### CLI Commands

#### 1. Single Prescription Prediction

```bash
# Basic usage
python src/cli.py predict --prescription data/examples/prescription_normal.json

# Specify output format (colored, default)
python src/cli.py predict --prescription data/examples/prescription_violation_dosage.json

# JSON format output
python src/cli.py predict --prescription data/examples/prescription_violation_dosage.json --json

# Output to file
python src/cli.py predict --prescription data/examples/prescription_violation_dosage.json --output result.json
```

#### 2. Batch Prediction

```bash
# Batch prediction from CSV file
python src/cli.py batch --input data/sample_batch.csv --output report.html

# Specify report format
python src/cli.py batch --input data/sample_batch.csv --format html --output batch_report.html

# Display summary only
python src/cli.py batch --input data/sample_batch.csv --summary
```

#### 3. Rule Check

```bash
# Check if prescription complies with medical insurance rules
python src/cli.py rules-check --prescription data/examples/prescription_violation_interaction.json

# Show detailed rule matching information
python src/cli.py rules-check --prescription data/examples/prescription_violation_route.json --verbose
```

#### 4. Model Information

```bash
# View model statistics
python src/cli.py model-info

# Display model performance metrics
python src/cli.py model-info --metrics
```

### Python API Usage

```python
from src.predict import PrescriptionPredictor

# Initialize predictor
predictor = PrescriptionPredictor()

# Single prescription prediction
prescription = {
    "patient_id": "P001",
    "patient_age": 65,
    "patient_gender": "M",
    "diagnosis": "I10",
    "diagnosis_name": "Essential Hypertension",
    "drugs": [
        {"code": "N05AH4", "name": "Amlodipine", "dosage": 10, "unit": "mg", "route": "Oral", "frequency": "Once daily"}
    ]
}

result = predictor.predict_and_advise(prescription)
print(f"Violation Probability: {result['violation_probability']:.1%}")
print(f"Compliance Advice: {result['advice']}")
```

### Web API Service (Optional)

Start the FastAPI service:

```bash
# Install API dependencies
pip install -r requirements_api.txt

# Start service
uvicorn src.api.fastapi_server:app --host 0.0.0.0 --port 8000

# Or use Python module mode
python -m uvicorn src.api.fastapi_server:app --host 0.0.0.0 --port 8000
```

API Endpoints:

| Endpoint | Method | Description |
|------|------|------|
| `/predict` | POST | Single prescription prediction |
| `/batch-predict` | POST | Batch prediction |
| `/rules-check` | POST | Rule check |
| `/model-info` | GET | Model information |
| `/health` | GET | Health check |

Example requests:

```bash
# Prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"prescription": {"patient_id": "P001", "diagnosis": "I10", "drugs": [...]}}'

# Batch prediction
curl -X POST http://localhost:8000/batch-predict \
  -H "Content-Type: application/json" \
  -d '{"prescriptions": [...]}'
```

## Output Format Description

### CLI Color Output

```
========== Prescription Compliance Prediction ==========
Patient: Zhang San, Male, 45 years old
Diagnosis: I10 (Essential Hypertension)

Violation Probability: 23.5% [████░░░░░░] Medium Risk

Rule Detection:
  [Severe] Dosage exceeded: Amlodipine 10mg/day (limit: 5mg/day)
  [Warning] Drug interaction: Aspirin + Warfarin

Compliance Suggestions:
  1. Reduce amlodipine dosage to 5mg/day (expected compliance probability increase to 78%)
  2. Consider replacing warfarin with clopidogrel (requires physician evaluation)
```

### JSON Output Format

```json
{
  "success": true,
  "data": {
    "prescription_id": "P001",
    "violation_probability": 0.235,
    "risk_level": "Medium",
    "rule_violations": [
      {
        "rule_id": "dosage_limit",
        "severity": "Severe",
        "description": "Dosage exceeded: Amlodipine 10mg/day (limit: 5mg/day)",
        "suggestion": "Reduce dosage to 5mg/day"
      }
    ],
    "compliance_advice": [
      {
        "action": "Modify dosage",
        "description": "Reduce amlodipine dosage to 5mg/day",
        "expected_probability_increase": "55%"
      }
    ]
  },
  "metadata": {
    "model_version": "1.0.0",
    "timestamp": "2026-04-21T10:30:00Z"
  }
}
```

### HTML Report

Generated HTML report contains:
- Violation probability dashboard
- Rule violation list (classified by severity)
- Compliance suggestion cards
- Patient information summary

## Project Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         User Interface Layer                     │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────────┐  │
│  │ Python  │  │TypeScript│  │ FastAPI  │  │   HTML Report   │  │
│  │   CLI   │  │   CLI    │  │   Web    │  │   Visualization │  │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────────┬─────────┘  │
└───────┼────────────┼────────────┼──────────────────┼───────────┘
        │            │            │                  │
        ▼            ▼            ▼                  ▼
┌─────────────────────────────────────────────────────────────────┐
│                         Interface Layer                          │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │                    predict.py                            │   │
│  │  predict_violation_probability() / predict_and_advise()  │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────┬───────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
┌───────────────┐    ┌───────────────┐    ┌───────────────┐
│  Bayesian     │    │   Rule       │    │ Counterfactual│
│  Classifier   │    │   Engine     │    │    Engine     │
│   (models)    │    │   (engine)   │    │   (engine)    │
└───────────────┘    └───────────────┘    └───────────────┘
        │                     │                     │
        └─────────────────────┼─────────────────────┘
                              ▼
                   ┌─────────────────────┐
                   │  Compliance Advisor  │
                   │ (compliance_advisor) │
                   └─────────────────────┘
                              │
                              ▼
                   ┌─────────────────────┐
                   │   Feature Layer     │
                   │    (features)       │
                   └─────────────────────┘
                              │
                              ▼
                   ┌─────────────────────┐
                   │    Data Adapter     │
                   │  (data/adapters)    │
                   └─────────────────────┘
```

### Data Flow

1. **Input**: Prescription data (JSON/CSV) → Data adapter layer parsing
2. **Feature Extraction**: Extract drug, dosage, route, diagnosis, patient features
3. **Violation Detection**:
   - Bayesian model predicts violation probability
   - Rule engine matches medical insurance rules
4. **Counterfactual Reasoning**: Enumerates minimum-modification paths
5. **Advice Generation**: Generates compliance suggestions
6. **Output**: CLI/JSON/HTML format reports

## Configuration Description

### Medical Insurance Rules Configuration (config/medical_rules.yaml)

```yaml
rules:
  drug_interactions:
    - drug_a: "Aspirin"
      drug_b: "Warfarin"
      severity: "Severe"
      description: "Combined use increases bleeding risk"

  dosage_limits:
    - drug: "Amlodipine"
      max_daily: 5  # mg
      unit: "mg"
      description: "Daily dosage limit"
```

### Application Configuration (config/app_config.yaml)

```yaml
model:
  path: "model/prescription_model.pkl"
  version: "1.0.0"

rules:
  config_path: "config/medical_rules.yaml"

output:
  default_format: "cli"
  probability_thresholds:
    low: 0.2
    medium: 0.5
    high: 0.8
```

## Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Create a Pull Request

### Development Testing

```bash
# Run integration tests
pytest tests/integration_test.py -v

# Run unit tests
pytest tests/unit/ -v

# Code style check
ruff check src/
```

## License

MIT License

---

## Support the Author

If you find this project helpful, feel free to buy me a coffee! ☕

![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| Chain | Address |
|-------|---------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
