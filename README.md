# 药师处方违规概率贝叶斯反推与合规建议系统

## 项目简介

本系统读取历史医保拒付记录和处方特征，建立贝叶斯概率模型，给定新处方计算违规概率，枚举最小改动路径生成合规建议，帮助药师在发药前预判拒付风险。

## 核心功能

- **贝叶斯违规概率预测**：基于历史数据训练模型，预测处方违规概率
- **医保规则引擎**：检查药品互斥、剂量限制、途径禁忌等规则
- **反事实推理**：枚举最小改动路径，生成合规建议
- **多格式报告**：支持 CLI 彩色输出、HTML 可视化报告、JSON 结构化输出

## 技术栈

- **Python**：核心引擎（贝叶斯分类器、规则引擎、反事实推理）
- **TypeScript/Node.js**：CLI 工具和 Web 可视化
- **scikit-learn**：贝叶斯分类器实现
- **FastAPI**：Web API 服务（可选）

## 项目结构

```
prescription-violation-bayes/
├── src/                    # Python 源代码
│   ├── data/               # 数据适配层
│   ├── features/           # 特征提取
│   ├── models/             # 贝叶斯模型
│   ├── engine/             # 规则引擎与反事实推理
│   ├── reports/            # 报告生成器
│   ├── api/                # FastAPI 服务
│   ├── config/             # 配置管理
│   └── utils/              # 工具模块
├── config/                 # 医保审核规则 YAML
├── data/                    # 数据文件
├── scripts/                 # 训练和批量脚本
├── templates/               # HTML 报告模板
├── ts-cli/                  # TypeScript CLI
├── tests/                   # 测试代码
├── requirements.txt         # Python 依赖
└── README.md
```

## 快速开始

### 安装

```bash
# Python 依赖
pip install -r requirements.txt

# TypeScript CLI
cd ts-cli && npm install && npm run build
```

### 使用方法

```bash
# 单处方预测
python src/cli.py predict --prescription data/examples/prescription_normal.json

# 批量预测
python src/cli.py batch --input data/sample_batch.csv --output report.html

# 规则检查
python src/cli.py rules-check --prescription data/examples/prescription_violation_dosage.json
```

## 核心模块说明

### 贝叶斯分类器 (src/models/)

基于 scikit-learn 的朴素贝叶斯分类器，训练 P(违规|处方特征) 概率模型。

### 规则引擎 (src/engine/rule_engine.py)

将 YAML 规则加载为可执行规则，检查：
- 药品-药品互斥
- 药品-剂量上限
- 药品-途径禁忌
- 诊断-药品禁忌
- 时间窗口互斥

### 反事实推理引擎 (src/engine/counterfactual_engine.py)

给定违规处方，枚举最小改动路径：
- 剂量改动
- 途径变更
- 药品替换
- 组合改动

### 合规建议生成器 (src/engine/compliance_advisor.py)

根据反事实推理结果，生成格式如：
「将剂量从 X 改为 Y，预计合规概率从 23% 提升至 78%」

## 输出示例

```
========== 处方合规预测 ==========
患者：张三，男，45岁
诊断：I10（原发性高血压）

违规概率：23.5%

规则检测：
  [严重] 剂量超限：氨氯地平 10mg/日（上限 5mg/日）
  [警告] 药品互斥：阿司匹林 + 华法林

合规建议：
  1. 将氨氯地平剂量降至 5mg/日（预计合规概率提升至 78%）
  2. 考虑替换华法林为氯吡格雷（需医师评估）
```

## 适用场景

- 医院药房发药前预审
- 医保办处方点评辅助
- 临床药师处方审核
- 医疗质控部门处方分析

## 安装指南

### 环境要求

- Python 3.10+
- Node.js 18+ (可选，用于 TypeScript CLI)
- pip 或 pipenv

### Python 依赖安装

```bash
# 克隆项目
git clone <repository-url>
cd prescription-violation-bayes

# 使用虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt

# 可选：安装开发依赖
pip install -r requirements-dev.txt
```

### 预训练模型

项目包含预训练的贝叶斯模型，位于 `model/` 目录：

- `prescription_model.pkl` - 贝叶斯分类器模型
- `feature_encoder.pkl` - 特征编码器
- `prescription_model_scaler.pkl` - 数据标准化器

如需重新训练模型：

```bash
python scripts/train_model.py
```

### TypeScript CLI 安装（可选）

```bash
cd ts-cli
npm install
npm run build
```

## 使用示例

### CLI 命令

#### 1. 单处方预测

```bash
# 基本用法
python src/cli.py predict --prescription data/examples/prescription_normal.json

# 指定输出格式（彩色，默认）
python src/cli.py predict --prescription data/examples/prescription_violation_dosage.json

# JSON 格式输出
python src/cli.py predict --prescription data/examples/prescription_violation_dosage.json --json

# 输出到文件
python src/cli.py predict --prescription data/examples/prescription_violation_dosage.json --output result.json
```

#### 2. 批量预测

```bash
# 从 CSV 文件批量预测
python src/cli.py batch --input data/sample_batch.csv --output report.html

# 指定报告格式
python src/cli.py batch --input data/sample_batch.csv --format html --output batch_report.html

# 仅显示摘要
python src/cli.py batch --input data/sample_batch.csv --summary
```

#### 3. 规则检查

```bash
# 检查处方是否符合医保规则
python src/cli.py rules-check --prescription data/examples/prescription_violation_interaction.json

# 显示详细规则匹配信息
python src/cli.py rules-check --prescription data/examples/prescription_violation_route.json --verbose
```

#### 4. 模型信息

```bash
# 查看模型统计信息
python src/cli.py model-info

# 显示模型性能指标
python src/cli.py model-info --metrics
```

### Python API 使用

```python
from src.predict import PrescriptionPredictor

# 初始化预测器
predictor = PrescriptionPredictor()

# 单处方预测
prescription = {
    "patient_id": "P001",
    "patient_age": 65,
    "patient_gender": "M",
    "diagnosis": "I10",
    "diagnosis_name": "原发性高血压",
    "drugs": [
        {"code": "N05AH4", "name": "氨氯地平", "dosage": 10, "unit": "mg", "route": "口服", "frequency": "每日1次"}
    ]
}

result = predictor.predict_and_advise(prescription)
print(f"违规概率: {result['violation_probability']:.1%}")
print(f"合规建议: {result['advice']}")
```

### Web API 服务（可选）

启动 FastAPI 服务：

```bash
# 安装 API 依赖
pip install -r requirements_api.txt

# 启动服务
uvicorn src.api.fastapi_server:app --host 0.0.0.0 --port 8000

# 或使用 Python 模块方式
python -m uvicorn src.api.fastapi_server:app --host 0.0.0.0 --port 8000
```

API 端点：

| 端点 | 方法 | 说明 |
|------|------|------|
| `/predict` | POST | 单处方预测 |
| `/batch-predict` | POST | 批量预测 |
| `/rules-check` | POST | 规则检查 |
| `/model-info` | GET | 模型信息 |
| `/health` | GET | 健康检查 |

示例请求：

```bash
# 预测
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"prescription": {"patient_id": "P001", "diagnosis": "I10", "drugs": [...]}}'

# 批量预测
curl -X POST http://localhost:8000/batch-predict \
  -H "Content-Type: application/json" \
  -d '{"prescriptions": [...]}'
```

## 输出格式说明

### CLI 彩色输出

```
========== 处方合规预测 ==========
患者：张三，男，45岁
诊断：I10（原发性高血压）

违规概率：23.5% [████░░░░░░] 中等风险

规则检测：
  [严重] 剂量超限：氨氯地平 10mg/日（上限 5mg/日）
  [警告] 药品互斥：阿司匹林 + 华法林

合规建议：
  1. 将氨氯地平剂量降至 5mg/日（预计合规概率提升至 78%）
  2. 考虑替换华法林为氯吡格雷（需医师评估）
```

### JSON 输出格式

```json
{
  "success": true,
  "data": {
    "prescription_id": "P001",
    "violation_probability": 0.235,
    "risk_level": "中等",
    "rule_violations": [
      {
        "rule_id": "dosage_limit",
        "severity": "严重",
        "description": "剂量超限：氨氯地平 10mg/日（上限 5mg/日）",
        "suggestion": "将剂量降至 5mg/日"
      }
    ],
    "compliance_advice": [
      {
        "action": "修改剂量",
        "description": "将氨氯地平剂量降至 5mg/日",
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

### HTML 报告

生成的 HTML 报告包含：
- 违规概率仪表盘
- 规则违规列表（按严重程度分类）
- 合规建议卡片
- 患者信息摘要

## 项目架构

```
┌─────────────────────────────────────────────────────────────────┐
│                         用户界面层                                 │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────────┐  │
│  │ Python  │  │TypeScript│  │ FastAPI  │  │   HTML 报告      │  │
│  │   CLI   │  │   CLI    │  │   Web    │  │   可视化         │  │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────────┬─────────┘  │
└───────┼────────────┼────────────┼──────────────────┼───────────┘
        │            │            │                  │
        ▼            ▼            ▼                  ▼
┌─────────────────────────────────────────────────────────────────┐
│                         接口层                                    │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │                    predict.py                             │   │
│  │  predict_violation_probability() / predict_and_advise()   │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────┬───────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
┌───────────────┐    ┌───────────────┐    ┌───────────────┐
│  贝叶斯分类器  │    │   规则引擎    │    │ 反事实推理引擎 │
│   (models)    │    │   (engine)    │    │   (engine)    │
└───────────────┘    └───────────────┘    └───────────────┘
        │                     │                     │
        └─────────────────────┼─────────────────────┘
                              ▼
                   ┌─────────────────────┐
                   │   合规建议生成器     │
                   │ (compliance_advisor) │
                   └─────────────────────┘
                              │
                              ▼
                   ┌─────────────────────┐
                   │   特征提取层        │
                   │    (features)        │
                   └─────────────────────┘
                              │
                              ▼
                   ┌─────────────────────┐
                   │     数据适配层       │
                   │  (data/adapters)     │
                   └─────────────────────┘
```

### 数据流

1. **输入**：处方数据（JSON/CSV）→ 数据适配层解析
2. **特征提取**：提取药品、剂量、途径、诊断、患者特征
3. **违规检测**：
   - 贝叶斯模型预测违规概率
   - 规则引擎匹配医保规则
4. **反事实推理**：枚举最小改动路径
5. **建议生成**：生成合规建议
6. **输出**：CLI/JSON/HTML 格式报告

## 配置文件说明

### 医保规则配置 (config/medical_rules.yaml)

```yaml
rules:
  drug_interactions:
    - drug_a: "阿司匹林"
      drug_b: "华法林"
      severity: "严重"
      description: "两药联用增加出血风险"

  dosage_limits:
    - drug: "氨氯地平"
      max_daily: 5  # mg
      unit: "mg"
      description: "日剂量上限"
```

### 应用配置 (config/app_config.yaml)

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

## 贡献指南

欢迎贡献代码！请遵循以下步骤：

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/amazing-feature`)
3. 提交更改 (`git commit -m 'Add amazing feature'`)
4. 推送到分支 (`git push origin feature/amazing-feature`)
5. 创建 Pull Request

### 开发测试

```bash
# 运行集成测试
pytest tests/integration_test.py -v

# 运行单元测试
pytest tests/unit/ -v

# 代码风格检查
ruff check src/
```

## 许可证

MIT License

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
