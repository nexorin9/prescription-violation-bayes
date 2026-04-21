# rxcheck - 药师处方违规概率贝叶斯反推与合规建议系统 CLI

## 简介

`rxcheck` 是一个基于贝叶斯概率模型的药师处方违规检测命令行工具，帮助药师在发药前预判医保拒付风险，并提供合规建议。

## 功能特性

- **违规概率预测**：基于历史数据训练的贝叶斯分类器，计算处方违规概率
- **规则引擎检测**：支持药品互斥、剂量限制、途径禁忌等规则检查
- **反事实推理**：枚举最小改动路径，生成合规建议
- **多种输出格式**：支持 CLI 彩色输出、JSON 结构化输出、HTML 报告
- **批量处理**：支持 CSV 文件批量预测

## 技术栈

- TypeScript 5.3
- Node.js >= 16
- Commander.js (CLI框架)
- Chalk (终端着色)
- Axios (HTTP客户端)

## 安装

```bash
# 从源码编译
npm install
npm run build

# 全局安装
npm install -g
```

## 使用方法

```bash
# 单处方预测
rxcheck predict --prescription data/examples/prescription_normal.json

# 批量预测
rxcheck batch --input data/sample_batch.csv --output results/

# 规则检查
rxcheck rules-check --prescription data/examples/prescription_violation_dosage.json

# 查看模型信息
rxcheck model-info

# 帮助
rxcheck --help
rxcheck predict --help
```

## 输出格式

### CLI 彩色输出

```
╔══════════════════════════════════════════════════════════════╗
║            处方违规风险评估报告                              ║
╠══════════════════════════════════════════════════════════════╣
║  患者: 张三 (65岁, 男)    科室: 老年病科                      ║
║  诊断: I10 原发性高血压                                      ║
╠══════════════════════════════════════════════════════════════╣
║  违规概率: 23.5%  [████░░░░░░░░░░░░] 低风险                  ║
╠══════════════════════════════════════════════════════════════╣
║  规则匹配 (2):                                               ║
║  ⚠ R001 药品互斥 - 阿司匹林 + 华法林                         ║
║  ℹ D002 剂量提示 - 二甲双胍接近日上限                        ║
╠══════════════════════════════════════════════════════════════╣
║  合规建议:                                                   ║
║  • 方案A: 将阿司匹林剂量降低50% → 预计合规概率提升至82%      ║
║  • 方案B: 停用华法林改用氯吡格雷 → 预计合规概率提升至91%    ║
╚══════════════════════════════════════════════════════════════╝
```

### JSON 输出

```json
{
  "success": true,
  "data": {
    "prescription_id": "RX20260421001",
    "patient_id": "P001",
    "violation_probability": 0.235,
    "risk_level": "low",
    "rule_violations": [
      {
        "rule_id": "R001",
        "severity": "warning",
        "description": "药品互斥",
        "details": "阿司匹林 + 华法林"
      }
    ],
    "compliance_advice": [
      {
        "type": "dosage_adjustment",
        "description": "将阿司匹林剂量降低50%",
        "expected_probability": 0.82
      }
    ]
  },
  "meta": {
    "model_version": "1.0.0",
    "timestamp": "2026-04-21T10:30:00Z"
  }
}
```

## 命令行选项

| 命令 | 说明 |
|------|------|
| `predict` | 单处方预测 |
| `batch` | 批量预测 |
| `rules-check` | 规则检查 |
| `report` | 生成HTML报告 |
| `config` | 配置管理 |
| `model-info` | 查看模型信息 |

| 全局选项 | 说明 |
|----------|------|
| `-v, --verbose` | 显示详细输出 |
| `--json` | JSON格式输出 |

## 开发

```bash
# 安装依赖
npm install

# 开发模式（ts-node）
npm run dev

# 编译
npm run build

# 运行CLI
./bin/cli.js --help

# 测试
npm test

# 代码检查
npm run lint
```

## 许可证

MIT
