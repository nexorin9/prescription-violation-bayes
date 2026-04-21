"""
日志记录模块
支持文件日志和控制台日志分级输出
"""

import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional


# 默认日志格式
DEFAULT_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# 日志级别
LOG_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}

# 全局日志器字典
_loggers = {}


def setup_logger(
    name: str = "prescription_bayes",
    level: str = "INFO",
    log_file: Optional[str] = None,
    log_dir: Optional[str] = None,
    format_string: Optional[str] = None,
    console_output: bool = True,
) -> logging.Logger:
    """
    配置并返回日志器

    Args:
        name: 日志器名称
        level: 日志级别 (DEBUG/INFO/WARNING/ERROR/CRITICAL)
        log_file: 日志文件名（若指定则写入文件）
        log_dir: 日志目录（若指定则在该目录下创建日志文件）
        format_string: 自定义日志格式
        console_output: 是否输出到控制台

    Returns:
        配置好的日志器
    """
    if name in _loggers:
        return _loggers[name]

    logger = logging.getLogger(name)
    logger.setLevel(LOG_LEVELS.get(level.upper(), logging.INFO))
    logger.handlers.clear()

    # 日志格式
    fmt = logging.Formatter(format_string or DEFAULT_FORMAT, datefmt=DATE_FORMAT)

    # 控制台处理器
    if console_output:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(fmt)
        logger.addHandler(console_handler)

    # 文件处理器
    if log_file:
        if log_dir:
            log_path = Path(log_dir)
            log_path.mkdir(parents=True, exist_ok=True)
            file_path = log_path / log_file
        else:
            file_path = Path(log_file)

        # 确保父目录存在
        file_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(file_path, encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    _loggers[name] = logger
    return logger


def get_logger(name: str = "prescription_bayes") -> logging.Logger:
    """
    获取已配置的日志器

    Args:
        name: 日志器名称

    Returns:
        日志器实例
    """
    if name not in _loggers:
        return setup_logger(name)
    return _loggers[name]


def log_prediction(
    prescription_id: str,
    violation_probability: float,
    rule_violations: list,
    advice: str,
    logger: Optional[logging.Logger] = None,
) -> None:
    """
    记录预测结果到日志

    Args:
        prescription_id: 处方ID
        violation_probability: 违规概率
        rule_violations: 规则违规列表
        advice: 合规建议
        logger: 日志器实例（若为None则获取默认日志器）
    """
    if logger is None:
        logger = get_logger()

    logger.info(f"=== 处方预测记录 ===")
    logger.info(f"处方ID: {prescription_id}")
    logger.info(f"违规概率: {violation_probability:.2%}")
    logger.info(f"规则违规数: {len(rule_violations)}")

    if rule_violations:
        for i, v in enumerate(rule_violations, 1):
            logger.info(f"  违规{i}: {v}")
    else:
        logger.info("  无规则违规")

    logger.info(f"合规建议: {advice}")
    logger.info(f"=== 预测完成 ===")


def log_error(
    error_type: str,
    error_message: str,
    context: Optional[dict] = None,
    logger: Optional[logging.Logger] = None,
) -> None:
    """
    记录错误信息

    Args:
        error_type: 错误类型
        error_message: 错误消息
        context: 额外上下文信息
        logger: 日志器实例（若为None则获取默认日志器）
    """
    if logger is None:
        logger = get_logger()

    logger.error(f"[{error_type}] {error_message}")
    if context:
        for key, value in context.items():
            logger.error(f"  {key}: {value}")


def log_batch_summary(
    total: int,
    passed: int,
    violations: int,
    errors: int,
    avg_probability: float,
    logger: Optional[logging.Logger] = None,
) -> None:
    """
    记录批量预测汇总

    Args:
        total: 总处方数
        passed: 合规处方数
        violations: 违规处方数
        errors: 错误数
        avg_probability: 平均违规概率
        logger: 日志器实例
    """
    if logger is None:
        logger = get_logger()

    logger.info(f"=== 批量预测汇总 ===")
    logger.info(f"总处方数: {total}")
    logger.info(f"合规: {passed} ({passed/total*100:.1f}%)" if total > 0 else "合规: 0")
    logger.info(f"违规: {violations} ({violations/total*100:.1f}%)" if total > 0 else "违规: 0")
    logger.info(f"错误: {errors}")
    logger.info(f"平均违规概率: {avg_probability:.2%}")
    logger.info(f"=== 汇总完成 ===")


def create_timestamped_log_path(base_dir: str = "logs", prefix: str = "app") -> Path:
    """
    创建带时间戳的日志文件路径

    Args:
        base_dir: 日志基础目录
        prefix: 日志文件前缀

    Returns:
        日志文件路径
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = Path(base_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / f"{prefix}_{timestamp}.log"


# 便捷函数：快速获取默认日志器并记录
def debug(message: str, **kwargs) -> None:
    get_logger().debug(message, **kwargs)


def info(message: str, **kwargs) -> None:
    get_logger().info(message, **kwargs)


def warning(message: str, **kwargs) -> None:
    get_logger().warning(message, **kwargs)


def error(message: str, **kwargs) -> None:
    get_logger().error(message, **kwargs)


def critical(message: str, **kwargs) -> None:
    get_logger().critical(message, **kwargs)
