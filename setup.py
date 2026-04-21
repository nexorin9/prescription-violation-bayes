"""Setup script for prescription-violation-bayes."""

from setuptools import setup, find_packages
from pathlib import Path

# Read README
readme_file = Path(__file__).parent / "README.md"
long_description = readme_file.read_text(encoding="utf-8") if readme_file.exists() else ""

setup(
    name="prescription-violation-bayes",
    version="0.1.0",
    description="药师处方违规概率贝叶斯反推与合规建议系统",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Your Name",
    author_email="your.email@example.com",
    url="https://github.com/your-repo/prescription-violation-bayes",
    packages=find_packages(),
    package_data={
        "src": ["../config/*.yaml", "../data/*.json", "../data/*.csv"],
    },
    include_package_data=True,
    python_requires=">=3.8",
    install_requires=[
        "scikit-learn>=1.0.0",
        "pandas>=1.3.0",
        "numpy>=1.21.0",
        "pyyaml>=6.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=3.0.0",
            "black>=22.0.0",
            "mypy>=0.950",
        ],
        "api": [
            "fastapi>=0.80.0",
            "uvicorn>=0.18.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "prescription-violation=src.cli:main",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Healthcare Industry",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    keywords="healthcare medical insurance prescription violation bayesian",
    project_urls={
        "Bug Reports": "https://github.com/your-repo/prescription-violation-bayes/issues",
        "Source": "https://github.com/your-repo/prescription-violation-bayes",
    },
)