
from pathlib import Path
from setuptools import setup, find_packages

root = Path(__file__).parent

version = {}
exec((root / "Silencerseek/_version.py").read_text(), version)

setup(
    name="Silencerseek",
    version=version["__version__"],
    description="Predict silencers from DNA sequences using deep learning",
    long_description=(root / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",

    packages=find_packages(),
    python_requires=">=3.9",

    install_requires=[
        "torch>=2.0",
        "numpy>=1.21",
        "pandas>=1.5"
    ],

    entry_points={
        "console_scripts": [
            "Silencerseek=Silencerseek.predict:main",
            "silencerseek=Silencerseek.predict:main"
        ]
    },

    url="https://github.com/BenxiaHu/Silencerseek"
)
