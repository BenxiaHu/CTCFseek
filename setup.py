from pathlib import Path
from setuptools import setup, find_packages

root = Path(__file__).parent
version = {}
exec((root / 'CTCFseek/_version.py').read_text(), version)

setup(
    name='CTCFseek',
    version=version['__version__'],

    description=(
        'Predict CTCF binding, interpret genetic variants, '
        'and design synthetic CTCF binding sequences'
    ),

    long_description=(root / 'README.md').read_text(),
    long_description_content_type='text/markdown',

    packages=find_packages(),
    python_requires='>=3.12',

    install_requires=[
        'torch>=2.0',
        'numpy>=1.21',
        'pandas>=1.5',
        'pyfaidx',
        'pyBigWig'
    ],

    entry_points={
        'console_scripts': [
            'CTCFseek=CTCFseek.CTCFseek:main',
            'ctcfseek=CTCFseek.CTCFseek:main',
            'CTCFseek_variant=CTCFseek.CTCFseek_variant:main',
            'CTCFseek_denovo=CTCFseek.CTCFseek_denovo:main'
        ]
    },

    url='https://github.com/BenxiaHu/CTCFseek'
)