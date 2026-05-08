from setuptools import setup, find_packages

setup(
    name="industrial-defect-detection",
    version="1.0.0",
    description="Industrial Defect Detection System using PatchCore Anomaly Detection",
    author="Your Name",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "numpy>=1.24.0",
        "opencv-python>=4.8.0",
        "scikit-learn>=1.3.0",
        "scipy>=1.10.0",
        "fastapi>=0.104.0",
        "uvicorn>=0.24.0",
        "python-multipart>=0.0.6",
        "pydantic>=2.5.0",
        "streamlit>=1.28.0",
        "Pillow>=10.1.0",
        "matplotlib>=3.8.0",
        "plotly>=5.18.0",
        "tqdm>=4.66.0",
        "joblib>=1.3.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "httpx>=0.25.0",
            "jupyter>=1.0.0",
            "ipykernel>=6.27.0",
        ],
    },
)
