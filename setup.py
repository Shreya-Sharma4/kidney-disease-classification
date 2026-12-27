
from setuptools import setup, find_packages
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "requirements.txt", "r") as file:
    requirements = [
        line.strip()
        for line in file
        if line.strip() and not line.startswith("#")
    ]

setup(
    name="kidney-disease-classification",
    version="1.0.0",
    author="Shreya Sharma",
    description="Modular Machine Learning Classification Project",
    packages=find_packages(
        exclude=["venv", "venv.*"]
    ),
    install_requires=requirements,
    python_requires=">=3.10",
)
