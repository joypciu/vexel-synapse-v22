from setuptools import find_packages, setup

setup(
    name="vexel-synapse",
    version="22.0.0",
    description="Vexel-1.5B v22 (Vexel-Synapse PC Build): Hybrid DeltaNet-2 + INT8 MLA Edge AI Assistant",
    packages=find_packages(include=["vexel", "vexel.*"]),
    python_requires=">=3.10",
    install_requires=["torch>=2.2.0", "numpy>=1.24.0"],
)
