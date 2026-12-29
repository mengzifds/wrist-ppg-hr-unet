from setuptools import find_packages, setup

setup(
    name="wrist-ppg-hr-unet",
    version="0.1.0",
    description=(
        "Teacher-to-Hybrid warm-start for causal spectral-temporal wrist PPG "
        "heart-rate estimation on public datasets"
    ),
    packages=find_packages(include=["wrist_ppg_hr", "wrist_ppg_hr.*"]),
    python_requires=">=3.9",
    install_requires=["numpy", "scipy", "torch"],
    include_package_data=True,
)
