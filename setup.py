from setuptools import find_packages, setup

setup(
    name="dcdm",
    version="0.1",
    packages=find_packages(include=["dcdm", "dcdm.*"]),
)
