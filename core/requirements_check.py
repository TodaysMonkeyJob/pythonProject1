"""
TOD-66: the packages of ``requirements.txt`` that the running interpreter lacks — checked once at start-up by
``main.py``, so a module never dies later on an ``ImportError`` without a word (the HFS crashed on a missing
``pyahocorasick`` when the system was started from another virtual environment).
"""
import re
import sys
from importlib import metadata
from typing import List

from system_setup.logger_setup import init_logger

logger = init_logger()
NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


def requirement_names(path: str = "requirements.txt") -> List[str]:
    """:return: the distribution names listed in a requirements file (comments, options and markers skipped)"""
    names = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.split("#", 1)[0].strip()
                match = NAME.match(line)
                if match and not line.startswith("-"):
                    names.append(match.group(1))
    except OSError:
        return []
    return names


def missing_packages(path: str = "requirements.txt") -> List[str]:
    """:return: the requirements this interpreter does not have installed"""
    missing = []
    for name in requirement_names(path):
        try:
            metadata.version(name)
        except metadata.PackageNotFoundError:
            missing.append(name)
    return missing


def check(path: str = "requirements.txt") -> List[str]:
    """Logs an error naming the interpreter and the missing packages. :return: the missing packages"""
    missing = missing_packages(path)
    if missing:
        logger.error(f"{len(missing)} package(s) of {path} are not installed in {sys.executable}: "
                     f"{', '.join(missing)} — modules that need them will fail. Install with: "
                     f"{sys.executable} -m pip install -r {path}")
    return missing
