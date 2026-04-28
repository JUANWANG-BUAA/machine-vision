"""跨平台控制台工具 — UTF-8 编码修复等。"""

import sys
import io


def ensure_utf8_stdout():
    """Windows 下修复 stdout 中文编码问题。幂等（多次调用安全）。"""
    if sys.platform == "win32" and not isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
