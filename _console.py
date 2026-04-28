"""跨平台控制台工具 — UTF-8 编码修复等。"""

import sys
import io

_utf8_fixed = False


def ensure_utf8_stdout():
    """Windows 下修复 stdout 中文编码问题。幂等（多次调用安全）。"""
    global _utf8_fixed
    if sys.platform == "win32" and not _utf8_fixed:
        _utf8_fixed = True
        try:
            sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
        except (ValueError, AttributeError):
            pass  # already wrapped or detached
