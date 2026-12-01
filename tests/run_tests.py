"""测试启动包装：以隔离模式(-I)运行时显式注入仓库根目录到 sys.path。

用法：python -I tests/run_tests.py
"""

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# 隔离模式(-I)下 PYTHONPATH 会被忽略；如需指向 venv 之外的依赖目录，
# 可通过 EXTRA_SITE 注入（演示环境无 Docker 时使用）
_extra_site = os.environ.get("EXTRA_SITE")
if _extra_site:
    sys.path.insert(0, _extra_site)

if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite = loader.discover(os.path.join(ROOT, "tests"), pattern="test_*.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
