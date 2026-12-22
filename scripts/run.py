"""薄壳脚本：等价于 `python -m green_connectivity`。

用法：
    python scripts/run.py check -c configs/config.template.yaml
    python scripts/run.py run -c my_config.yaml
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from green_connectivity.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
