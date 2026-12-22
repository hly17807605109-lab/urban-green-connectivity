"""让测试无需先安装包即可导入 src 下的 green_connectivity。"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
