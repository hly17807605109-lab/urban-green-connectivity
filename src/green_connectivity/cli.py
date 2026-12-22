"""命令行入口：配置校验、初始化与分阶段运行。

用法
----
  python -m green_connectivity check -c configs/config.template.yaml
  python -m green_connectivity check -c my_config.yaml --strict
  python -m green_connectivity init  -o my_config.yaml
  python -m green_connectivity run   -c my_config.yaml
  python -m green_connectivity run   -c my_config.yaml --stages mspa,resistance,circuit
  python -m green_connectivity run   -c my_config.yaml --dry-run

退出码：0 成功；2 配置未填完整或校验不通过；1 运行时错误。
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from .config import ConfigError, load_config, validate_config
from .pipeline import Pipeline

TEMPLATE = Path(__file__).resolve().parents[2] / "configs" / "config.template.yaml"


def _cmd_check(args) -> int:
    cfg = load_config(args.config)
    result = validate_config(cfg)
    if result["missing"]:
        print(f"待填写项（{len(result['missing'])}）：")
        for k in result["missing"]:
            print(f"  - {k}")
    if result["errors"]:
        print(f"取值问题（{len(result['errors'])}）：")
        for e in result["errors"]:
            print(f"  - {e}")
    if result["warnings"]:
        print(f"提示（{len(result['warnings'])}）：")
        for w in result["warnings"]:
            print(f"  - {w}")
    if result["ok"]:
        print("配置完整，可以运行。")
    if args.strict and not result["ok"]:
        return 2
    return 0


def _cmd_init(args) -> int:
    dst = Path(args.output)
    if dst.exists() and not args.force:
        print(f"目标已存在：{dst}（加 --force 覆盖）")
        return 2
    if not TEMPLATE.exists():
        print(f"找不到模板：{TEMPLATE}")
        return 1
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(TEMPLATE, dst)
    print(f"已生成配置：{dst}\n请填写数据路径与参数后再运行。")
    return 0


def _cmd_run(args) -> int:
    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        print(f"配置读取失败：{e}", file=sys.stderr)
        return 2
    result = validate_config(cfg)
    if not result["ok"]:
        print("配置未通过校验：", file=sys.stderr)
        for k in result["missing"]:
            print(f"  待填写  {k}", file=sys.stderr)
        for e in result["errors"]:
            print(f"  有误    {e}", file=sys.stderr)
        return 2
    stages = [s.strip() for s in args.stages.split(",") if s.strip()] if args.stages else None
    if args.dry_run:
        print("配置校验通过；将运行阶段：", ", ".join(stages or Pipeline.STAGES))
        return 0
    try:
        pipe = Pipeline(cfg, output_dir=args.output)
        pipe.run(stages)
    except ConfigError as e:
        print(f"配置错误：{e}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001
        print(f"运行失败：{type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(f"完成，输出目录：{pipe.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="green-connectivity",
                                description="城市蓝绿空间网络连通性诊断与生态廊道修复（可复现框架）")
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("check", help="校验配置文件，列出待填写项")
    c.add_argument("-c", "--config", required=True)
    c.add_argument("--strict", action="store_true", help="配置不完整时返回非零退出码")
    c.set_defaults(func=_cmd_check)

    i = sub.add_parser("init", help="由模板生成一份新配置")
    i.add_argument("-o", "--output", required=True)
    i.add_argument("--force", action="store_true")
    i.set_defaults(func=_cmd_init)

    r = sub.add_parser("run", help="按配置运行流水线")
    r.add_argument("-c", "--config", required=True)
    r.add_argument("--stages", default="", help="逗号分隔的阶段列表；缺省为全部")
    r.add_argument("--output", default=None, help="覆盖 paths.output_dir")
    r.add_argument("--dry-run", action="store_true", help="只校验配置，不执行")
    r.set_defaults(func=_cmd_run)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
