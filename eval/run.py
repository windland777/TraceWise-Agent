"""查看单组工单的模型决策和判定。默认使用原始告警的 GRPO 组。"""

import argparse

from .metrics import SPECS, STAGES, VARIANTS, replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="核验完整日程、依赖和决策字段")
    parser.add_argument("--only", nargs="+", choices=SPECS, help="只显示指定场景")
    parser.add_argument("--variant", choices=VARIANTS, default="original")
    parser.add_argument("--stage", choices=STAGES, default="grpo")
    args = parser.parse_args()
    rows = replay()
    if args.dry_run:
        print(
            f"离线记录完整，共 {len(rows)} 条。每组 {len(SPECS)} 个场景，{sum(s['runs'] for s in SPECS.values())} 次判定。"
        )
        return
    print(f"离线回放  {args.variant} / {args.stage}    未重新推理")
    for r in rows:
        case = r["scenario"]
        if (r["variant"], r["stage"]) != (args.variant, args.stage) or (
            args.only and case not in args.only
        ):
            continue
        spec = SPECS[case]
        print(f"\n{case} 第 {r['trial']} 次  {spec['name']}")
        if r["input_id"] is not None:
            print("取证  " + " → ".join(r["tools"]))
            print(f"模型选择  {r['service']} / {r['kind']} / {r['plan']}")
        else:
            print(f"控制器去重，关联 {spec['prior']} 第 {r['duplicate_of']} 次，未调用模型")
        print(f"实际路由  {r['route']}    允许路由  {', '.join(spec['routes'])}")
        print("判定  " + ("通过" if not r["failed"] else "未通过  " + ", ".join(r["failed"])))


if __name__ == "__main__":
    main()
