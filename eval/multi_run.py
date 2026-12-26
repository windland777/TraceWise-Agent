"""一次性重算固定日程。重复执行覆盖同名输出，避免重复计数。"""

import argparse

from .metrics import REPORTS, replay, save


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    rows = replay()
    path = REPORTS / "multi_run_replay.jsonl"
    save(path, rows)
    print(f"已评分 {len(rows)} 条归档决策，新增推理 0 次。详见 reports/{path.name}")


if __name__ == "__main__":
    main()
