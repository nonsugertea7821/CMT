"""sys_primitive_by_symmetry の訂正（h_primitive_by_symmetry、#1100）。

訂正の中身（結果を見たあとの訂正なので開示する）:
  元の手順（sys_primitive_by_symmetry.py、#1101 で記録）は、1 項の語 exists の定義の候補に「空の集まり」を入れていなかった。
  2 項の語では R∩S が互いに素なら空になり、after・involve は空の関係として「定義」になった。
  exists だけが空の候補を欠き、事実が 0 でも「未決」になった。これは探し方の欠けで、元の手順の文
  「有限で閉じた世界では、完全な探索なら必ず決まる」に反する。
  この訂正は、exists の候補に空の集まり（empty）を足し、2 項の語にも空の関係（empty）を明示して足す。
  ほかの手順（世界・原子・閉じ方・分けの探し方・判定の文）は元のまま、元のモジュールを読み込んで使う。
  元の結果ファイルは上書きしない。出力は results/sys_primitive_by_symmetry_fix.json。

判定（元の文のまま）:
  h_primitive_by_symmetry: closed で 6 語すべてが分けか定義で決まれば支持。未決が 1 つでもあれば判定しない。
開示（結果を見る前に分かっていること）:
  - #1101 の結果で、事実の上の原子は exists・after・involve がどれも 0。だから exists は空の候補で「定義」になる見込みが高い。
    その場合、after・involve・exists の三つの「定義」は、どれも「事実が無いので空と一致した」という空疎な定義である。
  - だから、語ごとに、対象の関係が空か（vacuous）を記録する。判定は上の文のまま出すが、
    空疎な定義で決まった語が残るなら、支持は「探し方が今の事実の上で閉じた」以上のことを言わない（解釈に添える）。
    空疎でない形で決めるのは h_primitive_over_referred（v_refer の中身も世界に入れる）の仕事に回す。
出力: results/sys_primitive_by_symmetry_fix.json
使い方:
  python exp/experiments/sys_primitive_by_symmetry_fix.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sys_primitive_by_symmetry as sps

OUT = sps.ROOT / "exp/experiments/results/sys_primitive_by_symmetry_fix.json"
_define = sps.define


def define(world, rels, x):
    hits = _define(world, rels, x)
    if not rels[x]:
        hits = hits + ["empty"]
    return hits


sps.define = define


def main():
    world, raw, info = sps.build(sps.load())
    closed = dict(raw)
    for k in sps.TRANSITIVE:
        closed[k] = sps.close(raw[k])
    out = {"info": {**info, "n_world": len(world)}}
    for side, rels in (("closed", closed), ("raw", raw)):
        out[side] = {}
        for x in sps.BASE:
            d = sps.decide(world, rels, x)
            d["vacuous"] = not rels[x]
            out[side][x] = d
        print(side, {x: v["answer"] for x, v in out[side].items()}, flush=True)
    ans_c = {x: out["closed"][x]["answer"] for x in sps.BASE}
    j = {"h_primitive_by_symmetry": "support" if "undecided" not in ans_c.values() else "not_judged"}
    out["summary"] = {**{f"closed_{x}": ans_c[x] for x in sps.BASE},
                      **{f"vacuous_{x}": out["closed"][x]["vacuous"] for x in sps.BASE}}
    out["judgment"] = j
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(j, ensure_ascii=False))


if __name__ == "__main__":
    main()
