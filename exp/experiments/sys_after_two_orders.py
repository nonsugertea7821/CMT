"""h_after_two_orders（cscl/design/claims.yaml）:
  v_rely(ontology.later_one, [ontology.magnitude, ontology.occurrent])
  読み: 基礎の語 after（後ろに置かれる）は、大きさの並びと、出来事の前後という二つの使われ方に頼っている
  （一つの名が二つの概念に使われている形）。

背景（#1119）:
  式の中の式まで世界に入れると after の原子は 788。そのうち 785 は、両端とも他の語に現れない要素どうしで、
  中身は測った値の並び（v_come_after・v_come_before で書いた観察）だった。概念どうしの前後は 3 つ。

方法:
  世界と原子は #1115（sys_primitive_over_referred の with_nested）と同じ作り方。閉じ方は raw（推移で閉じない）。
  after の各原子の端を二つに分ける:
    値: 体系の nodes・individuals の鍵（領域.鍵）でも、式（json の字）でもない要素。測った値の名（family.軸.…）がここに入る。
    名: 体系の nodes・individuals の鍵。
    式の字の端は、どちらにも入れず数だけ記録する。
  数えるもの: 値どうしの原子・名どうしの原子・値と名を結ぶ原子（交わり）。
  名どうしの原子の端について、ontology.occurrent の下（extends を辿る）かどうかを記録する（判定には使わない）。

判定（事前に決める）:
  h_after_two_orders:
    値どうしと名どうしがどちらも 1 以上あり、値と名を結ぶ原子が 0 なら支持
    （after は互いに繋がらない二つの並びに分かれている）。
    値と名を結ぶ原子が 1 以上なら反証（after は値と名をまたいで一つの並びとして使われている）。
    どちらかの側が 0 なら判定しない。
開示（結果を見る前に分かっていること）:
  - #1119 の数え方では、値どうしの側が 785 前後、名どうしの側が 3 前後になる見込み。交わりは数えていない。
  - 値と名は書き方（体系の鍵かどうか）で分けている。これは「大きさ」「出来事」の意味で分けたのではない。
    支持でも、言えるのは「after の使われ方が、繋がらない二つの集まりに分かれている」まで。
    その二つが大きさと出来事という別の概念かは、名どうしの端が occurrent の下にあるかの記録で解釈に添える。
  - 値の並びは v_come_after（from・to が continuant）で書かれ、名どうしの前後は v_trigger・v_cause など（to が occurrent）で書かれる。
    動詞の型が違うので、交わりが 0 になる見込みは高い。それでも、名を値と比べた観察が一つでもあれば反証になる。
出力: results/sys_after_two_orders.json
使い方:
  python exp/experiments/sys_after_two_orders.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sys_primitive_by_symmetry as sps
import sys_primitive_over_referred as spor

OUT = sps.ROOT / "exp/experiments/results/sys_after_two_orders.json"


def main():
    docs = spor.with_nested(sps.load())[0]
    keys, nodes = set(), {}
    for dom, d in docs:
        for sec in ("nodes", "individuals"):
            for k, v in (d.get(sec) or {}).items():
                keys.add(f"{dom}.{k}")
                if sec == "nodes" and isinstance(v, dict):
                    nodes[f"{dom}.{k}"] = v
    world, raw, info = sps.build(docs)

    def kind(e):
        if e.startswith("{") or e.startswith("["):
            return "formula"
        return "name" if e in keys else "value"

    def under_occurrent(q, seen=()):
        if q == "ontology.occurrent":
            return True
        n = nodes.get(q) or {}
        e = n.get("extends") or n.get("is")
        if not isinstance(e, str):
            return False
        dom = q.split(".", 1)[0]
        for c in (e, f"{dom}.{e}", f"ontology.{e}"):
            if c in nodes or c == "ontology.occurrent":
                return c not in seen and under_occurrent(c, seen + (q,))
        return False

    count = Counter()
    name_pairs = []
    for x, y in raw["after"]:
        k = tuple(sorted((kind(x), kind(y))))
        count["-".join(k)] += 1
        if k == ("name", "name"):
            name_pairs.append({"pair": [x, y], "occurrent": [under_occurrent(x), under_occurrent(y)]})
    vv = count["value-value"]
    nn = count["name-name"]
    cross = count["name-value"]
    out = {"info": {**info, "n_after": len(raw["after"])},
           "counts": {"value_value": vv, "name_name": nn, "cross": cross,
                      "with_formula": sum(v for k, v in count.items() if "formula" in k)},
           "name_pairs": name_pairs}
    print(out["counts"], flush=True)
    j = {"h_after_two_orders": ("not_judged" if vv == 0 or nn == 0 else "refute" if cross else "support")}
    out["judgment"] = j
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(j, ensure_ascii=False))


if __name__ == "__main__":
    main()
