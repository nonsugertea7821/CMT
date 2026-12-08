"""h_after_from_shared（cscl/design/claims.yaml）:
  v_depend(ontology.later_one, [syntax.referrer, ontology.component, ontology.depended])
  読み: 他の語（refer・part・depend）にも現れる要素だけに世界を絞ると、after は refer・part・depend で決まる（定義できる）。

背景（#1115）:
  述べた中身（式の中の式）まで世界に入れると、after の原子は 788 で、答えは分けになった。
  ただし分けの類は 1 つで、入れ替えた二つの要素はどちらも他の語に現れなかった（n_non_isolated=0）。

方法:
  世界と原子は #1115（sys_primitive_over_referred）と同じ作り方: 事実と、事実の端の中の式（深さによらず）。
  閉じ方は closed（part と after を推移的に閉じる）。定義の候補は #1101 の候補と #1108 の空。
  絞り方: S = refer・part・depend のどれかの原子に現れる要素。世界を S にし、すべての語の原子を S の要素だけからなるものに絞る。
  絞った上で、after について分け・定義・未決を #1101 と同じ手順で決める。比べに exists・involve も記録する。
  #1115 のスクリプトはまだ main にないので、式の中の式を辿る部分はここに同じ形で書く。

判定（事前に決める）:
  h_after_from_shared:
    絞った after の原子が 1 以上で、答えが定義なら支持。
    分けなら反証（他の語にも現れる要素の上でも、after は他の語で決まらない）。
    絞った after の原子が 0（空疎）か、未決なら判定しない。
開示（結果を見る前に分かっていること）:
  - #1115 の after の原子 788 のうち、端が S に入るものの数は数えていない。
  - 定義の候補は 1 段の簡単な式（R・逆・和・交わり・合成）だけなので、「定義が見つからず、分けもない」なら未決になる。
  - 絞ると世界が小さくなり、双子（他の語で区別のつかない二つ）は減るので、分けは出にくくなる方向にある。
出力: results/sys_after_from_shared.json
使い方:
  python exp/experiments/sys_after_from_shared.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sys_primitive_by_symmetry as sps
import sys_primitive_by_symmetry_fix  # noqa: F401  空の候補の訂正を sps.define に当てる

OUT = sps.ROOT / "exp/experiments/results/sys_after_from_shared.json"
OTHERS = ["refer", "part", "depend"]


def nested(f):
    for slot in ("from", "to"):
        v = f.get(slot)
        for x in (v if isinstance(v, list) else [v]):
            if isinstance(x, dict) and "is" in x:
                yield x
                yield from nested(x)


def with_nested(docs):
    out = []
    for dom, d in docs:
        facts = []
        for f in d.get("facts") or []:
            if isinstance(f, dict):
                facts.append(f)
                facts.extend(nested(f))
        out.append((dom, {**d, "facts": facts}))
    return out


def main():
    world, raw, info = sps.build(with_nested(sps.load()))
    closed = dict(raw)
    for k in sps.TRANSITIVE:
        closed[k] = sps.close(raw[k])
    shared = {e for k in OTHERS for t in closed[k] for e in t}
    cut = {k: {t for t in r if all(e in shared for e in t)} for k, r in closed.items()}
    out = {"info": {**info, "n_world": len(world), "n_shared": len(shared),
                    "atoms_full": {k: len(v) for k, v in closed.items()},
                    "atoms_shared": {k: len(v) for k, v in cut.items()}}}
    res = {}
    for x in ("after", "exists", "involve"):
        d = sps.decide(shared, cut, x)
        d["vacuous"] = not cut[x]
        d["n_atoms"] = len(cut[x])
        res[x] = d
    out["shared"] = res
    print({x: (v["answer"], v["n_atoms"]) for x, v in res.items()}, flush=True)
    a = res["after"]
    j = {"h_after_from_shared": ("not_judged" if a["vacuous"] or a["answer"] == "undecided"
                                 else "support" if a["answer"] == "defined" else "refute")}
    out["judgment"] = j
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(j, ensure_ascii=False))


if __name__ == "__main__":
    main()
