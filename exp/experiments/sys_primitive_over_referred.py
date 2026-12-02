"""h_primitive_over_referred（cscl/design/claims.yaml）:
  v_depend(ontology.later_one, syntax.referrer)
  読み: after（後ろに置かれるもの）が原始か導けるかは、述べた中身（v_refer などの式の中の式）まで世界に入れて初めて決まる。

背景（#1101・#1108）:
  言い切った事実（facts の一段目）だけを世界にすると、after・involve・exists の原子は 0 で、
  三つは「空と一致する」という空疎な定義でしか決まらなかった（#1108、vacuous=1）。

方法:
  sys_primitive_by_symmetry.py（#1101）と訂正（#1108、空の候補）の手順を、世界の作り方だけ変えて使う。
  世界と原子: facts の各事実に加えて、事実の端（from・to）の中にある式（is を持つ dict）を、深さによらずすべて事実として扱う。
    名の解き方・holds の辿り方・neg を取らないこと・端が from・to 以外の原子を取らないことは元のまま。
    これを referred と呼ぶ。比べのために一段目だけ（top）も同じコードで作る。
  閉じ方は closed（part と after を推移的に閉じる）だけ。
  各語の答え（分け・定義・未決）と、対象の関係が空か（vacuous）を記録する。

判定（事前に決める）:
  h_primitive_over_referred:
    referred で after の原子が 1 以上あり、after の答えが空疎でない（分けか、空でない対象についての定義）なら支持。
    referred でも after の原子が 0（空疎なまま）なら反証（述べた中身を入れても決まり方が変わらない）。
    referred で after が未決なら判定しない。
  involve・exists は記録して解釈に添える（判定には使わない）。
開示（結果を見る前に分かっていること）:
  - #1101 の事前登録の下書きで、式の中まで数えると after の原子はおおよそ 411 あった。だから after の原子が 1 以上になる見込みは高い。
    判定の要は、そのとき after が「分け」になるか「空でない定義」になるかで、どちらでも支持。分けなら after は原始、定義なら導ける。
  - 式の中の式は、仮説の中身（まだ確かめていない主張）も含む。閉世界の「書かれた文は真」を、述べた中身にまで広げて読むことになる。
    答えは「述べた中身まで含めた語の使われ方の上で」のもので、「真である事実の上で」のものではない。
  - 原子の数が増えるので、分けの探し方（双子の入れ替え）の結果は #1101 と変わりうる。refer・depend・part も記録する。
出力: results/sys_primitive_over_referred.json
使い方:
  python exp/experiments/sys_primitive_over_referred.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sys_primitive_by_symmetry as sps
import sys_primitive_by_symmetry_fix  # noqa: F401  空の候補の訂正を sps.define に当てる

OUT = sps.ROOT / "exp/experiments/results/sys_primitive_over_referred.json"


def nested(f):
    for slot in ("from", "to"):
        v = f.get(slot)
        for x in (v if isinstance(v, list) else [v]):
            if isinstance(x, dict) and "is" in x:
                yield x
                yield from nested(x)


def with_nested(docs):
    out = []
    n_nested = 0
    for dom, d in docs:
        facts = []
        for f in d.get("facts") or []:
            if not isinstance(f, dict):
                continue
            facts.append(f)
            for g in nested(f):
                facts.append(g)
                n_nested += 1
        out.append((dom, {**d, "facts": facts}))
    return out, n_nested


def run(docs):
    world, raw, info = sps.build(docs)
    closed = dict(raw)
    for k in sps.TRANSITIVE:
        closed[k] = sps.close(raw[k])
    res = {}
    for x in sps.BASE:
        d = sps.decide(world, closed, x)
        d["vacuous"] = not closed[x]
        d["n_atoms"] = len(closed[x])
        res[x] = d
    return {"info": {**info, "n_world": len(world)}, "closed": res}


def main():
    docs = sps.load()
    out = {"top": run(docs)}
    print("top", {x: (v["answer"], v["n_atoms"]) for x, v in out["top"]["closed"].items()}, flush=True)
    ref_docs, n_nested = with_nested(docs)
    out["referred"] = run(ref_docs)
    out["referred"]["info"]["n_nested_formulas"] = n_nested
    print("referred", {x: (v["answer"], v["n_atoms"]) for x, v in out["referred"]["closed"].items()}, flush=True)
    a = out["referred"]["closed"]["after"]
    j = {"h_primitive_over_referred": ("refute" if a["vacuous"] else "not_judged" if a["answer"] == "undecided" else "support")}
    out["judgment"] = j
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(j, ensure_ascii=False))


if __name__ == "__main__":
    main()
