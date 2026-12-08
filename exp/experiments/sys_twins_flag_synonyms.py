"""h_twins_flag_synonyms（#1114）: すべての関係で見分けのつかない二つ（双子）は、同じ概念に二つの名がついた候補か。

仮説（claims.yaml）: v_depend(syntax.identifier, ontology.same)
  読み: 識別子の見分けは、同じであること（入れ替えで事実が変わらないこと）に依存する。
  だから、事実のどの関係で入れ替えても変わらない二つ（双子）は、「同じ概念に二つの名」か「書き足りない概念」の候補になる。

方法:
  世界と関係: sys_primitive_by_symmetry（#1101）の build をそのまま使い、part と after を推移的に閉じる（closed）。
    基礎の 6 語（exists・refer・depend・part・after・involve）の関係を、どれも外さずに全部使う。
  双子: 6 語すべての近傍（向き・語・相手）が同じ要素の集まりのうち、近傍が空でないもの（孤立していないもの）。
    集まりの中を名の順に並べ、隣どうしの組 (u, v) を取り、6 語すべてで入れ替えが事実を保つ（swap_ok）ものを双子の組とする。
  比べる対象は、両方が nodes の鍵（領域.鍵）である組だけ（表示語と定義は nodes にしかない）。
  双子の組ごとに次を記録する:
    same_display: 両方の display が文字として同じ（どちらかに display がなければ数えない）。
    same_body: display を除いた node の定義（dict）が同じ。
    candidate: same_display か same_body（「同じ概念に二つの名」の候補）。
    残り（candidate でない）は、定義の違いが事実に現れていない組で、「書き足りない概念」の候補として数える。
  基準の組: 双子の組ごとに、u と同じ extends（文字列）を持つ nodes から、双子の組でない二つを random.Random(0) で一組引く。
    extends が文字列でないか、引ける組がなければ、その双子の組の基準は取らない。
  基準の組でも candidate を同じ定義で数える。

判定（事前に決める）:
  n = 基準の取れた双子の組の数。n < 20 なら判定しない（未検証のまま）。
  p_twin = 双子の組の candidate の割合、p_base = 基準の組の candidate の割合。
  片側の Fisher の正確検定（双子の candidate が多い向き）の p を出す。
  支持: p_twin ≥ 2 × p_base かつ p ≤ 0.05（双子の印は、同じ概念に二つの名の候補を濃くする）。
  反証: p_twin ≤ p_base（双子の印は候補を濃くしない）。
  それ以外は mixed。

開示（結果を見る前に分かっていること）:
  - #1101 の結果で、refer の分けの例に、測定の軸の鍵（exp.*_cond_*）の組が出ている。軸の鍵は事実の形が同じになりやすいので、
    双子の多くが軸の鍵になる見込みがある。軸の鍵の違いは v_level の値（数）や v_spell の字にあり、それらは基礎の語の原子に入らない。
    だから、領域ごと・鍵に "_cond_" を含むかどうかで、双子の組の数を分けて記録する（解釈に添える。判定は上の文のまま）。
  - 「書き足りない概念」の側は、candidate でない双子として数えるだけで、判定には使わない（定義が違うことは、作りから決まる）。
  - 双子の探し方は隣どうしの組だけで、集まりの中のすべての組は見ない。
出力: results/sys_twins_flag_synonyms.json
使い方:
  python exp/experiments/sys_twins_flag_synonyms.py
"""
import json
import random
import sys
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sys_primitive_by_symmetry as sps

OUT = sps.ROOT / "exp/experiments/results/sys_twins_flag_synonyms.json"


def node_table(docs):
    nodes = {}
    for dom, d in docs:
        for k, v in (d.get("nodes") or {}).items():
            if isinstance(v, dict):
                nodes[f"{dom}.{k}"] = v
    return nodes


def body(n):
    return json.dumps({k: v for k, v in n.items() if k != "display"}, ensure_ascii=False, sort_keys=True)


def judge_pair(nodes, u, v):
    a, b = nodes[u], nodes[v]
    da, db = a.get("display"), b.get("display")
    sd = da is not None and db is not None and str(da).strip() == str(db).strip()
    sb = body(a) == body(b)
    return {"same_display": sd, "same_body": sb, "candidate": sd or sb}


def fisher_greater(a, b, c, d):
    n1, n2, k = a + b, c + d, a + c
    tot = comb(n1 + n2, k)
    return sum(comb(n1, i) * comb(n2, k - i) for i in range(a, min(n1, k) + 1)) / tot


def main():
    docs = sps.load()
    world, raw, info = sps.build(docs)
    rels = dict(raw)
    for k in sps.TRANSITIVE:
        rels[k] = sps.close(raw[k])
    nodes = node_table(docs)
    sig = sps.signatures(world, rels)
    groups = defaultdict(list)
    for e, s in sig.items():
        if s:
            groups[s].append(e)
    classes = [sorted(es) for es in groups.values() if len(es) >= 2]
    twins = []
    for es in classes:
        for u, v in zip(es, es[1:]):
            if sps.swap_ok(u, v, rels):
                twins.append((u, v))
    twin_set = {frozenset(p) for p in twins}
    node_twins = [(u, v) for u, v in twins if u in nodes and v in nodes]

    by_ext = defaultdict(list)
    for q, n in nodes.items():
        e = n.get("extends")
        if isinstance(e, str):
            by_ext[e].append(q)
    rng = random.Random(0)
    rows = []
    for u, v in node_twins:
        t = judge_pair(nodes, u, v)
        e = nodes[u].get("extends")
        base = None
        pool = sorted(by_ext.get(e, [])) if isinstance(e, str) else []
        if len(pool) >= 2:
            for _ in range(200):
                a, b = rng.sample(pool, 2)
                if frozenset((a, b)) not in twin_set:
                    base = (a, b)
                    break
        row = {"pair": [u, v], "extends": e if isinstance(e, str) else None, **t,
               "cond_key": "_cond_" in u or "_cond_" in v, "domain": u.split(".", 1)[0]}
        if base:
            row["base_pair"] = list(base)
            row["base"] = judge_pair(nodes, *base)
        rows.append(row)

    with_base = [r for r in rows if "base" in r]
    n = len(with_base)
    a = sum(r["candidate"] for r in with_base)
    c = sum(r["base"]["candidate"] for r in with_base)
    p_twin = a / n if n else None
    p_base = c / n if n else None
    p = fisher_greater(a, n - a, c, n - c) if n else None
    if n < 20:
        verdict = "not_judged"
    elif p_twin >= 2 * p_base and p <= 0.05:
        verdict = "support"
    elif p_twin <= p_base:
        verdict = "refute"
    else:
        verdict = "mixed"

    summary = {
        "n_world": len(world), "n_classes": len(classes), "n_class_members": sum(len(es) for es in classes),
        "n_twin_pairs": len(twins), "n_node_twin_pairs": len(node_twins), "n_with_base": n,
        "n_twin_candidate": a, "n_base_candidate": c, "p_twin": p_twin, "p_base": p_base, "fisher_p": p,
        "n_twin_same_display": sum(r["same_display"] for r in with_base),
        "n_twin_same_body": sum(r["same_body"] for r in with_base),
        "n_base_same_display": sum(r["base"]["same_display"] for r in with_base),
        "n_base_same_body": sum(r["base"]["same_body"] for r in with_base),
        "n_twin_underwritten": sum(not r["candidate"] for r in rows),
        "n_twin_cond_key": sum(r["cond_key"] for r in rows),
        "twins_by_domain": dict(Counter(r["domain"] for r in rows)),
    }
    out = {"info": info, "summary": summary, "judgment": {"h_twins_flag_synonyms": verdict},
           "rows": rows, "non_node_twins": [list(p) for p in twins if p[0] not in nodes or p[1] not in nodes][:200]}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(json.dumps(out["judgment"], ensure_ascii=False))


if __name__ == "__main__":
    main()
