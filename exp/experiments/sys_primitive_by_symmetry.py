"""h_primitive_by_symmetry（#1100）・h_primitive_by_padoa（#1098）・h_primitives_reduce_to_core（#1097）:
基礎の 6 語（exists・refer・depend・part・after・involve）は、それぞれ他の語から導けるか。今の事実の上で、対称性で確かめる。

仮説（claims.yaml）:
  h_primitive_by_symmetry: v_depend(syntax.base, ontology.same)
    読み: 語が原始かどうかは、閉世界の下で「同じに見えるものを入れ替える変換」（自己同型）で決まる。
  h_primitive_by_padoa: v_not_depend(syntax.base, syntax.law_rule)
    読み: 原始かどうかの答えは、法則（part と after の推移性）で事実を閉じるかどうかによらない。
  h_primitives_reduce_to_core: v_depend(syntax.base, [component, later_one, referrer])
    読み: depend・involve・exists は、part・after・refer（と same・any）から導ける。

方法（Padoa 1900 の方法を、閉世界の有限の事実に当てる。Beth 1953 により、有限で閉じた世界では、
  「他の語を保つ自己同型で X が動く」ことと「X が他の語で定義できない」ことは同じ）:
  世界: 体系の yaml（cscl.yaml の root・library・include・runs）の nodes と individuals の鍵（領域名.鍵）と、事実の端。
  原子: facts の各事実 {is: V, from: A, to: B} について、V の holds（なければ extends を辿った先の holds）の
    基礎の語の原子を、from・to を A・B に置き換えて取る。neg の原子は取らない（閉世界では無いことに含まれる）。
    端が from・to 以外（new・self など）の原子は取らず、数だけ記録する。端が並びなら一つずつに開く。
    端が式（dict）なら、その式の字（json）を一つの要素とする。名は、点のない名でその領域の鍵にあれば「領域.名」にする。
  閉じ方: closed（part と after を推移的に閉じる）と raw（閉じない）の二つ。
  各語 X について、他の語の関係（same は恒等なのでどの入れ替えでも保たれ、any は全体なので同じ）を保つ入れ替えのうち、
    X を保たないものを探す（分け）。探し方: 他の語での近傍（向き・語・相手）が同じ二つの要素（双子）の入れ替え。
    これは見つかれば正しい分けだが、すべての自己同型を探すわけではない。
  分けが見つからないとき、X を他の語の簡単な式で定義できるかを確かめる（定義）。候補:
    2 項の X: 他の語 R・その逆・R∪S・R∩S・R∘S（合成）。1 項の X（exists）: R の始点の集まり・終点の集まり・その和・世界全体。
    候補のどれかが X と集合として一致すれば定義。
  どちらもなければ未決。
  語ごとの判定: 分け（原始）・定義（導ける）・未決。

判定（事前に決める）:
  h_primitive_by_symmetry: closed で 6 語すべてが分けか定義で決まれば支持。未決が 1 つでもあれば判定しない。
    （有限で閉じた世界では、完全な探索なら必ず決まる。未決は探し方の狭さで、反証の材料にしない。）
  h_primitive_by_padoa: closed と raw の両方で決まった語について、答え（分けか定義か）がすべて一致すれば支持、
    一つでも違えば反証。両方で決まった語が 0 なら判定しない。
  h_primitives_reduce_to_core: closed で、depend・involve・exists のそれぞれについて、
    part・after・refer だけを保つ入れ替えを同じ方法で探す。どれか一つでも分けが見つかれば反証。
    三つとも定義が見つかれば支持。それ以外は判定しない。

開示（結果を見る前に分かっていること）:
  - 事実の数を先に数えた（判定の手順は走らせていない）: 原子の数はおおよそ part 5420・after 411・depend 886・
    refer 610・involve 3・exists 8（この数え方は下書きで、本番の数とは少し違いうる）。
  - involve と exists は事実がとても少ない。他のどの語にも現れない要素が多いので、そういう要素どうしの入れ替えで
    簡単に分けが出る見込みが高い。それは「今の事実では導けない」であって、「意味として導けない」ではない。
    だから、分けごとに、入れ替えた二つが他の語に一度でも現れるか（孤立していないか）を記録し、
    孤立していない双子での分けの数も数える（解釈に添える。判定は上の文のまま）。
  - 答えは今の事実に対するもので、事実が増えれば変わりうる（閉世界の限界）。
  - 法則は part と after の推移性だけを当てる。反対称・非対称・存在の法則は、閉じ方ではなく無矛盾の条件なので当てない。
出力: results/sys_primitive_by_symmetry.json
使い方:
  python exp/experiments/sys_primitive_by_symmetry.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sys_check_free_of_dictionary as cfd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "exp/experiments/results/sys_primitive_by_symmetry.json"
BASE = ["exists", "refer", "depend", "part", "after", "involve"]
CORE = ["part", "after", "refer"]
TRANSITIVE = ["part", "after"]


def load():
    docs = []
    for p in cfd.system_files(ROOT):
        d = yaml.safe_load(p.read_text(encoding="utf-8"))
        if isinstance(d, dict):
            docs.append((d.get("domain"), d))
    return docs


def build(docs):
    keys = defaultdict(set)
    nodes = {}
    for dom, d in docs:
        for sec in ("nodes", "individuals"):
            for k, v in (d.get(sec) or {}).items():
                keys[dom].add(k)
                if sec == "nodes" and isinstance(v, dict):
                    nodes[f"{dom}.{k}"] = v
    by_key = defaultdict(list)
    for q in nodes:
        by_key[q.split(".", 1)[1]].append(q)

    def name(x, dom):
        if isinstance(x, (dict, list)):
            return json.dumps(x, ensure_ascii=False, sort_keys=True)
        x = str(x)
        if "." not in x and x in keys.get(dom, ()):
            return f"{dom}.{x}"
        return x

    def verb(v, dom):
        if not isinstance(v, str):
            return None
        for q in (v, f"{dom}.{v}", f"ontology.{v}"):
            if q in nodes:
                return q
        return by_key[v][0] if len(by_key[v]) == 1 else None

    def holds(q, seen=()):
        n = nodes.get(q) or {}
        if n.get("holds"):
            return n["holds"]
        e = n.get("extends")
        r = verb(e, q.split(".", 1)[0]) if isinstance(e, str) else None
        return holds(r, seen + (q,)) if r and r not in seen else None

    world = {f"{dom}.{k}" for dom in keys for k in keys[dom]}
    rel = {b: set() for b in BASE}
    skipped = 0
    n_facts = 0
    for dom, d in docs:
        for f in d.get("facts") or []:
            if not isinstance(f, dict):
                continue
            q = verb(f.get("is"), dom)
            h = holds(q) if q else None
            if not h:
                continue
            n_facts += 1
            for a in h:
                if a.get("is") not in rel or a.get("neg"):
                    continue
                ends = []
                for slot in ("from", "to"):
                    if slot not in a:
                        continue
                    if a[slot] not in ("from", "to"):
                        ends = None
                        break
                    v = f.get(a[slot])
                    ends.append([name(x, dom) for x in v] if isinstance(v, list) else [name(v, dom)])
                if not ends:
                    skipped += 1
                    continue
                if len(ends) == 1:
                    for x in ends[0]:
                        rel[a["is"]].add((x,))
                else:
                    for x in ends[0]:
                        for y in ends[1]:
                            rel[a["is"]].add((x, y))
    for r in rel.values():
        for t in r:
            world.update(t)
    return world, rel, {"n_facts_with_holds": n_facts, "n_atoms_skipped": skipped}


def close(r):
    succ = defaultdict(set)
    for x, y in r:
        succ[x].add(y)
    out = set()
    for x in list(succ):
        seen, stack = set(), list(succ[x])
        while stack:
            y = stack.pop()
            if y not in seen:
                seen.add(y)
                stack.extend(succ.get(y, ()))
        out.update((x, y) for y in seen)
    return out


def signatures(world, rels):
    sig = {x: [] for x in world}
    for name, r in rels.items():
        for t in r:
            if len(t) == 1:
                sig[t[0]].append((name, "u"))
            else:
                x, y = t
                sig[x].append((name, "o", y))
                sig[y].append((name, "i", x))
    return {x: tuple(sorted(s)) for x, s in sig.items()}


def swap_ok(u, v, rels):
    p = {u: v, v: u}
    for r in rels.values():
        for t in r:
            if u in t or v in t:
                if tuple(p.get(z, z) for z in t) not in r:
                    return False
    return True


def separate(world, rels, x):
    others = {k: r for k, r in rels.items() if k != x}
    sig_o = signatures(world, others)
    sig_x = signatures(world, {x: rels[x]})
    groups = defaultdict(list)
    for e, s in sig_o.items():
        groups[s].append(e)
    found = []
    for s, es in groups.items():
        if len(es) < 2:
            continue
        by_x = defaultdict(list)
        for e in es:
            by_x[sig_x[e]].append(e)
        if len(by_x) < 2:
            continue
        cls = list(by_x.values())
        u, v = cls[0][0], cls[1][0]
        if swap_ok(u, v, others) and not swap_ok(u, v, {x: rels[x]}):
            found.append({"pair": [u, v], "isolated_in_others": len(s) == 0, "class_size": len(es)})
    return found


def define(world, rels, x):
    target = rels[x]
    others = {k: r for k, r in rels.items() if k != x and r}
    if x == "exists":
        cands = {"world": {(e,) for e in world}}
        for k, r in others.items():
            if all(len(t) == 2 for t in r):
                cands[f"dom({k})"] = {(a,) for a, _ in r}
                cands[f"rng({k})"] = {(b,) for _, b in r}
                cands[f"field({k})"] = cands[f"dom({k})"] | cands[f"rng({k})"]
            else:
                cands[k] = set(r)
        return [n for n, c in cands.items() if c == target]
    bin_ = {k: r for k, r in others.items() if all(len(t) == 2 for t in r)}
    base = dict(bin_)
    base.update({f"{k}^-1": {(b, a) for a, b in r} for k, r in bin_.items()})
    hits = [n for n, c in base.items() if c == target]
    names = list(base)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if base[a] | base[b] == target:
                hits.append(f"{a}|{b}")
            if base[a] & base[b] == target:
                hits.append(f"{a}&{b}")
    for a in names:
        succ = defaultdict(set)
        for p, q in base[a]:
            succ[p].add(q)
        for b in names:
            pred = defaultdict(set)
            for p, q in base[b]:
                pred[p].add(q)
            comp = {(p, r) for p, qs in succ.items() for q in qs for r in pred.get(q, ())}
            if comp == target:
                hits.append(f"{a};{b}")
    return hits


def decide(world, rels, x):
    sep = separate(world, rels, x)
    if sep:
        return {"answer": "separated", "n_separating_classes": len(sep),
                "n_non_isolated": sum(not s["isolated_in_others"] for s in sep), "examples": sep[:5]}
    d = define(world, rels, x)
    if d:
        return {"answer": "defined", "definitions": d}
    return {"answer": "undecided"}


def main():
    world, raw, info = build(load())
    closed = dict(raw)
    for k in TRANSITIVE:
        closed[k] = close(raw[k])
    out = {"info": {**info, "n_world": len(world), "atoms_raw": {k: len(v) for k, v in raw.items()},
                    "atoms_closed": {k: len(v) for k, v in closed.items()}}}
    for side, rels in (("closed", closed), ("raw", raw)):
        out[side] = {x: decide(world, rels, x) for x in BASE}
        print(side, {x: v["answer"] for x, v in out[side].items()}, flush=True)
    core = {}
    for x in ("depend", "involve", "exists"):
        rels = {k: closed[k] for k in CORE + [x]}
        core[x] = decide(world, rels, x)
    out["core"] = core
    print("core", {x: v["answer"] for x, v in core.items()}, flush=True)

    ans_c = {x: out["closed"][x]["answer"] for x in BASE}
    ans_r = {x: out["raw"][x]["answer"] for x in BASE}
    j = {}
    j["h_primitive_by_symmetry"] = "support" if "undecided" not in ans_c.values() else "not_judged"
    both = [x for x in BASE if ans_c[x] != "undecided" and ans_r[x] != "undecided"]
    j["h_primitive_by_padoa"] = ("not_judged" if not both
                                 else "support" if all(ans_c[x] == ans_r[x] for x in both) else "refute")
    ca = [core[x]["answer"] for x in core]
    j["h_primitives_reduce_to_core"] = ("refute" if "separated" in ca
                                        else "support" if all(a == "defined" for a in ca) else "not_judged")
    out["summary"] = {**{f"closed_{x}": ans_c[x] for x in BASE}, **{f"raw_{x}": ans_r[x] for x in BASE},
                      **{f"core_{x}": core[x]["answer"] for x in core}}
    out["judgment"] = j
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(j, ensure_ascii=False))


if __name__ == "__main__":
    main()
