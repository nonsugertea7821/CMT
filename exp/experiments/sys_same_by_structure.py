"""h_same_by_structure を確かめる（#975）: 「同じ」は、名前の選び方に依らず、式の類（signature_class）で決まるか。

仮説（claims.yaml）:
  v_not_depend(ontology.same, name_choice)
  v_depend(ontology.same, signature_class)
  読み: 二つの名前が同じものを指すかは、名前の一致でなく、式を最後まで展開した類（分割の細分の類）で決めれば、
  名前の付け方を変えても判断が変わらない。いまの型検査は same を名前の一致で読み（type_checker.py の _match）、
  法則 one_name（互いに相手の式を持つ組は置かない）は、式の原子を名前で比べる（r_has・r_acc）。

手順（別名を足した体系の写しを、型検査と分割の細分の両方で見る）:
  体系の写しを一時のディレクトリに作り（cscl.yaml, cscl/, exp/src/, exp/tests/）、写しの exp/src/subj.yaml の nodes に別名を足す。
  本物の体系のファイルには触らない。型検査は写しの type_checker.py を読み込んで build() する。
  別名の対象（結果を見る前に決める）: subj の名詞のうち、mod が {of: [動詞, 位置], ...} で、その動詞が subj の動詞（v_ で始まる subj のノード）のもの。全部（37 個）。
  段は三つ。結果のファイルを段ごとに分ける。
    base: 別名を足さない（写しが本物と同じに検査されることの確かめ）。
    d0: 名詞 X ごとに X_alias を足す。式は X と同じ（名前もそのまま）。表示語だけ「（別名）」を足して変える。
        深さ0の別名: 式の原子が名前まで同じ。
    d1: 名詞 X が限定に使う動詞 V ごとに V_alias を足す（式は V と同じ、表示語だけ変える）。
        X_alias は X と同じ式で、mod の of の動詞だけを V_alias に置き換える。
        深さ1の別名: 式の原子の名前は違うが、一段展開すると同じ。
  見るもの（段ごと）:
    n_alias: 足した名詞の別名の数。
    name_caught: 型検査が、法則 one_name を (X, X_alias) の組で破ったと言った別名の数（名前の一致による「同じ」の判断）。
    struct_caught: 分割の細分（#981 の関数を写した。display と gloss を落とす）で、X と X_alias が同じ類に入った数。
    struct_false: 二つ以上の名前を持つ類のうち、{n, n_alias} の組でないものの数（別名でないのに同じとした数）。
    verb_name_caught（d1 のみ）: 型検査が one_name を (V, V_alias) の組で破ったと言った動詞の別名の数（参考。深さ0の別名）。
    base_errors, n_one_name_errors: 型検査の誤りの数と、そのうち one_name の数。
判定（事前に決める。d0 と d1 で決め、base は確かめ）:
  base で base_errors = 0 かつ struct_false = 0 でなければ、写しの作り方が誤っているので判定しない（記録して訂正する）。
  反証: d0 か d1 で struct_caught < n_alias、または struct_false > 0（式の類で決める「同じ」が、別名を見逃すか、別のものを同じとする）。
  支持: d0 と d1 で struct_caught = n_alias かつ struct_false = 0、かつ d1 で name_caught < n_alias
        （式の類は名前の付け方に依らず別名を見抜き、名前の一致による判断は、名前の付け方で変わる）。
  mixed: 式の類は全部見抜くが、d1 で name_caught = n_alias（名前の一致でも、含意を通して全部見抜けた。名前に依る差が現れない）。
開示（結果を見る前に分かっていること）:
  - #981 の after で、本物の体系は 796 ノード、796 類、衝突 0、base_errors 0。
  - d0 の別名は、名前まで同じ式なので、one_name が見抜く見込み。d1 は r_has が名前で原子を比べるので見逃す見込み。
    ただし r_has は含意（has_by_entail）を通るので、どこまで見逃すかは知らない。
  - 別名の表示語は「（別名）」を足したもの。表示語の検査（日本語だけで書く、など）で誤りが出るかは知らない。出れば記録する。
  - d1 で足す動詞の別名は、動詞どうしで深さ0の別名になる。one_name がそれを言うかは参考として記録し、判定には使わない。
  - 分割の細分は、名前の付け方を変えても類が変わらないように作ってある（類の番号を名前でなく式の正規形で決める）。
    だから式の類の側が別名を全部見抜くことは、ほぼ作りから従う。確かめるのは、本物の体系に足したときに、
    表示語以外の欄（holds・axis など）の違いで別名が分かれないこと、ほかの組を同じとしないこと、そして名前の側との差。
使い方:
  python exp/experiments/sys_same_by_structure.py base
  python exp/experiments/sys_same_by_structure.py d0
  python exp/experiments/sys_same_by_structure.py d1
"""
import contextlib
import copy
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DROP = ("display", "gloss")
STAGES = ("base", "d0", "d1")
SUF = "_alias"


def partition(N):
    names = sorted(N)
    cls = {q: 0 for q in names}

    def canon(x):
        if isinstance(x, str):
            return f"<{cls[x]}>" if x in N else json.dumps(x, ensure_ascii=False)
        if isinstance(x, dict):
            return "{" + ",".join(f"{json.dumps(k)}:{canon(v)}" for k, v in sorted(x.items())) + "}"
        if isinstance(x, list):
            return "[" + ",".join(sorted(canon(v) for v in x)) + "]"
        return json.dumps(x)

    rounds, n = 0, 1
    while True:
        rounds += 1
        keys = {q: (cls[q], canon({k: v for k, v in N[q].items() if k not in DROP})) for q in names}
        ids = {k: i for i, k in enumerate(sorted(set(keys.values())))}
        cls = {q: ids[keys[q]] for q in names}
        m = len(ids)
        if m == n:
            break
        n = m
    by = {}
    for q in names:
        by.setdefault(cls[q], []).append(q)
    return names, by, cls, rounds


def flow(d):
    return yaml.safe_dump(d, allow_unicode=True, default_flow_style=True, sort_keys=False, width=100000).strip()


def targets(nodes):
    verbs = {k for k in nodes if k.startswith("v_")}
    return [k for k, v in nodes.items()
            if isinstance(v.get("mod"), dict) and isinstance(v["mod"].get("of"), list) and v["mod"]["of"][0] in verbs]


def aliases(nodes, stage):
    xs = targets(nodes)
    add, verbs = {}, []
    if stage == "d1":
        for x in xs:
            v = nodes[x]["mod"]["of"][0]
            if v not in verbs:
                verbs.append(v)
        for v in verbs:
            a = copy.deepcopy(nodes[v])
            a["display"] = a["display"] + "（別名）"
            add[v + SUF] = a
    if stage in ("d0", "d1"):
        for x in xs:
            a = copy.deepcopy(nodes[x])
            a["display"] = a["display"] + "（別名）"
            if stage == "d1":
                a["mod"]["of"][0] = a["mod"]["of"][0] + SUF
            add[x + SUF] = a
    return xs, verbs, add


def inject(text, add):
    lines = text.split("\n")
    i = next(k for k, l in enumerate(lines) if l.startswith("individuals:"))
    new = [f"  {k}: {flow(v)}" for k, v in add.items()]
    return "\n".join(lines[:i] + new + lines[i:])


def pair_of(e):
    m = re.search(r"法則 (\S*?)one_name（.*?）に反する: (.*)$", e)
    if not m:
        return None
    b = dict(p.split("=", 1) for p in m.group(2).split(", ") if "=" in p)
    return frozenset(s.split(".")[-1] for s in (b.get("var1"), b.get("var2")) if s)


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    assert stage in STAGES, f"段は {STAGES} のどれか"
    out = ROOT / f"exp/experiments/results/sys_same_by_structure_{stage}.json"
    assert not out.exists(), f"{out.name} はもう記録してある（走らせ直さない）"
    src = ROOT / "exp/src/subj.yaml"
    text = src.read_text(encoding="utf-8")
    nodes = yaml.safe_load(text)["nodes"]
    xs, verbs, add = aliases(nodes, stage)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        shutil.copy(ROOT / "cscl.yaml", tmp / "cscl.yaml")
        shutil.copytree(ROOT / "cscl", tmp / "cscl", ignore=shutil.ignore_patterns("__pycache__"))
        (tmp / "exp").mkdir()
        shutil.copytree(ROOT / "exp/src", tmp / "exp/src", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(ROOT / "exp/tests", tmp / "exp/tests")
        (tmp / "exp/experiments/results").mkdir(parents=True)
        if add:
            (tmp / "exp/src/subj.yaml").write_text(inject(text, add), encoding="utf-8")
        sys.path[:0] = [str(tmp / "cscl/bootstrap/type_checker")]
        with contextlib.redirect_stdout(io.StringIO()):
            import type_checker as tc
            T, O, _ = tc.build()
        errs = list(tc.errors)
        N = {k: v for k, v in T.N.items()}
    pairs = [p for p in (pair_of(e) for e in errs) if p]
    n_set = {frozenset({x, x + SUF}) for x in xs}
    v_set = {frozenset({v, v + SUF}) for v in verbs}
    names, by, cls, rounds = partition(N)
    q = lambda s: f"subj.{s}"
    multi = [v for v in by.values() if len(v) > 1]
    ok_pairs = {frozenset({q(a), q(a + SUF)}) for a in list(xs) + list(verbs)} if add else set()
    false = [v for v in multi if frozenset(v) not in ok_pairs]
    alias_x = [x for x in xs if q(x + SUF) in N]
    s = {"n_alias": len(alias_x), "n_alias_verbs": len(verbs),
         "name_caught": sum(1 for x in alias_x if frozenset({x, x + SUF}) in pairs),
         "struct_caught": sum(1 for x in alias_x if cls.get(q(x)) == cls.get(q(x + SUF))),
         "struct_false": len(false),
         "verb_name_caught": sum(1 for v in verbs if frozenset({v, v + SUF}) in pairs),
         "n_nodes": len(names), "n_classes": len(by), "n_rounds": rounds,
         "base_errors": len(errs), "n_one_name_errors": sum(1 for e in errs if pair_of(e) is not None)}
    if stage != "base":
        if s["struct_caught"] < s["n_alias"] or s["struct_false"] > 0:
            s["verdict"] = "refuted"
        elif stage == "d1":
            s["verdict"] = "supported" if s["name_caught"] < s["n_alias"] else "mixed"
        else:
            s["verdict"] = "struct_ok"
    rows = {"aliases": {"nouns": xs, "verbs": verbs},
            "missed_by_name": {"items": [x for x in alias_x if frozenset({x, x + SUF}) not in pairs]},
            "missed_by_struct": {"items": [x for x in alias_x if cls.get(q(x)) != cls.get(q(x + SUF))]},
            "false_classes": {"items": false},
            "errors": {"items": errs[:200]},
            "summary 要約": s}
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    out.write_text(json.dumps({"rev": rev, "stage": stage, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False))


if __name__ == "__main__":
    main()
