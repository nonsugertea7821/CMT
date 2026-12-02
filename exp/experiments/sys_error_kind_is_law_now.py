"""h_error_kind_is_law を今の検査器で測り直す（E38 #705 の続き）。

仮説（exp.yaml）:
  h_error_kind_is_law: v_depend(type_check_result, syntax.laws)
  型検査が退ける理由の種類が、体系の法則（syntax.laws の下位）で与えられるか。

前の測り（E38、b48a150）:
  A = 法則に帰せる誤り / 誤り = 101 / 170 = 0.594。決まらない（0.5 ≤ A < 0.9）。
  名指さない誤り 69 のうち 53 が「X: X は X の X（X）に来られない」の型（端の型の誤り）、7 が「X は動詞でない」。
  そのあと、端の型の検査が法則に移った（#926 で採用）。限定の検査 3 つも法則に移った（8ba9a06、h_spot_kind_checks_as_law 支持）。
  E38 の判定は、その前の検査器でのもの。今の検査器で同じ材料を数え直すと、判定が決まるかを問う。

材料（モデルは走らせない）: E38 と同じ。results/e37_writing_checker_version.json の cases のうち kind が written のもの。
  同じ (key, line) は1つに数える。E37・E38 のスクリプトと結果ファイルは走らせない・書き換えない。

手順: E38 の手順をそのまま使う（下のコードは E38 の写しで、変えたのは出力の場所と、この説明だけ）。
  今の木（この commit の体系と検査器）を一時の場所に写し、exp/src/subj.yaml の識別子の行を書いた行に置き換えて build() を呼ぶ。
  置き換える前の木の誤りが 0 でなければ止める。検査器が落ちた行は crashed に数え、分母から外す。
  法則に帰せる（attributable）: 誤りの文が「法則 <lid>（」で始まり <lid> が laws にある（named）か、
    law_given の govern の先に、文が名指すノードが属する（governed）。

判定（事前登録。E38 と同じ閾値）:
  A = 法則に帰せる誤り / 誤り（crashed を除く）。
  h_error_kind_is_law: A ≥ 0.9 なら支持。A < 0.5 なら反証。その間は決まらない（未検証のまま、観察だけ書く）。
  h_unnamed_error_is_law_given はすでに反証（E38）なので、ここでは判定しない（U は参考に書く）。

開示（結果を見る前に分かっていること）:
  - E38 の結果ファイルを読んだ。名指さない誤りの型と数は上のとおり。端の型の 53 が今は法則で名指されるなら、
    A は (101 + 53) / 170 ≈ 0.91 前後になる見込み。ただし誤りの数そのものも変わりうる（法則に移ると、
    1行に積む誤りの数や、落ちる行が変わる）ので、この見込みは判定に使わない。
  - 「X は動詞でない」「上位がない、または未定義」などは、法則に移ったかを読んでいない。
  - 体系は E38 のときから変わっている（概念が足され、subj.yaml の行も変わりうる）。置き換え先の行がなければ missing に数える。
  - 検査器の変化と体系の変化を分けない。問うのは「今の木で、誤りの種類が法則で与えられるか」。

出力: results/sys_error_kind_is_law_now.json
使い方:
  python exp/experiments/sys_error_kind_is_law_now.py
"""
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "exp/experiments/results"
OUT = RES / "sys_error_kind_is_law_now.json"
SUBJ = "exp/src/subj.yaml"
PARTS = ("cscl.yaml", "cscl", "exp/src", "exp/tests", "exp/experiments/results")
PROBE = r'''
import contextlib, io, json, re, sys
sys.path[:0] = ["cscl/bootstrap/type_checker"]
with contextlib.redirect_stdout(io.StringIO()):
    import type_checker as tc
    T, O, Dm = tc.build()
laws = O.get("laws") or {}
given = {lid: list(l.get("govern") or []) for lid, l in laws.items() if l.get("kind") == "law_given"}
tok = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+")
rows = []
for e in tc.errors:
    s = str(e)
    m = re.match(r"法則 (\S+?)（", s)
    named = m.group(1) if m and m.group(1) in laws else None
    node = next((t for t in tok.findall(s) if t in T.N), None)
    gov = sorted(lid for lid, ts in given.items() for t in ts if node is not None and t in T.N and T.is_a(node, t))
    rows.append({"text": s, "named": named, "node": node, "governed": gov})
print(json.dumps({"errors": rows, "law_given": given}, ensure_ascii=False))
'''


def lines_of(text):
    import yaml
    nodes = (yaml.safe_load(text) or {}).get("nodes") or {}
    out = {}
    for ln in text.split("\n"):
        k = ln.strip().split(":", 1)[0]
        if ln.startswith("  ") and not ln.startswith("   ") and k in nodes and k not in out:
            out[k] = ln
    return out


def copy_now(dst):
    tar = subprocess.run(["tar", "-c", *[p for p in PARTS if (ROOT / p).exists()]], cwd=ROOT,
                         capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(dst)], input=tar, check=True)


def probe(tree, key=None, line=None):
    f = tree / SUBJ
    orig = f.read_text(encoding="utf-8")
    try:
        if key is not None:
            cur = lines_of(orig).get(key)
            if cur is None or orig.count(cur + "\n") != 1:
                return {"missing": True}
            f.write_text(orig.replace(cur + "\n", line + "\n"), encoding="utf-8")
        out = subprocess.run([sys.executable, "-c", PROBE], cwd=tree, capture_output=True, text=True)
        if out.returncode != 0:
            return {"crashed": True, "stderr": out.stderr[-300:]}
        return json.loads(out.stdout.strip().splitlines()[-1])
    finally:
        f.write_text(orig, encoding="utf-8")


def shape(text):
    return re.sub(r"[A-Za-z_][A-Za-z0-9_.\[\]]*", "X", text)


def main():
    e37 = json.loads((RES / "e37_writing_checker_version.json").read_text(encoding="utf-8"))
    cases = {}
    for c in e37["cases"]:
        if c["kind"] == "written":
            cases.setdefault((c["key"], c["line"]), c)
    with tempfile.TemporaryDirectory() as td:
        tree = Path(td)
        copy_now(tree)
        base = probe(tree)
        if base.get("crashed") or base["errors"]:
            OUT.write_text(json.dumps({"base_errors": base}, ensure_ascii=False, indent=1), encoding="utf-8")
            sys.exit("base tree has errors")
        law_given = base["law_given"]
        rows = []
        for (key, line), c in sorted(cases.items()):
            r = probe(tree, key, line)
            rows.append({"key": key, "line": line, "src": c["src"], **r})
            print(key, "crashed" if r.get("crashed") else "missing" if r.get("missing") else len(r["errors"]), flush=True)

    rejected = [r for r in rows if not r.get("missing") and (r.get("crashed") or r["errors"])]
    judged = [r for r in rejected if not r.get("crashed")]
    errs = [e for r in judged for e in r["errors"]]
    named = [e for e in errs if e["named"]]
    unnamed = [e for e in errs if not e["named"]]
    governed_unnamed = [e for e in unnamed if e["governed"]]
    attributable = [e for e in errs if e["named"] or e["governed"]]
    A = len(attributable) / len(errs) if errs else None
    U = len(governed_unnamed) / len(unnamed) if unnamed else None

    def verdict(x, enough=True):
        if x is None or not enough:
            return "not_judged"
        return "support" if x >= 0.9 else "refute" if x < 0.5 else "undecided"

    summary = {
        "n_cases": len(rows),
        "n_missing": sum(1 for r in rows if r.get("missing")),
        "n_accepted": sum(1 for r in rows if not r.get("missing") and not r.get("crashed") and not r["errors"]),
        "n_rejected": len(rejected),
        "n_crashed": sum(1 for r in rejected if r.get("crashed")),
        "n_errors": len(errs),
        "n_named": len(named),
        "n_unnamed": len(unnamed),
        "n_governed_unnamed": len(governed_unnamed),
        "n_attributable": len(attributable),
        "attributable_rate": A,
        "governed_unnamed_rate": U,
        "n_lines_all_attributable": sum(1 for r in judged if all(e["named"] or e["governed"] for e in r["errors"])),
        "named_laws": dict(Counter(e["named"] for e in named).most_common()),
        "shapes": dict(Counter(shape(e["text"]) for e in errs).most_common()),
    }
    judgment = {
        "h_error_kind_is_law": verdict(A),
    }
    out = {"law_given": law_given, "summary": summary, "judgment": judgment, "rows": rows}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "shapes"}, ensure_ascii=False))
    print(json.dumps(judgment))


if __name__ == "__main__":
    main()
