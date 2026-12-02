"""h_signature_holds_underivable を確かめる: 導けなかった基礎の語（依存する・部分である・について述べる）を signature の層に移しても、体系は型検査を通るか。

仮説（claims.yaml）: v_depend(syntax.base, [ontology.depended, ontology.component, syntax.referrer])。
  読み（利用者の提案から）: #1101・#1108・#1115 で、depend・part・refer は他の語から導けなかった（原始）。
  導けない語は、ontology（定義する側の層）ではなく、signature（self・same・any の層）に置くべきかもしれない。
  この実験は、その移し替えが体系を壊さないかを測る。層を移すことの意味そのものは式にできていない（開示）。

手順:
  体系の写し（git archive の展開）の上で測る。リポジトリの体系は変えない。段は二つ。結果のファイルを段ごとに分ける。
    base: main の写しそのまま。
    after: cscl/library/ontology/ontology.yaml の base から、refer・depend・part の3行を取り除き、
           cscl/library/signature/signature.yaml の base（same の行の後）に、同じ3行をそのまま足す。ほかは変えない。
  集計（段ごと）: 型検査の誤りの数（tc.errors）、誤りの一覧（先頭 50）、
    各語の解決先（T.N に 'refer' / 'ontology.refer' のどちらがあるか。depend・part も同じ）。
判定（事前に決める）:
  base で誤りが 0 でなければ、土台が壊れているので判定しない（not_judged）。
  after で誤り 0 なら支持。誤りが 1 以上なら反証（誤りの中身を記録する）。

開示（結果を見る前に分かっていること）:
  - 体系の yaml には ontology.refer・ontology.depend・ontology.part と領域を書いた参照はない（grep で 0 件）。
    語は領域を書かずに参照され、型検査は「その領域、signature、ほかの領域にただ1つ」の順に解決する。
  - signature の語は領域を書かない名前（refer）になり、ontology の語は ontology.refer になる。検査器（Python）が
    'ontology.refer' のような名前を文字列で持っていれば、after で落ちる見込みがある。それも反証の根拠として記録する。
  - after・involve・exists は移さない（#1108・#1115 で、孤立した要素でしか分かれない・原子がない、と出た語）。
  - 支持でも、この PR では体系を移さない。移すかどうかは手で見てもらう。
使い方:
  python exp/experiments/sys_signature_holds_underivable.py base
  python exp/experiments/sys_signature_holds_underivable.py after
"""
import contextlib
import importlib
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STAGES = ("base", "after")
ONT = "cscl/library/ontology/ontology.yaml"
SIG = "cscl/library/signature/signature.yaml"
LINES = ["  refer: {display: について述べる, arity: 2, system_act: true}\n",
         "  depend: {display: 依存する, arity: 2}\n",
         "  part: {display: 部分である, arity: 2}\n"]
SAME = "  same: {display: 同じである, arity: 2}\n"
WORDS = ("refer", "depend", "part")


def make_tree(stage, rev):
    tmp = Path(tempfile.mkdtemp(prefix=f"shu_{stage}_"))
    arc = subprocess.run(["git", "archive", rev], cwd=ROOT, capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(tmp)], input=arc, check=True)
    if stage == "after":
        o, s = tmp / ONT, tmp / SIG
        ot, st = o.read_text(encoding="utf-8"), s.read_text(encoding="utf-8")
        assert all(ot.count(x) == 1 for x in LINES) and st.count(SAME) == 1, "書き換える行が main と違う"
        for x in LINES:
            ot = ot.replace(x, "")
        st = st.replace(SAME, SAME + "".join(LINES))
        o.write_text(ot, encoding="utf-8")
        s.write_text(st, encoding="utf-8")
    return tmp


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    assert stage in STAGES, f"段は {STAGES} のどれか"
    out = ROOT / f"exp/experiments/results/sys_signature_holds_underivable_{stage}.json"
    assert not out.exists(), f"{out.name} はもう記録してある（走らせ直さない）"
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    tree = make_tree(stage, rev)
    sys.path[:0] = [str(tree / "cscl/bootstrap/type_checker")]
    crash = None
    errs = []
    names = {}
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            tc = importlib.import_module("type_checker")
            assert Path(tc.__file__).resolve().is_relative_to(tree.resolve()), "写しの型検査を読んでいない"
            T, O, _ = tc.build()
        errs = [str(e) for e in tc.errors]
        for w in WORDS:
            names[w] = {"bare": w in T.N, "ontology": f"ontology.{w}" in T.N}
    except Exception as e:
        crash = f"{type(e).__name__}: {e}"
    n_err = len(errs) + (1 if crash else 0)
    s = {"base_errors": n_err, "crashed": 1 if crash else 0}
    if stage == "base":
        s["verdict_support"] = None
    else:
        s["verdict_support"] = 1 if n_err == 0 else 0
    rows = {"summary 要約": s, "resolve 解決先": names, "errors 誤り": {"crash": crash, "list": errs[:50]}}
    out.write_text(json.dumps({"rev": rev, "stage": stage, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False))
    print(json.dumps(names, ensure_ascii=False))
    if crash:
        print(crash)
    for e in errs[:20]:
        print(e)


if __name__ == "__main__":
    main()
