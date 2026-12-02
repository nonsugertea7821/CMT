"""h_identifier_by_genus_chain を確かめる: 名前でしか分かれない組を、上位の鎖を一段足して（中間の概念）書き分ければ、識別子は式で決まるか。

仮説（claims.yaml、#979）: v_depend(syntax.identifier, [signature_class, syntax.extends])。
  読み: 名詞に限定を足すのでなく（#976 で法則 single に反した）、動詞の成り立つ状態でもなく（#981 で支持された別の解き方）、
  種差を中間の上位概念に置けば、どの識別子も名前を見ずに式だけで分かれ、型検査も通る。

手順:
  分割の細分は sys_identifier_by_verb_holds（#981）と同じ（関数をそのまま写した）。
  #981 の書き足し（入金する に new_kind と post）は main に入っているので、それを外した体系を土台にする。
  体系の写しを scratch（git archive の展開）に作り、写しの上で型検査を組み立てる。リポジトリの体系は変えない。
  段は二つ。結果のファイルを段ごとに分ける。
    base: main から、subj.v_pay の new_kind と post を外した体系（#981 の before と同じ形になる見込み）。
    after: base に、上位の鎖を一段足した体系。
  書き足しの決まり（結果を見る前に決める）:
    - 新しい中間の概念を一つ足す。名前 money_process、表示語 金額で測られる過程:
        money_process: {display: 金額で測られる過程, extends: process, mod: {of: [v_measure, to], with: money}}
      根拠: money（金額）は {of: [v_measure, from], with: process}、つまり過程を測る量である。
            sales（売上）は入金（payment）を金額で測る。だから入金は「金額で測られる過程」の一つと読める。
            中間の概念の種差は、money の文の向きを裏返したもので、新しい関係は足さない。
    - subj.payment（入金）の extends を process から money_process に替える。限定（mod）は変えない（限定は1つのまま）。
    - 承認（approval）・承認する（v_approve）・入金する（v_pay）には触らない。
    - 予測: 名詞の組（approval/payment）が上位で分かれ、それを to に持つ動詞の組（v_approve/v_pay）も細分で分かれる。
      中間の概念 money_process がほかの概念と衝突しないかも数える（衝突すれば反証の根拠になる）。
  集計（段ごと）: n_nodes, n_classes, n_collide_class, n_collide_nodes, n_rounds, base_errors, 衝突の類の一覧。
判定（事前に決める）:
  base で n_collide_class = 0 なら、土台が #981 の before と違う。判定しない（not_judged）で開示する。
  そうでなければ after で決める: n_collide_class = 0 かつ base_errors = 0 なら支持。
    衝突が残れば反証。base_errors > 0 なら、書き足しが体系を壊したので反証（誤りの中身を記録する）。
  base_errors は写しの上の型検査の数。ランナーの tc は写しを見ないので、この数が唯一の型検査の根拠になる（開示）。

開示（結果を見る前に分かっていること）:
  - #981 の before: 796 ノード、794 類、衝突 2 類（approval/payment、v_approve/v_pay）、base_errors 0。after で衝突 0、誤り 0。
  - その後 main は #981 以外にも変わっている。base の数が #981 の before と同じかは知らない。
  - 中間の概念に表示語の一意性や、extends の先の法則（process の下の法則）が当たるかは知らない。
  - 支持でも、#981 の書き足しを外すことは提案しない。種差の置き場が二通りあるかを確かめる。
使い方:
  python exp/experiments/sys_identifier_by_genus_chain.py base
  python exp/experiments/sys_identifier_by_genus_chain.py after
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
DROP = ("display", "gloss")
STAGES = ("base", "after")
SUBJ = "exp/src/subj.yaml"
PAY_NOW = "  v_pay: {display: 入金する, extends: v_perform, from: agent, to: payment, new_kind: money, post: [{is: part, from: new, to: from}, {is: exists, from: new}]}\n"
PAY_BASE = "  v_pay: {display: 入金する, extends: v_perform, from: agent, to: payment}\n"
PAYMENT_NOW = "  payment: {display: 入金, extends: process, mod: {of: [v_pay, to]}}\n"
PAYMENT_AFTER = ("  money_process: {display: 金額で測られる過程, extends: process, mod: {of: [v_measure, to], with: money}}\n"
                 "  payment: {display: 入金, extends: money_process, mod: {of: [v_pay, to]}}\n")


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
    return names, by, rounds


def make_tree(stage, rev):
    tmp = Path(tempfile.mkdtemp(prefix=f"gch_{stage}_"))
    arc = subprocess.run(["git", "archive", rev], cwd=ROOT, capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(tmp)], input=arc, check=True)
    p = tmp / SUBJ
    s = p.read_text(encoding="utf-8")
    assert s.count(PAY_NOW) == 1 and s.count(PAYMENT_NOW) == 1, "書き換える行が main と違う"
    s = s.replace(PAY_NOW, PAY_BASE)
    if stage == "after":
        s = s.replace(PAYMENT_NOW, PAYMENT_AFTER)
    p.write_text(s, encoding="utf-8")
    return tmp


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    assert stage in STAGES, f"段は {STAGES} のどれか"
    out = ROOT / f"exp/experiments/results/sys_identifier_by_genus_chain_{stage}.json"
    assert not out.exists(), f"{out.name} はもう記録してある（走らせ直さない）"
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    tree = make_tree(stage, rev)
    sys.path[:0] = [str(tree / "cscl/bootstrap/type_checker")]
    with contextlib.redirect_stdout(io.StringIO()):
        tc = importlib.import_module("type_checker")
        assert Path(tc.__file__).resolve().is_relative_to(tree.resolve()), "写しの型検査を読んでいない"
        T, O, _ = tc.build()
    errs = [str(e) for e in tc.errors]
    base_errors = len(errs)
    names, by, rounds = partition(T.N)
    classes = sorted((v for v in by.values() if len(v) > 1), key=lambda v: (-len(v), v))
    rows = {f"class {i}": {"size": len(v), "members": v} for i, v in enumerate(classes)}
    s = {"n_nodes": len(names), "n_classes": len(by), "n_collide_class": len(classes),
         "n_collide_nodes": sum(len(v) for v in classes), "n_rounds": rounds, "base_errors": base_errors}
    if stage == "base":
        s["verdict_support"] = None if not classes else 0
    else:
        s["verdict_support"] = 1 if not classes and base_errors == 0 else 0
    rows["summary 要約"] = s
    rows["errors 誤り"] = {"list": errs[:50]}
    out.write_text(json.dumps({"rev": rev, "stage": stage, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    for v in classes:
        print(len(v), v)
    print(json.dumps(s, ensure_ascii=False))
    for e in errs[:20]:
        print(e)


if __name__ == "__main__":
    main()
