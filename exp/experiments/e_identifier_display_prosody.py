"""h_identifier_read_with_display_and_prosody（#945）: 使い方をまたぐ一貫性は、識別子・表示語・韻律句の組に依るか。

仮説（exp.yaml）: v_rely(cross_usage_consistency, [syntax.identifier, syntax.display, prosodic_phrase])
  読み（登録 094e945）: モデルは事前学習の傾向から字面を見る（h_model_reads_by_name 反証・h_model_reads_by_word mixed）。
  だから識別子だけでは読まれず、表示語と韻律を組にして渡すと、使い方をまたいで一貫して読まれる。

手順（E58 e58_cross_usage_consistency.py の near をそのまま下敷きにする。違うのは、概念の呼び方だけ）:
  題材: concepts_ja.json の G2c（再定義が元の意味と衝突する 24 概念）と definition_choice_ja.json の言い換え。
  使い方: apply・para・explain・recite（E58 の measure をそのまま使う。margin > 0 を従ったとする）。
  条件（どれも near: 設問の直前に「次の定義に従うこと。」と定義文を置く）:
    disp         E58 の near のまま（表示語 L で呼ぶ。再現の確かめ）。
    id           モデルに渡す文字列のすべて（定義文・設問・選択肢・暗唱の問いと答え）で、L を意味のない識別子 X に置き換える。
    id_disp      同じく、L を「X（L）」に置き換える（識別子に表示語を添える）。
    id_disp_pros id_disp に加えて、定義文に句の切れ目の「、」を入れる。
                 規則は #1127（geo_region_by_prosody.py）の BOUND をそのまま使う: 助詞 の・で・を・に・が・と・は・へ・も の直後に
                 漢字かカタカナが続くところに「、」を一つ。L の中には入れない（L を一時的に印に置き換えてから入れ、戻す）。
  識別子 X: E41 と同じ音節表から 3 音節を random.Random(0) で概念ごとに引く（重ならない）。
  置き換えは文字列の置換（str.replace）。L が別の語の一部にも現れるとき（例: 「週」と「週末」）は、そこも置き換わる。
  モデル: M1 = Qwen/Qwen2.5-1.5B-Instruct（float32）、M2 = Qwen/Qwen3-4B（bfloat16）。学習しない。重みはローカルのキャッシュから。

量（モデル・条件ごと、24 概念）: acc_u、joint（四つとも margin > 0 の割合）。E58 の summarize をそのまま使う。
  比べ: A = joint(id_disp) − joint(id)（表示語を添える効き）、B = joint(id_disp_pros) − joint(id_disp)（句切りを足す効き）。
  それぞれ、概念ごとの「四つとも従う」の 0/1 で、片側の正確な McNemar（増えた向き）の p を出す。

判定（事前に決める）:
  支持: 両方のモデルで、A > 0 かつ p_A ≤ 0.1、かつ B > 0 かつ p_B ≤ 0.1。
  反証: 両方のモデルで、A ≤ 0 か B ≤ 0（組の一部が何も足さない）。
  それ以外は mixed。
  記録だけ: disp の joint と E58 の near の joint の差（再現の確かめ）、joint(id) − joint(disp)。

開示（結果を見る前に分かっていること）:
  - E58 の near の joint は M1 0.458・M2 0.708。
  - G2c は、再定義が元の意味と衝突する概念。表示語は元の意味を連れてくるので、識別子だけ（id）のほうが一貫が高くなる見込みもある。
    そうなれば A ≤ 0 で反証に向く。これは仮説の読み（字面で読むので表示語が要る）と逆の向きで、どちらに出ても設計に効く。
  - 24 概念では検出力が低い（E58 と同じ）。p の閾を 0.1 にしたのはそのため。
  - 書き言葉の「、」は韻律の粗い代わりでしかない（#1127 と同じ）。L4 の数え方（h_ja_text_needs_prosody）はまだ決まっていない。
    ここでは #1127 の規則をそのまま使い、数え方は決めない。
  - #1127（h_prosody_anchors_region）は、同じ規則の「、」で区画への落ち方が上がらず反証だった。
  - 事前の確かめ（モデルを読まず、組んだ文字列だけを見た）: 顧客の定義文は
    「mimeku（顧客）：当プロジェクトでは、契約を、締結済みの、法人だけを、指す。個人と、未契約の、法人はmimeku（顧客）に、含まない。」
    になる。規則は粗く、句の切れ目でないところ（「未契約の、法人」）にも入る。
使い方:
  python exp/experiments/e_identifier_display_prosody.py --model Qwen/Qwen2.5-1.5B-Instruct
  python exp/experiments/e_identifier_display_prosody.py --model Qwen/Qwen3-4B --dtype bfloat16
  python exp/experiments/e_identifier_display_prosody.py --judge
  出力: results/e_identifier_display_prosody_<model>.json（モデルごと）、results/e_identifier_display_prosody.json（判定）
"""
import argparse
import json
import random
import re
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e58_cross_usage_consistency as e58
from e1_context_injection import ROOT, Runner

CONDS = ("disp", "id", "id_disp", "id_disp_pros")
MODELS = ("Qwen2.5-1.5B-Instruct", "Qwen3-4B")
SYL = ["ka", "ki", "ku", "ke", "ko", "sa", "shi", "su", "se", "so", "ta", "te", "to", "na", "ni", "nu", "ne",
       "no", "ha", "hi", "fu", "he", "ho", "ma", "mi", "mu", "me", "mo", "ra", "ri", "ru", "re", "ro"]
BOUND = re.compile(r'(?<=[^\s、])([のでをにがとはへも])(?=[一-鿿゠-ヿ])')
MARK = ""
E58_NEAR = {"Qwen2.5-1.5B-Instruct": 0.4583333333333333, "Qwen3-4B": 0.7083333333333334}


def names(labels):
    rng = random.Random(0)
    used, out = set(), {}
    for L in labels:
        while True:
            w = "".join(rng.choice(SYL) for _ in range(3))
            if w not in used:
                used.add(w)
                out[L] = w
                break
    return out


def pros(text, L):
    t = text.replace(L, MARK)
    t = BOUND.sub(r"\1、", t)
    return t.replace(MARK, L)


class Swap:
    def __init__(self, r, sub):
        self.r, self.sub = r, sub
        self.tok, self.model = r.tok, r.model

    def render(self, system, user):
        return self.r.render(system, self.sub(user))

    def logits_12(self, text, cache=None):
        return self.r.logits_12(text, cache)


def measure(r, cond, it, defs, pair, X):
    L = it["defs"][0]
    d = dict(defs)
    if cond == "id_disp_pros":
        d[L] = pros(defs[L], L)
    to = {"disp": L, "id": X, "id_disp": f"{X}（{L}）", "id_disp_pros": f"{X}（{L}）"}[cond]
    sub = (lambda s: s) if cond == "disp" else (lambda s: s.replace(L, to))
    orig_nll = e58.nll

    def nll(rr, prompt, answer):
        return orig_nll(r, prompt, sub(answer))

    e58.nll = nll
    try:
        return e58.measure(Swap(r, sub), "near", it, d, pair)
    finally:
        e58.nll = orig_nll


def mcnemar_up(old, new):
    b = sum(1 for o, n in zip(old, new) if n and not o)
    c = sum(1 for o, n in zip(old, new) if o and not n)
    m = b + c
    p = sum(comb(m, k) for k in range(b, m + 1)) / 2 ** m if m else 1.0
    return b, c, p


def run(args):
    data = json.loads((ROOT / "data" / "concepts_ja.json").read_text(encoding="utf-8"))
    defs = data["defs"]
    items = [it for it in data["items"] if it["group"] == "G2c"]
    choice = json.loads((ROOT / "data" / "definition_choice_ja.json").read_text(encoding="utf-8"))["items"]
    X = names([it["defs"][0] for it in items])
    r = Runner(args.model, args.dtype)
    res = {"model": args.model, "dtype": args.dtype, "names": X, "rows": {}, "summary": {}}
    for cond in CONDS:
        rows = {}
        for it in items:
            L = it["defs"][0]
            rows[L] = measure(r, cond, it, defs, choice[L], X[L])
            print(cond, L, {u: round(v, 3) for u, v in rows[L].items()}, flush=True)
        res["rows"][cond] = rows
        res["summary"][cond] = e58.summarize(rows)
    out = ROOT / "results" / f"e_identifier_display_prosody_{args.model.split('/')[-1]}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print({c: res["summary"][c]["joint"] for c in CONDS})


def judge():
    per = {}
    for m in MODELS:
        res = json.loads((ROOT / "results" / f"e_identifier_display_prosody_{m}.json").read_text(encoding="utf-8"))
        hit = {c: [all(res["rows"][c][k][u] > 0 for u in e58.USAGES) for k in sorted(res["rows"][c])] for c in CONDS}
        j = {c: res["summary"][c]["joint"] for c in CONDS}
        bA, cA, pA = mcnemar_up(hit["id"], hit["id_disp"])
        bB, cB, pB = mcnemar_up(hit["id_disp"], hit["id_disp_pros"])
        per[m] = {"joint": j, "acc": {c: res["summary"][c]["acc"] for c in CONDS},
                  "A": j["id_disp"] - j["id"], "p_A": pA, "b_A": bA, "c_A": cA,
                  "B": j["id_disp_pros"] - j["id_disp"], "p_B": pB, "b_B": bB, "c_B": cB,
                  "disp_minus_e58": j["disp"] - E58_NEAR[m], "id_minus_disp": j["id"] - j["disp"]}
    sup = all(v["A"] > 0 and v["p_A"] <= 0.1 and v["B"] > 0 and v["p_B"] <= 0.1 for v in per.values())
    ref = all(v["A"] <= 0 or v["B"] <= 0 for v in per.values())
    verdict = "support" if sup else "refute" if ref else "mixed"
    summary = {}
    for m, tag in zip(MODELS, ("M1", "M2")):
        v = per[m]
        for c in CONDS:
            summary[f"joint_{c}_{tag}"] = v["joint"][c]
        for k in ("A", "p_A", "B", "p_B", "disp_minus_e58", "id_minus_disp"):
            summary[f"{k}_{tag}"] = v[k]
    summary["verdict_support"] = int(sup)
    summary["verdict_refute"] = int(ref)
    out = {"rows": {"summary": summary}, "per_model": per, "verdict": verdict}
    (ROOT / "results" / "e_identifier_display_prosody.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(verdict)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--judge", action="store_true")
    args = ap.parse_args()
    if args.judge:
        judge()
    else:
        run(args)


if __name__ == "__main__":
    main()
