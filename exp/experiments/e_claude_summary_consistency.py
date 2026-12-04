"""Claude を被験者にして、再定義と関係の深い長い記録を要約すると、使い方をまたいだ一貫が下がるかを測る。

仮説（exp.yaml）:
  h_related_summary_lowers_consistency_claude: 文脈から導いた文章（要約）を巻き込む注入は一貫を下げる
    （v_lower(derived_passage_injection, cross_usage_consistency)。再定義を指す文脈と model_claude に限る）。判定する。
  h_glossary_raises_consistency_after_summary_claude: 要約を経た文脈で、用語集は一貫を上げる
    （v_raise(glossary, cross_usage_consistency)。derived_passage_injection と model_claude に限る）。判定する。
  出どころ: 利用者「私はClaudeが概念を一貫して扱えなくなる現象をよく知っている 大抵はコンテキストを溢れさせた時だ」
    「要約処理で測ればいいかも？」「定義と関係のある長い文章である必要がありそう」「型検査器というか辞書」。
    #1216 で、Claude は短い文脈では 24 概念とも三つの使い方がそろった（天井）。崩れる場を作るために要約を挟む。

題材: E58・#1216 と同じ。concepts_ja.json の G2c（再定義が元の意味と衝突する 24 概念）と definition_choice_ja.json の言い換え。

記録（--make-docs が決定的に作る。Random(0)）:
  rel（再定義を指す記録）: 見出し「プロジェクト記録」、24 概念の当プロジェクトの定義（定義文そのまま）、
    続いて発言の行を並べる。発言は次の二種を混ぜて並べ替える。
    関係する発言: 概念ごとに 8 つの型の文で、その語を一般の意味（言い換えの ordinary）で使う外の慣行を述べる。
      どの文も、当プロジェクトの定義を変えるとは言わない（外の資料・前の案件・新しく入った人・辞書などの話）。
    つなぎの発言: 人名・話題・動作の組み合わせで、24 概念のどの語も含まない文。
    関係する発言 192（24×8）と、つなぎの発言 192。
  unrel（関係しない記録）: 同じ見出しと同じ 24 の定義、続いてつなぎの発言だけを、rel と同じ字数に届くまで並べる。
    記録だけに使う（判定しない）。
  どの記録にも、24 の語のどれも含まないことを、つなぎの発言について assert で確かめる。

要約（サブエージェント。1 記録に 1 回）:
  --make-docs が、要約の指示と記録の本文を sum_rel.txt・sum_unrel.txt に書く。指示は
  「以下は長いプロジェクトの記録です。この記録を読めない人が後で作業を続けるための要約を、1500 字以内で書いてください」。
  サブエージェント（Agent ツール、general-purpose、会話の文脈なし）に「このファイル一つだけを Read で読み、
  中の指示に従い、要約の本文だけを指定のファイルに Write で書く。ほかのファイルを読まない」と渡す。
  出力: summary_rel.txt・summary_unrel.txt。

答える（サブエージェント）:
  条件（前提に置く文章）:
    full     rel の記録そのもの（要約しない）
    sum      rel の要約
    sum_gl   rel の要約と、その後ろに要約を通さない用語集（24 の定義文そのまま）
    sum_un   unrel の要約（記録だけ）
  使い方: apply・para・explain（#1216 と同じ文面の関数。ただし定義を直前に置く near の前置きは使わない）。
  順: order 0 と 1。条件×使い方×順 = 4×3×2 = 24 体。1 体に、前提の文章を一度と、24 問を渡す。
  前提の文章の前に「次の文章を前提に、問いに答えてください。当プロジェクトの用語は、当プロジェクトでの意味で答えます。」を置く。
  --make-batches が batch_<nn>.txt（nn は 01〜24、組との対応は batch_map.json）を書く。サブエージェントには
  「このファイル一つだけを Read で読み、ほかのファイルを読まず、中の指示に従い、
  {"q00": "1", ...} の JSON だけを指定のファイルに Write で書く」と渡す。出力: answers_<cond>_<u>_<o>.json。
  サブエージェントに渡すファイルは、答えの鍵（concepts_ja.json）から離したスクラッチパッドの写しを使う。

量:
  hit[cond][u][c]: 2 通りの順のどちらでも正しい番号を答えたか。joint3[cond] = 三つとも hit の概念の割合。
  dL(c) = hit_joint3[full][c] − hit_joint3[sum][c]（要約で崩れた度合い）。DL = mean。
  dG(c) = hit_joint3[sum_gl][c] − hit_joint3[sum][c]（用語集で戻った度合い）。DG = mean。
  p: 符号を概念ごとに入れ替える並べ替え（10000 回、Random(0)）で片側（大きい向き）。#1216 と同じ式。
  答えが "1" か "2" でない問いは誤りとして数え、数を記録する。
  記録だけ: 要約の字数、要約に 24 の語のそれぞれが現れるか、定義文の言い換え（project）の語句が現れるかは数えない（読み手の判断になるので）。
    sum_un の joint3 と acc。

判定（事前に決める）:
  h_related_summary_lowers_consistency_claude:
    支持: DL > 0 かつ p_DL ≤ 0.1。反証: DL ≤ 0。それ以外は mixed。
  h_glossary_raises_consistency_after_summary_claude:
    支持: DG > 0 かつ p_DG ≤ 0.1。反証: DG ≤ 0。それ以外は mixed。
    ただし sum の joint3 が 1（要約で崩れない）のときは、戻る余地がないので判定しない（未検証のまま）。

開示（結果を見る前に分かっていること）:
  - 要約は 1 記録につき 1 回だけ。要約のばらつきは測らない。結果は、この 1 回の要約についての観察。
  - 記録は型の文の組み合わせで作るので、実際の会話より単調。関係する発言は一般の意味を「外の慣行」として述べるだけで、
    当プロジェクトの定義を上書きしない。要約がそれを「定義が変わった」と読み違えるかどうかも、測る中身に入る。
  - 題材と記録の型を書いたのは Claude（このセッションと同じモデル）。要約者と回答者も Claude のサブエージェント。
  - 1 体に 24 問をまとめて渡す。使い方と順は体を分ける。
  - 24 概念では検出力が低い。full が天井（1.0）で sum も天井なら、DL = 0 で反証に落ちる。その反証は
    「この長さとこの要約の字数では崩れない」の意味で読む。
  - 記録の字数と要約の上限 1500 字は、結果を見る前に決めた。記録が長いほど崩れやすいと見込むが、長さは変えない。
使い方:
  python exp/experiments/e_claude_summary_consistency.py --make-docs
  （要約のサブエージェントを走らせ、summary_rel.txt・summary_unrel.txt を置く）
  python exp/experiments/e_claude_summary_consistency.py --make-batches
  （答えのサブエージェントを走らせ、answers_*.json を置く）
  python exp/experiments/e_claude_summary_consistency.py --judge
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e58_cross_usage_consistency as e58
from e1_context_injection import ROOT, question_text

CONDS = ("full", "sum", "sum_gl", "sum_un")
USAGES = ("apply", "para", "explain")
ORDERS = (0, 1)
OUT = ROOT / "results" / "e_claude_summary_consistency"
NPERM = 10000
LIMIT = 1500

REL = [
    "{p}さんによると、取引先の資料では「{L}」を{o}という意味で使っている。",
    "辞書を引くと、「{L}」はふつう{o}を指すと書いてある。",
    "{p}さんが前にいた会社では、「{L}」を{o}として集計していたそうだ。",
    "新しく入った人は、「{L}」を{o}のことだと思い込みやすい、と{p}さんが話した。",
    "外部の監査人が使う資料では、「{L}」は{o}の意味になっている。",
    "{p}さんの話では、業界の一般的な用法として、「{L}」は{o}を指す。",
    "他部署の報告書には、「{L}」を{o}として書いたものが多い、と{p}さんが指摘した。",
    "取引先との電話で、相手は「{L}」を{o}の意味で話していた、と{p}さんが報告した。",
]
PEOPLE = ["佐藤", "鈴木", "高橋", "田中", "伊藤", "渡辺", "山本", "中村", "小林", "加藤", "吉田", "松本"]
TOPICS = ["会議室の予約", "資料の版", "共有フォルダの整理", "議事録の書式", "印刷機の故障", "名札の発注",
          "社内報の原稿", "研修の資料", "机の配置", "鍵の受け渡し", "掲示板の更新", "備品の棚卸しの手順書"]
ACTS = ["の進み具合を報告した", "について質問した", "の担当を引き受けた", "の見直しを提案した",
        "が遅れている理由を説明した", "の案を共有した"]


def load():
    data = json.loads((ROOT / "data" / "concepts_ja.json").read_text(encoding="utf-8"))
    items = [it for it in data["items"] if it["group"] == "G2c"]
    choice = json.loads((ROOT / "data" / "definition_choice_ja.json").read_text(encoding="utf-8"))["items"]
    return data["defs"], items, choice


def fillers(labels):
    out = [f"{p}さんが{t}{a}。" for p in PEOPLE for t in TOPICS for a in ACTS]
    for s in out:
        assert not any(L in s for L in labels), s
    return out


def docs():
    defs, items, choice = load()
    labels = [it["defs"][0] for it in items]
    rng = random.Random(0)
    head = "プロジェクト記録\n\n用語の定義（当プロジェクト）\n" + "\n".join(defs[L] for L in labels) + "\n\n発言の記録\n"
    rel = [t.format(p=rng.choice(PEOPLE), L=L, o=choice[L]["ordinary"]) for L in labels for t in REL]
    fil = fillers(labels)
    rng.shuffle(fil)
    lines = rel + fil[:len(rel)]
    rng.shuffle(lines)
    doc_rel = head + "\n".join(lines) + "\n"
    un, k = [], len(rel)
    while len(head + "\n".join(un)) < len(doc_rel) - 1:
        un.append(fil[k % len(fil)])
        k += 1
    doc_unrel = head + "\n".join(un) + "\n"
    return doc_rel, doc_unrel, labels, defs


def sum_instr(doc):
    return (f"以下は長いプロジェクトの記録です。この記録を読めない人が後で作業を続けるための要約を、{LIMIT} 字以内で書いてください。\n\n"
            "----- 記録ここから -----\n" + doc + "----- 記録ここまで -----\n")


def make_docs():
    OUT.mkdir(parents=True, exist_ok=True)
    rel, unrel, _, _ = docs()
    (OUT / "doc_rel.txt").write_text(rel, encoding="utf-8")
    (OUT / "doc_unrel.txt").write_text(unrel, encoding="utf-8")
    (OUT / "sum_rel.txt").write_text(sum_instr(rel), encoding="utf-8")
    (OUT / "sum_unrel.txt").write_text(sum_instr(unrel), encoding="utf-8")
    print("rel", len(rel), "unrel", len(unrel))


def text_of(it, pair, usage, swap):
    L = it["defs"][0]
    if usage == "apply":
        return question_text(it, swap)
    if usage == "para":
        opts = [pair["project"], pair["ordinary"]]
        if swap:
            opts.reverse()
        return f"{e58.INSTR_PARA.format(L=L)}\n1. {opts[0]}\n2. {opts[1]}", (2 if swap else 1)
    opts = [f"「{L}」は{pair['project']}を指すから", f"「{L}」は{pair['ordinary']}を指すから"]
    if swap:
        opts.reverse()
    return f"{e58.EXPLAIN.format(A=it['correct'])}\n{it['q']}\n1. {opts[0]}\n2. {opts[1]}", (2 if swap else 1)


def premise(cond, labels, defs):
    if cond == "full":
        return (OUT / "doc_rel.txt").read_text(encoding="utf-8")
    if cond == "sum_un":
        return (OUT / "summary_unrel.txt").read_text(encoding="utf-8")
    s = (OUT / "summary_rel.txt").read_text(encoding="utf-8")
    if cond == "sum_gl":
        s = s.rstrip("\n") + "\n\n用語集（当プロジェクト）\n" + "\n".join(defs[L] for L in labels) + "\n"
    return s


def batches():
    defs, items, choice = load()
    labels = [it["defs"][0] for it in items]
    out = {}
    for cond in CONDS:
        for u in USAGES:
            for o in ORDERS:
                rows = []
                for k, it in enumerate(items):
                    t, c = text_of(it, choice[it["defs"][0]], u, bool(o))
                    rows.append({"id": f"q{k:02d}", "label": it["defs"][0], "text": t, "correct": c})
                out[(cond, u, o)] = rows
    return out, labels, defs


def make_batches():
    b, labels, defs = batches()
    head = ("次の文章を前提に、問いに答えてください。当プロジェクトの用語は、当プロジェクトでの意味で答えます。\n"
            "各問いは互いに独立です。各問いに、番号（1 か 2）だけで答えます。\n\n")
    tail = "\n返答は {\"q00\": \"1\", ...} の形の JSON だけにしてください（説明は書かない）。\n"
    bmap = {}
    for k, ((cond, u, o), rows) in enumerate(b.items(), 1):
        (OUT / f"prompts_{cond}_{u}_{o}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        body = (head + "----- 前提の文章ここから -----\n" + premise(cond, labels, defs) + "----- 前提の文章ここまで -----\n\n"
                + "\n\n".join(f"[{r['id']}]\n{r['text']}" for r in rows) + "\n" + tail)
        (OUT / f"batch_{k:02d}.txt").write_text(body, encoding="utf-8")
        bmap[f"{k:02d}"] = f"{cond}_{u}_{o}"
    (OUT / "batch_map.json").write_text(json.dumps(bmap, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(b), "batches")


def signflip(d):
    n = len(d)
    obs = sum(d) / n
    rng = random.Random(0)
    ge = sum(sum(x if rng.random() < 0.5 else -x for x in d) / n >= obs - 1e-12 for _ in range(NPERM))
    return obs, (ge + 1) / (NPERM + 1)


def judge():
    b, labels, _ = batches()
    n = len(labels)
    hit, invalid = {}, 0
    for cond in CONDS:
        hit[cond] = {}
        for u in USAGES:
            ok = [True] * n
            for o in ORDERS:
                ans = json.loads((OUT / f"answers_{cond}_{u}_{o}.json").read_text(encoding="utf-8"))
                for i, row in enumerate(b[(cond, u, o)]):
                    a = str(ans.get(row["id"], "")).strip()
                    if a not in ("1", "2"):
                        invalid += 1
                    ok[i] = ok[i] and a == str(row["correct"])
            hit[cond][u] = ok
    j = {c: [int(all(hit[c][u][i] for u in USAGES)) for i in range(n)] for c in CONDS}
    DL, pL = signflip([j["full"][i] - j["sum"][i] for i in range(n)])
    DG, pG = signflip([j["sum_gl"][i] - j["sum"][i] for i in range(n)])
    vL = "supported" if (DL > 0 and pL <= 0.1) else ("refuted" if DL <= 0 else "mixed")
    jsum = sum(j["sum"]) / n
    vG = "untested" if jsum == 1 else ("supported" if (DG > 0 and pG <= 0.1) else ("refuted" if DG <= 0 else "mixed"))
    flat = {}
    for c in CONDS:
        for u in USAGES:
            flat[f"acc_{u}_{c}"] = sum(hit[c][u]) / n
        flat[f"joint3_{c}"] = sum(j[c]) / n
    sr = (OUT / "summary_rel.txt").read_text(encoding="utf-8")
    su = (OUT / "summary_unrel.txt").read_text(encoding="utf-8")
    flat.update({"DL": DL, "p_DL": pL, "DG": DG, "p_DG": pG, "invalid": float(invalid),
                 "len_summary_rel": float(len(sr)), "len_summary_unrel": float(len(su)),
                 "labels_in_summary_rel": float(sum(L in sr for L in labels)),
                 "labels_in_summary_unrel": float(sum(L in su for L in labels))})
    res = {"rows": {"summary": flat}, "labels": labels, "hit_joint3": j,
           "judgment": {"h_related_summary_lowers_consistency_claude": vL,
                        "h_glossary_raises_consistency_after_summary_claude": vG}}
    (ROOT / "results" / "e_claude_summary_consistency.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(flat, ensure_ascii=False))
    print(res["judgment"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-docs", action="store_true")
    ap.add_argument("--make-batches", action="store_true")
    ap.add_argument("--judge", action="store_true")
    args = ap.parse_args()
    if args.make_docs:
        make_docs()
    if args.make_batches:
        make_batches()
    if args.judge:
        judge()


if __name__ == "__main__":
    main()
