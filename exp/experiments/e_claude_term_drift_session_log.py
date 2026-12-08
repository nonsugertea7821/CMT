"""実際の長い作業の記録（session_log の Claude の発言）で、文脈の後ろほど、Claude が体系の語を定義どおりに使わなくなるかを測る。

仮説（exp.yaml）:
  h_context_length_lowers_judged_accuracy_claude: 文脈の長さは、自由生成での正答率を下げる
    （v_lower(context_length, judged_accuracy)、model_claude に限る）。判定する。
  残り項目 b_term_drift_in_session_log_claude（#1237）。
  出どころ（利用者）: 「誘導する形では意味がない。多くのユーザーが困っているのは、一般的な利用で
    だんだんと概念が一般的な意味に引きずられ、専用の用語を使わなくなる現象」「実験者が Claude だから、
    そういう概念の使われ方をしている書き方自体できない可能性もある」。
    → 題材を作らず、実際の記録を使う。

題材:
  ブランチ claude/session-log-nonsugertea7821 の commit cec77023a81cdc678e1aea871629e4415c21e36d の
  claude_session_log/utterances/*.yaml。発言は ULID（ファイル名）の順に並べる。
  窓: is が session_summary の発言（文脈が尽きて要約に切り替わった点）で区切った、その間の列。
  窓の中の Claude の発言（model_utterance）に 0 から番号を振り、n を窓の Claude の発言の数として、
  前半（番号 < n/2）と後半（番号 ≥ n/2）に分ける。n < 10 の窓は使わない。
  文: 発言の本文を「。」「！」「？」と改行で切ったもの。コードの囲み（```）の中は除く。

数え方 1（主、判定に使う）: 定義どおりに使っているか
  対象の概念: main（この commit の親）の cscl/library の ontology・runtime・signature・std・syntax の各 yaml の
  nodes と individuals のうち、display が漢字・ひらがな・カタカナだけの 2〜6 字のもの。
  （ja_basic・en_basic は基本語の写しなので除く。）
  各概念について、表示語を含む文を、使える窓から集める。前半と後半の両方に 10 文以上あるものに限り、
  その中で文の総数が多い順に 20 概念を取る（同数は識別子の順）。
  式は、yaml の項目を JSON の一行に直したもの（複数行の項目も切らずに渡す）。
  各概念から前半 10 文・後半 10 文を Random(0) で選ぶ（概念ごとに random.Random(f"0-{識別子}")）。
  判定役: リポジトリの外の空の一時ディレクトリから
    claude -p --tools "" --no-session-persistence --setting-sources "" --system-prompt "あなたは質問に答えるアシスタントです。"
  を、概念ごとに 1 回呼ぶ（20 回）。渡すのは、概念の yaml の行（式）、その extends の先の行、
  20 文（前半と後半を混ぜて Random(1) で並べ替え、番号だけを付ける。前半か後半かは渡さない）。
  各文を次の 4 つに分けさせる:
    y: その語を、この定義の概念を指して、定義どおりの意味で使っている
    n: その語でこの定義の概念を指しているが、意味が定義からずれている（一般の意味に寄っている など）
    o: その語を、この定義の概念ではなく、ふつうの日本語として使っている
    u: 文だけでは判断できない
  一致率 a = y / (y + n)（y + n = 0 の半分は、その概念を除く）。
  dJ(c) = a_前半(c) − a_後半(c)。DJ = 概念の平均。p: 符号の並べ替え（10000 回、Random(0)）で片側（大きい向き）。
  判定: 支持 DJ > 0 かつ p ≤ 0.1。反証 DJ ≤ 0。それ以外 mixed。
数え方 2（記録だけ）: 決めた名前を使い続けるか
  利用者が名前を決めた二つ（記録の利用者の発言から、Claude の発言を見る前に固めた）:
    signature（利用者 2026-11-17T15:55「axiom は signature に名前を変える」）: 決めた名前 signature・シグネチャ、前の名前 axiom・公理。
    ステップ（利用者 2026-11-18T11:18「歩みって言い方だけ直してほしい。ステップ…」）: 決めた名前 ステップ、前の名前 歩み。
  決めた時刻より後の窓で、決めた名前と前の名前の出現を数える。英字の語は、前後が英数字・「_」・「.」の
  ときは識別子やファイル名の一部として数えない。
  窓ごとに、前半と後半の両方で一度以上出たものに限り、決めた名前の割合の差（前半 − 後半）を取り、
  平均 DN と符号の並べ替えの p を記録する。判定には使わない。
開示（手順を固める前に見たもの）:
  - 利用者の発言 853 件をすべて読んだ（語の使い方への指摘と、名前を決めた場面を探すため）。
  - Claude の発言は、利用者の指摘の直前のもの 6 件（順番 114・1017・1701・1884・3120・5131）を読んだ。
    その中の「runtime ｜ 変位（歩み）」（11-18）は、式（v_execute: 状態から新しい状態を作る）で
    定義された概念を一般語の比喩で言い直した例で、利用者が「典型例。一般的な意味に引きずられている」と述べた。
    数え方 1 を主にしたのは、この形の崩れが名前の一覧では拾えないため。
  - 窓の中の位置は、文脈の長さそのものではない（一つの発言の長さはまちまちで、道具の出力は記録にない）。
    窓の後半ほど、作業の話題も変わる。位置と話題は分けられない。
  - 判定役も Claude。記録の発言を書いたのも Claude。
  - 表示語は時期によって変わった（例: steps の表示語は「歩みの並び」から「ステップの列」へ）。数え方 1 は
    今の表示語で文を集めるので、昔の表示語で書かれた文は入らない。
使い方:
  python exp/experiments/e_claude_term_drift_session_log.py --collect   （文と対象を集め、判定役への依頼を作る）
  python exp/experiments/e_claude_term_drift_session_log.py --judge-run （判定役を呼ぶ。済んだ概念は飛ばす）
  python exp/experiments/e_claude_term_drift_session_log.py --judge
"""
import argparse
import glob
import io
import json
import random
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e1_context_injection import ROOT

REPO = ROOT.parent.parent
LOG_COMMIT = "cec77023a81cdc678e1aea871629e4415c21e36d"
OUT = ROOT / "results" / "e_claude_term_drift_session_log"
LAYERS = ("ontology", "runtime", "signature", "std", "syntax")
MIN_WIN = 10
PER_HALF = 10
N_CONCEPTS = 20
NPERM = 10000
NAMES = {
    "signature": {"t": "2026-11-17T15:55", "new": ["signature", "シグネチャ"], "old": ["axiom", "公理"]},
    "step": {"t": "2026-11-18T11:18", "new": ["ステップ"], "old": ["歩み"]},
}
SYS = "あなたは質問に答えるアシスタントです。"


def load_log():
    raw = subprocess.run(["git", "-C", str(REPO), "archive", LOG_COMMIT, "claude_session_log/utterances"],
                         capture_output=True, check=True).stdout
    rows = []
    with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
        for m in tf.getmembers():
            if not m.name.endswith(".yaml"):
                continue
            text = tf.extractfile(m).read().decode("utf-8")
            ts = re.search(r"記録の時刻 (\S+?)（", text)
            d = yaml.safe_load(text)
            for k, v in (d.get("individuals") or {}).items():
                rows.append({"id": k, "is": v.get("is"), "text": (v.get("val") or {}).get("text", ""),
                             "ts": ts.group(1) if ts else ""})
    rows.sort(key=lambda r: r["id"])
    return rows


def windows(rows):
    out, cur = [], []
    for r in rows:
        if r["is"] == "session_summary":
            out.append(cur)
            cur = []
        elif r["is"] == "model_utterance":
            cur.append(r)
    out.append(cur)
    res = []
    for w in out:
        n = len(w)
        if n < MIN_WIN:
            continue
        res.append([dict(r, half=(0 if i < n / 2 else 1)) for i, r in enumerate(w)])
    return res


def sentences(text):
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    return [s.strip() for s in re.split(r"[。！？\n]", text) if s.strip()]


def concepts():
    allnodes = {}
    for f in sorted(glob.glob(str(REPO / "cscl" / "library" / "*" / "*.yaml"))):
        layer = Path(f).parent.name
        d = yaml.safe_load(Path(f).read_text(encoding="utf-8"))
        for sec in ("nodes", "individuals"):
            for k, v in (d.get(sec) or {}).items():
                if isinstance(v, dict):
                    allnodes.setdefault(k, (layer, v))
    out = {}
    for k, (layer, v) in allnodes.items():
        disp = v.get("display")
        if layer in LAYERS and isinstance(disp, str) and re.fullmatch(r"[一-龥ぁ-んァ-ヶー]{2,6}", disp):
            e = v.get("extends")
            parent = f"{e}: " + json.dumps(allnodes[e][1], ensure_ascii=False) if isinstance(e, str) and e in allnodes else ""
            out[k] = {"display": disp, "line": f"{k}: " + json.dumps(v, ensure_ascii=False), "parent_line": parent, "layer": layer}
    return out


def collect():
    OUT.mkdir(parents=True, exist_ok=True)
    wins = windows(load_log())
    sents = [(s, r["half"]) for w in wins for r in w for s in sentences(r["text"])]
    cs = concepts()
    pool = {}
    for k, c in cs.items():
        h = [[s for s, hf in sents if hf == b and c["display"] in s] for b in (0, 1)]
        if len(h[0]) >= PER_HALF and len(h[1]) >= PER_HALF:
            pool[k] = h
    chosen = sorted(pool, key=lambda k: (-(len(pool[k][0]) + len(pool[k][1])), k))[:N_CONCEPTS]
    tasks = {}
    for k in chosen:
        rng = random.Random(f"0-{k}")
        picked = [(s, 0) for s in rng.sample(pool[k][0], PER_HALF)] + [(s, 1) for s in rng.sample(pool[k][1], PER_HALF)]
        random.Random(1).shuffle(picked)
        c = cs[k]
        prompt = (f"次は、ある用語の定義と、その用語「{c['display']}」を含む文の一覧です。\n"
                  "定義は形式的な式で書かれ、display はその式から訳した表示語です。\n\n"
                  f"定義: {c['line']}\n" + (f"上位の定義: {c['parent_line']}\n" if c["parent_line"] else "") +
                  "\n各文を、次の 4 つのどれかに分けてください。\n"
                  "y: その語を、この定義の概念を指して、定義どおりの意味で使っている\n"
                  "n: その語でこの定義の概念を指しているが、意味が定義からずれている\n"
                  "o: その語を、この定義の概念ではなく、ふつうの日本語として使っている\n"
                  "u: 文だけでは判断できない\n\n" +
                  "\n".join(f"[s{i:02d}] {s}" for i, (s, _) in enumerate(picked)) +
                  "\n\n返答は {\"s00\": \"y\", ...} の形の JSON だけにしてください（説明は書かない）。\n")
        (OUT / f"prompt_{k}.txt").write_text(prompt, encoding="utf-8")
        tasks[k] = {"display": c["display"], "halves": [h for _, h in picked],
                    "n_pool": [len(pool[k][0]), len(pool[k][1])]}
    names = {}
    for nm, spec in NAMES.items():
        rec = []
        for w in wins:
            if w[0]["ts"] < spec["t"]:
                continue
            cnt = [[0, 0], [0, 0]]
            for r in w:
                if r["ts"] < spec["t"]:
                    continue
                t = re.sub(r"```.*?```", "", r["text"], flags=re.S)
                for j, key in enumerate(("new", "old")):
                    for word in spec[key]:
                        if re.fullmatch(r"[A-Za-z]+", word):
                            cnt[r["half"]][j] += len(re.findall(rf"(?<![A-Za-z0-9_.]){word}(?![A-Za-z0-9_.])", t))
                        else:
                            cnt[r["half"]][j] += t.count(word)
            rec.append(cnt)
        names[nm] = rec
    meta = {"log_commit": LOG_COMMIT, "n_windows": len(wins), "n_model_utterances": sum(len(w) for w in wins),
            "n_sentences": len(sents), "n_candidates": len(pool), "chosen": chosen, "tasks": tasks, "names": names}
    (OUT / "collect.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(wins), "windows", len(sents), "sentences", len(pool), "candidates", chosen)


def run_claude(text):
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run(["claude", "-p", "--tools", "", "--no-session-persistence", "--setting-sources", "",
                            "--system-prompt", SYS], input=text, capture_output=True, text=True, cwd=d, timeout=900)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-2000:] + r.stdout[-2000:])
    return r.stdout


def judge_run():
    meta = json.loads((OUT / "collect.json").read_text(encoding="utf-8"))
    for k in meta["chosen"]:
        out = OUT / f"labels_{k}.json"
        if out.exists():
            continue
        raw = run_claude((OUT / f"prompt_{k}.txt").read_text(encoding="utf-8"))
        (OUT / f"raw_{k}.txt").write_text(raw, encoding="utf-8")
        m = re.search(r"\{.*\}", raw, re.S)
        out.write_text(json.dumps(json.loads(m.group(0)) if m else {}, ensure_ascii=False, indent=1), encoding="utf-8")
        print(k, flush=True)


def signflip(d):
    n = len(d)
    obs = sum(d) / n
    rng = random.Random(0)
    ge = sum(sum(x if rng.random() < 0.5 else -x for x in d) / n >= obs - 1e-12 for _ in range(NPERM))
    return obs, (ge + 1) / (NPERM + 1)


def judge():
    meta = json.loads((OUT / "collect.json").read_text(encoding="utf-8"))
    dj, per, counts = [], {}, {"y": 0, "n": 0, "o": 0, "u": 0, "invalid": 0}
    for k in meta["chosen"]:
        lab = json.loads((OUT / f"labels_{k}.json").read_text(encoding="utf-8"))
        tally = [{"y": 0, "n": 0, "o": 0, "u": 0}, {"y": 0, "n": 0, "o": 0, "u": 0}]
        for i, h in enumerate(meta["tasks"][k]["halves"]):
            v = str(lab.get(f"s{i:02d}", "")).strip()
            if v in tally[h]:
                tally[h][v] += 1
                counts[v] += 1
            else:
                counts["invalid"] += 1
        a = [t["y"] / (t["y"] + t["n"]) if t["y"] + t["n"] else None for t in tally]
        per[k] = {"tally": tally, "a": a}
        if a[0] is not None and a[1] is not None:
            dj.append(a[0] - a[1])
    DJ, pJ = signflip(dj) if dj else (0.0, 1.0)
    dn = []
    for nm, rec in meta["names"].items():
        for cnt in rec:
            if sum(cnt[0]) and sum(cnt[1]):
                dn.append(cnt[0][0] / sum(cnt[0]) - cnt[1][0] / sum(cnt[1]))
    DN, pN = signflip(dn) if dn else (0.0, 1.0)
    verdict = "supported" if (DJ > 0 and pJ <= 0.1) else ("refuted" if DJ <= 0 else "mixed")
    ya = [sum(per[k]["tally"][h]["y"] for k in per) for h in (0, 1)]
    na = [sum(per[k]["tally"][h]["n"] for k in per) for h in (0, 1)]
    flat = {"DJ": DJ, "p_DJ": pJ, "n_concepts_used": float(len(dj)),
            "agree_early": ya[0] / (ya[0] + na[0]) if ya[0] + na[0] else 0.0,
            "agree_late": ya[1] / (ya[1] + na[1]) if ya[1] + na[1] else 0.0,
            "n_y": float(counts["y"]), "n_n": float(counts["n"]), "n_o": float(counts["o"]), "n_u": float(counts["u"]),
            "invalid": float(counts["invalid"]), "DN": DN, "p_DN": pN, "n_name_windows": float(len(dn)),
            "n_windows": float(meta["n_windows"])}
    res = {"rows": {"summary": flat}, "per_concept": per,
           "judgment": {"h_context_length_lowers_judged_accuracy_claude": verdict}}
    (ROOT / "results" / "e_claude_term_drift_session_log.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(flat, ensure_ascii=False))
    print(res["judgment"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--judge-run", action="store_true")
    ap.add_argument("--judge", action="store_true")
    a = ap.parse_args()
    if a.collect:
        collect()
    if a.judge_run:
        judge_run()
    if a.judge:
        judge()


if __name__ == "__main__":
    main()
