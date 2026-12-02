"""h_identifier_point_by_layer_and_position（#1005）を確かめる: 読む位置の効き方は、層で変わるか。

仮説（exp.yaml）:
  h_identifier_point_by_layer_and_position: v_depend(label_token_positions, layer)
    読み: 読むトークン位置が点の重なりに効く度合いは、層に頼る。
前段: #1003（geo_point_by_token_position）。d3 の 760 文で、重なり（ほかの概念と余弦 0.999 以上の概念の数）は
  平均で読むと 層 8・14・20 で 10・12・14、最後のトークンで読むと 6・4・2 だった。
  三つの層だけなので、層の全体で確かめる。

手順:
  文字列・モデル・群・特徴は #1003 と同じ（geo_region_by_depth の関数をそのまま使う。render は depth 3）。
  一度の順伝播で、隠れ状態の層 1 から最後の層まで、全部の層で次の二つをとる。
    mean: 文のトークンの平均。last: 文の最後のトークン。
  層ごと・読み方ごとに、全体の平均を引いて、n_shared_point（ほかの概念との余弦が 0.999 以上の概念の数）を数える。
  d(L) = n_shared_point_mean(L) − n_shared_point_last(L)（読む位置の効き方）。
  rho = spearman(L, d(L))。p_rho は d を層のあいだで 2000 回並べ替えた帰無（default_rng(0)）で、|rho| 以上の割合。
  記録だけ: last の重なりが 0 になる層ごとに、#988 と同じ T・null_mean・p・gap（区画が式に沿う度合い）。
  途中保存: 文ごとのベクトル（float32）を results の .partial.pt に貯め、止まったらそこから続ける。
判定（事前に決める）:
  確かめ: 層 8・14・20 の n_shared_point が #1003 と同じ（mean 10・12・14、last 6・4・2）。違えば判定の前に開示する。
  支持: d の幅（最大 − 最小）が 5 以上、かつ |rho| ≥ 0.5、かつ p_rho ≤ 0.05。
  反証: d の幅が 2 以下（どの層でも、読む位置の効き方がほぼ同じ）。
  どちらでもなければ判定なし。
開示:
  - 層 8・14・20 の三点だけで見ると、d は 4・8・12 で、層とともに増えている。この仮説は、それを見て立てた。
    だから、判定は全部の層で行い、三点だけでは決めない。
  - 浅い層（層 1 付近）は、文の字面が似ていると点がほぼ重なりうる。重なりの数が大きくなることがあるが、そのまま数える。
  - #1003 の結果ファイルは上書きしない。
使い方:
  python exp/experiments/geo_point_by_layer_and_position.py
"""
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "exp/experiments/results/geo_point_by_layer_and_position.json"
PART = ROOT / "exp/experiments/results/geo_point_by_layer_and_position.partial.pt"
LINE = 0.999
CHECK = {8: (10, 6), 14: (12, 4), 20: (14, 2)}


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def vectors(g1, words):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(g1.MODEL)
    model = AutoModelForCausalLM.from_pretrained(g1.MODEL, dtype=torch.float32)
    model.eval()
    p = len(tok("「", add_special_tokens=False)["input_ids"])
    got = torch.load(PART) if PART.exists() else {}
    with torch.no_grad():
        for i, w in enumerate(words):
            if w in got:
                continue
            ids = tok("「" + w, add_special_tokens=False, return_tensors="pt")["input_ids"]
            q = ids.shape[1]
            assert q > p, w
            hs = model(ids, output_hidden_states=True).hidden_states
            got[w] = torch.stack([torch.stack([h[0, p:q].mean(0), h[0, q - 1]]) for h in hs[1:]]).float()
            if (i + 1) % 20 == 0:
                PART.parent.mkdir(parents=True, exist_ok=True)
                torch.save(got, PART)
                print(f"{i + 1}/{len(words)}", flush=True)
    PART.parent.mkdir(parents=True, exist_ok=True)
    torch.save(got, PART)
    return got


def shared(X):
    X = X - X.mean(0, keepdim=True)
    Xn = torch.nn.functional.normalize(X, dim=1)
    S = Xn @ Xn.T
    S.fill_diagonal_(-2)
    return int((S.max(1).values >= LINE).sum()), X


def main():
    assert not OUT.exists(), f"{OUT.name} はもう記録してある（走らせ直さない）"
    dp = load("depth", "exp/experiments/geo_region_by_depth.py")
    g1 = dp.first()
    N = dp.system()
    concepts = sorted(q for q, n in N.items() if isinstance(n, dict)
                      and isinstance(n.get("extends"), str) and isinstance(n.get("display"), str))
    text = {q: dp.render(N, q, 3) for q in concepts}
    feat = {q: dp.features(N, q) for q in concepts}
    groups = {}
    for q in concepts:
        groups.setdefault(N[q]["extends"], []).append(q)
    groups = {g: ms for g, ms in sorted(groups.items()) if len(ms) >= dp.MIN_GROUP}
    words = sorted(set(text.values()))
    vec = vectors(g1, words)
    idx = {q: i for i, q in enumerate(concepts)}
    A = torch.stack([vec[text[q]] for q in concepts]).double()
    nL = A.shape[1]
    summary = {"n_concepts": len(concepts), "n_texts": len(words), "n_groups": len(groups), "n_layers": nL}
    Ls, ds = [], []
    for k in range(nL):
        L = k + 1
        nm, _ = shared(A[:, k, 0])
        nl, Xl = shared(A[:, k, 1])
        summary[f"n_shared_point_mean_L{L}"] = nm
        summary[f"n_shared_point_last_L{L}"] = nl
        summary[f"d_L{L}"] = nm - nl
        Ls.append(L)
        ds.append(nm - nl)
        if nl == 0:
            T, nu, p, _ = dp.measure(groups, Xl, idx, feat)
            summary[f"T_last_L{L}"], summary[f"null_mean_last_L{L}"], summary[f"p_last_L{L}"] = T, nu, p
            summary[f"gap_last_L{L}"] = T - nu
        print(L, nm, nl, flush=True)
    rho = dp.spearman(Ls, ds)
    rng = np.random.default_rng(0)
    hits = sum(abs(dp.spearman(Ls, list(rng.permutation(ds)))) >= abs(rho) for _ in range(2000))
    summary["d_range"] = max(ds) - min(ds)
    summary["rho"] = rho
    summary["p_rho"] = hits / 2000
    summary["n_layers_last_zero"] = sum(summary[f"n_shared_point_last_L{L}"] == 0 for L in Ls)
    summary["reproduced"] = all((summary[f"n_shared_point_mean_L{L}"], summary[f"n_shared_point_last_L{L}"]) == v
                                for L, v in CHECK.items())
    if summary["d_range"] >= 5 and abs(rho) >= 0.5 and summary["p_rho"] <= 0.05:
        verdict = "support"
    elif summary["d_range"] <= 2:
        verdict = "refute"
    else:
        verdict = "none"
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    OUT.write_text(json.dumps({"_source": "exp/experiments/geo_point_by_layer_and_position.py", "_commit": rev, "model": g1.MODEL,
                               "rows": {"summary 要約": summary},
                               "judgment": {"h_identifier_point_by_layer_and_position": verdict}},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(verdict)


if __name__ == "__main__":
    main()
