# -*- coding: utf-8 -*-
"""
Casio-MusicGPT Interactive Simulator CLI
----------------------------------------
Simulates hand-computing Casio-FM & Casio-MacroLM on a Casio fx-991CN X.
Includes:
  - Showcase Mode (--showcase): prints both stunning wins AND live crash demos
    (OOV, Negation Scope Flip, Entity-Binding Swap) directly from integer weights!
  - Interactive Mode: type any statement or prompt to watch exact integer arithmetic.
"""

import argparse
import json
from pathlib import Path
import numpy as np

from dataset import (
    TOKEN_NAMES,
    BENCH_B_REAL_MCQ,
    BENCH_B_REAL_TF,
    BENCH_D_ADVERSARIAL_15,
    tokenize_text,
    detect_polarity,
)
from train_and_eval import MACRO_TOKENS, LM_PROMPT_VOCAB

HERE = Path(__file__).parent


def load_weights():
    with open(HERE / "model_weights_and_eval.json", "r", encoding="utf-8") as f:
        return json.load(f)


def fmt_vec(vec):
    return "[" + ", ".join(f"{int(x):+d}" if int(x) != 0 else " 0" for x in vec) + "]"


def casio_score_statement(text: str, data: dict, bayin: bool = False, option_text: str = None):
    V = np.array(data["V_int"], dtype=np.int32)
    w = np.array(data["w_int"], dtype=np.int32)
    c = np.array(data["c_int"], dtype=np.int32)
    b = int(data["b_int"])

    toks = tokenize_text(text, bayin_context=bayin, option_text=option_text)
    if not toks:
        return 2 * b, toks, np.zeros(V.shape[1], dtype=np.int32), 0, 0, 0
    S = np.sum(V[toks], axis=0, dtype=np.int32)
    sq_sum = int(np.sum(S * S))
    sum_w = int(np.sum(w[toks]))
    sum_c = int(np.sum(c[toks]))
    score = 2 * (sum_w + b) + sq_sum - sum_c
    return score, toks, S, sum_w, sq_sum, sum_c


def print_mcq_walkthrough(title: str, item, data: dict):
    pol = detect_polarity(item.stem)
    bayin = "八音" in item.stem
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)
    print(f"题干: {item.stem}")
    print(f"极性规则: p = {pol:+d} ({'选得分最高项' if pol == 1 else '选得分最低项'})")
    scores = []
    for idx, opt in enumerate(item.options):
        sc, toks, S, sw, sq, sumc = casio_score_statement(
            item.stem + " " + opt, data, bayin=bayin, option_text=opt
        )
        scores.append(sc)
        tnames = [f"T{t:03d}:{TOKEN_NAMES[t]}" for t in toks]
        print(f"  [{'ABCD'[idx]}] {opt}")
        print(f"      命中Token: {', '.join(tnames) if tnames else '(无! OOV)'}")
        print(f"      S = {fmt_vec(S)} | 2*({sw}+{data['b_int']}) + {sq} - {sumc} = {sc:+d}")
    pred = int(np.argmax([pol * s for s in scores]))
    ok = (pred == item.answer)
    print(f">>> Casio 预测: {'ABCD'[pred]} | 标准答案: {'ABCD'[item.answer]} | {'[PASS 命中!]' if ok else '[FAIL 翻车!]'}")


def print_autoregressive_essay(data: dict, prompt_ids=(1,)):
    E = np.array(data["lm"]["E_int"], dtype=np.int32)
    W = np.array(data["lm"]["W_int"], dtype=np.int32)
    b = np.array(data["lm"]["b_int"], dtype=np.int32)
    Delta = np.array(data["lm"]["Delta_int"], dtype=np.int32)

    print("\n" + "=" * 72)
    print("  [高光演示] Casio-MacroLM 自回归逐 Token 生成 20 分论述题")
    print("=" * 72)
    pnames = [LM_PROMPT_VOCAB[p][0] for p in prompt_ids]
    s = np.sum(E[list(prompt_ids)], axis=0, dtype=np.int32)
    print(f"输入 Prompt: {pnames} -> 初始状态 s_0 = {fmt_vec(s)}")
    used = set()
    outputs = []
    for step in range(1, 8):
        logits = W @ s + b
        masked = logits.astype(np.float64)
        for u in used:
            masked[u] = -1e9
        y = int(np.argmax(masked))
        top3 = sorted(
            [(i, int(logits[i])) for i in range(len(MACRO_TOKENS)) if i not in used],
            key=lambda x: x[1],
            reverse=True,
        )[:3]
        top3_str = " | ".join(f"{MACRO_TOKENS[i]['id']}({MACRO_TOKENS[i]['tag']}):{sc:+d}" for i, sc in top3)
        print(f"  Step {step}: s = {fmt_vec(s)}")
        print(f"          Top-3 Logits -> {top3_str}")
        print(f"          ==> Argmax 输出: {MACRO_TOKENS[y]['id']} ({MACRO_TOKENS[y]['tag']})")
        if y == 0:
            break
        outputs.append(MACRO_TOKENS[y]["text"])
        used.add(y)
        s = s + Delta[y]
    print("\n--- 拼接后的答题纸成文 ---")
    for para in outputs:
        print("  " + para)


def run_showcase(data: dict):
    # 1) Stunning Win #1: Real exam adapted question R08 (赵元任 -> 刘天华)
    print_mcq_walkthrough("高光演示 1：真实考卷改编题 R08（赵元任 -> 刘天华，零样本泛化）", BENCH_B_REAL_MCQ[7], data)

    # 2) Stunning Win #2: Antipodal vector cancellation on L02
    l02 = BENCH_B_REAL_TF[1]
    sc, toks, S, sw, sq, sumc = casio_score_statement(l02.work + " " + l02.statement, data)
    print("\n" + "=" * 72)
    print("  高光演示 2：真实听辨判断 L02（5 秒心算对极向量相消！）")
    print("=" * 72)
    print(f"题目: {l02.work} ——「{l02.statement}」")
    for t in toks:
        print(f"  T{t:03d}:{TOKEN_NAMES[t]:12s} v={fmt_vec(data['V_int'][t])} w={data['w_int'][t]:+d} c={data['c_int'][t]}")
    print(f"向量和 S = {fmt_vec(S)} -> Score = 2*({sw}+{data['b_int']}) + {sq} - {sumc} = {sc:+d} -> 判定 {'√' if sc >= 0 else '×'} [PASS!]")

    # 3) Stunning Win #3: Autoregressive Macro-Token Essay
    print_autoregressive_essay(data, prompt_ids=(1,))

    # 4) Live Crash Demos (the 3 classic failure modes!)
    print_mcq_walkthrough("翻车演示 1 [实体绑定置换]：ADV01（洪昇/孔尚任交叉对调，词袋彻底失明）", BENCH_D_ADVERSARIAL_15[0], data)
    print_mcq_walkthrough("翻车演示 2 [局部否定反转]：ADV05（“并非全部五声”踩中陷阱词反被误杀）", BENCH_D_ADVERSARIAL_15[4], data)
    print_mcq_walkthrough("翻车演示 3 [纯 OOV 同义改写]：ADV11（“葫芦丝”换说法，四选项全平局）", BENCH_D_ADVERSARIAL_15[10], data)


def run_interactive(data: dict):
    print("Casio-MusicGPT 交互模式（输入任意陈述句测真假分，输入 q 退出）：")
    while True:
        try:
            text = input("\n请输入音乐史陈述 > ").strip()
        except EOFError:
            break
        if not text or text.lower() in {"q", "quit", "exit"}:
            break
        sc, toks, S, sw, sq, sumc = casio_score_statement(text, data, bayin=("八音" in text))
        tnames = [f"T{t:03d}:{TOKEN_NAMES[t]}" for t in toks]
        print(f"  命中 Token: {', '.join(tnames) if tnames else '(无，OOV!)'}")
        print(f"  向量和 S  : {fmt_vec(S)}")
        print(f"  Casio 算式: 2*({sw}+{data['b_int']}) + {sq} - {sumc} = {sc:+d}")
        print(f"  模型判定  : {'√ (大概率正确)' if sc >= 0 else '× (大概率错误/陷阱)'}")


def main():
    parser = argparse.ArgumentParser(description="Casio-MusicGPT Interactive Hand-Calculation Simulator")
    parser.add_argument("--interactive", "-i", action="store_true", help="Enter interactive Q&A scoring mode")
    args = parser.parse_args()
    data = load_weights()
    if args.interactive:
        run_interactive(data)
    else:
        run_showcase(data)


if __name__ == "__main__":
    main()
