# -*- coding: utf-8 -*-
"""
Casio-MusicGPT Machine Inference & Verification Interface
---------------------------------------------------------
Provides a clean Python API and CLI strictly executing the frozen INT5/INT4
integer weights stored in `model_weights_and_eval.json` (100% bit-exact parity
with hand calculation on a Casio fx-991CN X).

Python usage:
    from casio_api import CasioMusicGPT
    model = CasioMusicGPT()
    res = model.answer_mcq("根据八音分类法，“琵琶”应归类为：", ["丝", "木", "匏", "竹"])
    print(res["answer"], res["scores"])

CLI usage:
    python casio_api.py mcq --stem "根据八音分类法，“琵琶”应归类为：" --options 丝 木 匏 竹
    python casio_api.py tf "词调歌曲《满江红·怒发冲冠》出自《白石道人歌曲》"
    python casio_api.py gen "请介绍一首令你印象最深刻的器乐曲，包括演奏乐器、风格与文化内涵"
    python casio_api.py gongche --key 尺字调 --meter 一板三眼 --bars 上尺工六五 六工尺上合四上
    python casio_api.py ask "根据八音分类法，“葫芦丝”应归属于： A.金 B.竹 C.木 D.匏"
    python casio_api.py batch questions.json
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from dataset import TOKEN_NAMES, detect_polarity, tokenize_text
from train_and_eval import (
    GONGCHE_BASE,
    GONGCHE_KEYS,
    GONGCHE_METERS,
    LM_PROMPT_VOCAB,
    MACRO_TOKENS,
    translate_gongche as _translate_gongche,
)

DEFAULT_WEIGHTS_PATH = Path(__file__).parent / "model_weights_and_eval.json"


class CasioMusicGPT:
    """
    Bit-exact machine replica of the printed Casio-MusicGPT booklet.
    All forward passes use strictly frozen integer weights (INT5 / INT4).
    """

    def __init__(self, weights_path: Union[str, Path] = DEFAULT_WEIGHTS_PATH):
        self.weights_path = Path(weights_path)
        with open(self.weights_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Casio-FM (INT5 integer weights)
        self.dim: int = int(data["best_dim"])
        self.V_int: np.ndarray = np.array(data["V_int"], dtype=np.int32)
        self.w_int: np.ndarray = np.array(data["w_int"], dtype=np.int32)
        self.c_int: np.ndarray = np.array(data["c_int"], dtype=np.int32)
        self.b_int: int = int(data["b_int"])

        # Casio-MacroLM (INT4 integer weights)
        self.E_int: np.ndarray = np.array(data["lm"]["E_int"], dtype=np.int32)
        self.W_int: np.ndarray = np.array(data["lm"]["W_int"], dtype=np.int32)
        self.b_lm: np.ndarray = np.array(data["lm"]["b_int"], dtype=np.int32)
        self.Delta_int: np.ndarray = np.array(data["lm"]["Delta_int"], dtype=np.int32)

    # ------------------------------------------------------------------
    # Low-level exact Casio-FM integer scoring
    # ------------------------------------------------------------------
    def score_text(
        self,
        text: str,
        bayin_context: bool = False,
        option_text: Optional[str] = None,
    ) -> Dict:
        toks = tokenize_text(text, bayin_context=bayin_context, option_text=option_text)
        if not toks:
            S = np.zeros(self.dim, dtype=np.int32)
            sum_w, sq_sum, sum_c = 0, 0, 0
            score = 2 * self.b_int
        else:
            S = np.sum(self.V_int[toks], axis=0, dtype=np.int32)
            sq_sum = int(np.sum(S * S))
            sum_w = int(np.sum(self.w_int[toks]))
            sum_c = int(np.sum(self.c_int[toks]))
            score = 2 * (sum_w + self.b_int) + sq_sum - sum_c

        return {
            "score": int(score),
            "tokens": [f"T{t:03d}:{TOKEN_NAMES[t]}" for t in toks],
            "S": S.tolist(),
            "sum_w": sum_w,
            "sq_sum": sq_sum,
            "sum_c": sum_c,
            "b": self.b_int,
            "formula": f"2*({sum_w}+({self.b_int})) + {sq_sum} - {sum_c} = {score:+d}",
        }

    # ------------------------------------------------------------------
    # Task 1: Multiple-Choice Question (选择题)
    # ------------------------------------------------------------------
    def answer_mcq(
        self,
        stem: str,
        options: Sequence[str],
        polarity: Optional[int] = None,
    ) -> Dict:
        if not options:
            raise ValueError("options must be a non-empty sequence.")
        pol = detect_polarity(stem) if polarity is None else int(polarity)
        bayin = "八音" in stem
        labels = [chr(65 + i) for i in range(len(options))]

        traces = []
        scores = []
        for lbl, opt in zip(labels, options):
            cleaned_opt = re.sub(r"^[A-Za-zＡ-Ｚ][\.\、\)\）\s]+", "", opt.strip())
            info = self.score_text(stem + " " + cleaned_opt, bayin_context=bayin, option_text=cleaned_opt)
            scores.append(info["score"])
            traces.append({"label": lbl, "option": cleaned_opt, **info})

        effective = [pol * s for s in scores]
        best_idx = int(np.argmax(effective))
        # Detect ties (common in OOV failure cases!)
        max_eff = effective[best_idx]
        tied_labels = [labels[i] for i, v in enumerate(effective) if v == max_eff]

        return {
            "task": "mcq",
            "answer": labels[best_idx],
            "answer_index": best_idx,
            "answer_text": traces[best_idx]["option"],
            "polarity": pol,
            "scores": {lbl: sc for lbl, sc in zip(labels, scores)},
            "tied": len(tied_labels) > 1,
            "tied_labels": tied_labels,
            "trace": traces,
        }

    # ------------------------------------------------------------------
    # Task 2: True / False Statement or Listening Judgment (判断题 / 听辨判断)
    # ------------------------------------------------------------------
    def answer_tf(self, statement: str, work: str = "") -> Dict:
        full_text = f"{work} {statement}".strip()
        info = self.score_text(full_text, bayin_context=("八音" in full_text))
        is_true = info["score"] >= 0
        return {
            "task": "tf",
            "answer": is_true,
            "symbol": "√" if is_true else "×",
            **info,
        }

    # ------------------------------------------------------------------
    # Task 3: Autoregressive Macro-Token Generation (简答题 / 论述题)
    # ------------------------------------------------------------------
    def generate_essay(self, prompt: str, max_steps: int = 8) -> Dict:
        prompt_ids = []
        for idx, (_, kws) in enumerate(LM_PROMPT_VOCAB):
            if any(kw in prompt for kw in kws):
                prompt_ids.append(idx)
        # Default fallback to generic essay prompt if only work name wasn't paired with essay keyword
        if not prompt_ids:
            prompt_ids = [1]
        elif 0 not in prompt_ids and 1 not in prompt_ids:
            prompt_ids = [1] + prompt_ids

        s = np.sum(self.E_int[prompt_ids], axis=0, dtype=np.int32)
        used = set()
        steps = []
        paragraphs = []
        macro_ids = []

        for step in range(1, max_steps + 1):
            logits = self.W_int @ s + self.b_lm
            masked = logits.astype(np.float64)
            for u in used:
                masked[u] = -1e9
            y = int(np.argmax(masked))
            top3 = sorted(
                [(i, int(logits[i])) for i in range(len(MACRO_TOKENS)) if i not in used],
                key=lambda x: x[1],
                reverse=True,
            )[:3]
            steps.append({
                "step": step,
                "state": s.tolist(),
                "chosen_id": MACRO_TOKENS[y]["id"],
                "chosen_tag": MACRO_TOKENS[y]["tag"],
                "chosen_logit": int(logits[y]),
                "top3": [
                    {"id": MACRO_TOKENS[i]["id"], "tag": MACRO_TOKENS[i]["tag"], "logit": sc}
                    for i, sc in top3
                ],
            })
            macro_ids.append(MACRO_TOKENS[y]["id"])
            if y == 0:
                break
            paragraphs.append(MACRO_TOKENS[y]["text"])
            used.add(y)
            s = s + self.Delta_int[y]

        return {
            "task": "generate",
            "prompt_tokens": [LM_PROMPT_VOCAB[p][0] for p in prompt_ids],
            "macro_ids": macro_ids,
            "text": "\n".join(paragraphs),
            "steps": steps,
        }

    # ------------------------------------------------------------------
    # Task 4: Gongchepu Translation (工尺谱翻译)
    # ------------------------------------------------------------------
    def translate_gongche(self, key_name: str, meter_name: str, bars: Sequence[str]) -> Dict:
        res = _translate_gongche(key_name, meter_name, list(bars))
        return {"task": "gongche", "key_name": key_name, "meter_name": meter_name, **res}

    # ------------------------------------------------------------------
    # Auto-router: Paste a raw question string and automatically dispatch!
    # ------------------------------------------------------------------
    @staticmethod
    def parse_raw_mcq(raw_text: str) -> Optional[tuple]:
        """Detects A./B./C./D. options in a pasted question string."""
        text = raw_text.replace("\\n", "\n").strip()
        pattern = re.compile(r"(?:^|\s)([A-DＡ-Ｄ])[\.\、\)\）\s]\s*")
        matches = list(pattern.finditer(text))
        if len(matches) < 2:
            return None
        stem = text[: matches[0].start()].strip()
        options = []
        for i, m in enumerate(matches):
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            options.append(text[start:end].strip())
        if stem and len(options) >= 2:
            return stem, options
        return None

    def predict(self, raw_question: str) -> Dict:
        """
        Universal convenience entry point:
        - Contains A/B/C/D options -> answer_mcq
        - Contains 简答/论述/列举/介绍 -> generate_essay
        - Otherwise -> answer_tf
        """
        parsed = self.parse_raw_mcq(raw_question)
        if parsed is not None:
            stem, options = parsed
            return self.answer_mcq(stem, options)
        if any(k in raw_question for k in ["列举", "论述", "简答", "印象深刻", "介绍一首", "文化内涵"]):
            return self.generate_essay(raw_question)
        return self.answer_tf(raw_question)

    # ------------------------------------------------------------------
    # Batch Evaluator for custom JSON / JSONL verification files
    # ------------------------------------------------------------------
    def evaluate_batch(self, items: Sequence[Dict]) -> Dict:
        results = []
        scored = 0
        correct = 0
        for idx, item in enumerate(items):
            if "options" in item:
                out = self.answer_mcq(item["stem"], item["options"], polarity=item.get("polarity"))
                gold = item.get("answer")
                if gold is not None:
                    scored += 1
                    gold_lbl = chr(65 + gold) if isinstance(gold, int) else str(gold).strip().upper()
                    is_ok = (out["answer"] == gold_lbl)
                    if is_ok:
                        correct += 1
                    out["gold"] = gold_lbl
                    out["correct"] = is_ok
            elif "statement" in item:
                out = self.answer_tf(item["statement"], work=item.get("work", ""))
                gold = item.get("answer")
                if gold is not None:
                    scored += 1
                    gold_bool = gold in (True, 1, "+1", "√", "T", "true", "True")
                    is_ok = (out["answer"] == gold_bool)
                    if is_ok:
                        correct += 1
                    out["gold"] = "√" if gold_bool else "×"
                    out["correct"] = is_ok
            elif "question" in item:
                out = self.predict(item["question"])
            else:
                raise ValueError(f"Item #{idx} must contain 'options', 'statement', or 'question'.")
            out["id"] = item.get("id", f"Q{idx + 1:02d}")
            results.append(out)

        summary = {"total": len(items), "results": results}
        if scored > 0:
            summary["scored"] = scored
            summary["correct"] = correct
            summary["accuracy"] = round(correct / scored, 4)
        return summary


def _print_human(res: Dict):
    task = res.get("task")
    if task == "mcq":
        pol_desc = "选最高分" if res["polarity"] == 1 else "选最低分"
        print(f"预测答案: {res['answer']} ({res['answer_text']})  [极性 p={res['polarity']:+d}, {pol_desc}]")
        if res["tied"]:
            print(f"  [提示] 存在并列最高/最低分: {res['tied_labels']}（通常是 OOV 或未覆盖特征所致）")
        for tr in res["trace"]:
            toks = ", ".join(tr["tokens"]) if tr["tokens"] else "(无命中 / OOV)"
            print(f"  {tr['label']}. {tr['option']}")
            print(f"     Token : {toks}")
            print(f"     Casio : {tr['formula']}")
    elif task == "tf":
        toks = ", ".join(res["tokens"]) if res["tokens"] else "(无命中 / OOV)"
        print(f"判定结果: {res['symbol']} ({'正确' if res['answer'] else '错误'})  Score={res['score']:+d}")
        print(f"  Token : {toks}")
        print(f"  Casio : {res['formula']}")
    elif task == "generate":
        print(f"命中 Prompt: {res['prompt_tokens']}")
        print(f"生成序列   : {' -> '.join(res['macro_ids'])}")
        for st in res["steps"]:
            top3 = " | ".join(f"{x['id']}({x['tag']}):{x['logit']:+d}" for x in st["top3"])
            print(f"  Step {st['step']}: s={st['state']} -> {st['chosen_id']}({st['chosen_tag']})  [Top3: {top3}]")
        print("\n--- 生成文本 ---")
        print(res["text"])
    elif task == "gongche":
        print(f"调号与拍号: {res['key_sig']}  {res['meter']}")
        print(f"译谱结果  : {res['jianpu']}")
    else:
        print(json.dumps(res, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(
        description="Casio-MusicGPT 机器推理与验证接口（与纸面 INT5/INT4 权重严格一致）"
    )
    parser.add_argument("--json", action="store_true", help="以标准 JSON 格式输出结果")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS_PATH), help="权重 JSON 路径")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_mcq = sub.add_parser("mcq", help="运行选择题推理")
    p_mcq.add_argument("--stem", required=True, help="题干")
    p_mcq.add_argument("--options", nargs="+", required=True, help="选项列表（按 A B C D 顺序）")
    p_mcq.add_argument("--polarity", type=int, choices=[-1, 1], default=None, help="手动覆盖极性 (+1/-1)")

    p_tf = sub.add_parser("tf", help="运行判断题 / 听辨判断推理")
    p_tf.add_argument("statement", help="陈述句")
    p_tf.add_argument("--work", default="", help="可选：曲目名称")

    p_gen = sub.add_parser("gen", help="运行简答 / 论述题自回归宏 Token 生成")
    p_gen.add_argument("prompt", help="题目要求")

    p_gc = sub.add_parser("gongche", help="运行工尺谱翻译")
    p_gc.add_argument("--key", default="小工调", help="调名（如 小工调、尺字调）")
    p_gc.add_argument("--meter", default="一板一眼", help="板式（如 一板一眼、一板三眼）")
    p_gc.add_argument("--bars", nargs="+", required=True, help="按小节传入工尺谱字")

    p_ask = sub.add_parser("ask", help="万能入口：直接粘贴完整题目，自动识别题型并输出答案")
    p_ask.add_argument("question", help="完整题目文本（选择题需包含 A. B. C. D.）")

    p_batch = sub.add_parser("batch", help="批量验证自定义 JSON / JSONL 题库文件")
    p_batch.add_argument("file", help="JSON 数组或 JSONL 文件路径")

    args = parser.parse_args()
    model = CasioMusicGPT(args.weights)

    if args.cmd == "mcq":
        res = model.answer_mcq(args.stem, args.options, polarity=args.polarity)
    elif args.cmd == "tf":
        res = model.answer_tf(args.statement, work=args.work)
    elif args.cmd == "gen":
        res = model.generate_essay(args.prompt)
    elif args.cmd == "gongche":
        res = model.translate_gongche(args.key, args.meter, args.bars)
    elif args.cmd == "ask":
        res = model.predict(args.question)
    elif args.cmd == "batch":
        raw = Path(args.file).read_text(encoding="utf-8").strip()
        if raw.startswith("["):
            items = json.loads(raw)
        else:
            items = [json.loads(line) for line in raw.splitlines() if line.strip()]
        res = model.evaluate_batch(items)
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return
        if "accuracy" in res:
            print(f"批量验证完成: {res['correct']}/{res['scored']} ({100*res['accuracy']:.1f}%)")
        for r in res["results"]:
            status = ""
            if "correct" in r:
                status = " [PASS]" if r["correct"] else f" [FAIL, gold={r['gold']}]"
            ans = r.get("answer") if r.get("task") != "tf" else r.get("symbol")
            print(f"  {r['id']}: pred={ans}{status}")
        return
    else:
        parser.error("Unknown command")
        return

    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        _print_human(res)


if __name__ == "__main__":
    main()
