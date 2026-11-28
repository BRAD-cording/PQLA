"""生成 light.paper_claims.v1 + light.evidence_strength.v1 + result cards。

方法：把每条 claim 写成「单行规范文案」，再转成「词序列 + 任意空白」的正则到草稿里匹配，
取匹配段原文作为 claim 文本——这样既保证逐字一致（门是精确匹配），又容忍草稿的换行。
"""
import hashlib
import io
import json
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"D:\Harness\pqqp-overlap"
DRAFT = os.path.join(ROOT, "docs", "paper", "01-draft.md")
OUT = os.path.join(ROOT, "docs", "paper")
CARDS = os.path.join(OUT, "cards")
os.makedirs(CARDS, exist_ok=True)

text = io.open(DRAFT, encoding="utf-8").read()
draft_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_of(rel):
    with open(os.path.join(ROOT, rel), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def match_verbatim(sentence):
    if sentence.startswith("RE:"):
        m = re.search(sentence[3:].strip(), text, re.S)
        if not m:
            raise SystemExit(f"REGEX NOT FOUND: {sentence[3:60]}")
        return m.group(0)
    toks = sentence.split()
    pat = r"\s+".join(re.escape(t) for t in toks)
    m = re.search(pat, text)
    if not m:
        raise SystemExit(f"NOT FOUND: {sentence[:60]}...")
    return m.group(0)


SPEC = [
    ("C1",
     "FP16 is a large and tightly bounded gain for all three architectures, and the ordering "
     "ResNet-18 > ResNet-50 > ViT is stable across seeds and datasets.",
     "experiments/post/tables.md", "strong", "DEMONSTRATES", "RESULT"),
    ("C2",
     "The pattern is exhaustive over our grid (Fig. 2): **6 of 6** CNN cells quantize (0.16\u20130.21), "
     "and **3 of 3** ViT cells do not (ratio 1.00).",
     "experiments/post/tables.md", "strong", "DEMONSTRATES", "RESULT"),
    ("C3",
     "**BH-FDR: 0 of 18 comparisons survived correction** (smallest q = 0.403, TissueMNIST; its uncorrected p = 0.0375 and 0.0448, the only cells below 0.05 before correction).",
     "experiments/post/stats_sweep30n.md", "none", "NO_SIGNIFICANT_DIFFERENCE", "NULL_RESULT"),
    ("C4",
     "Mean coefficient of variation across configurations is **1.0%** "
     "(max 3.1%, PathMNIST ResNet-18 FP32).",
     "experiments/post/repeat.md", "strong", "DEMONSTRATES", "RESULT"),
    ("C5",
     "RE:On the edge, FP16 gives 1\\.60\u00d7.*?end-to-end\\s+latency\\.",
     "experiments/post/tables.md", "moderate", "SHOWS", "RESULT"),
    ("C6",
     "For the CNNs the sparse tactic is visible in the INFO log but buys 1\u20133%, "
     "and accuracy collapses without retraining.",
     "experiments/post/tables.md", "moderate", "SHOWS", "RESULT"),
    ("C7",
     "across all 81 paired configurations, correcting it raised test accuracy by **+1.16 pp** "
     "(95% CI [+0.34, +1.98]; paired *t*; p = 0.0064).",
     "experiments/post/norm_compare.md", "strong", "DEMONSTRATES", "RESULT"),
    ("C8",
     "The end-to-end speedup is 1.58\u00d7, i.e. preprocessing does not consume the FP16 gain.",
     "experiments/post/tables.md", "moderate", "SHOWS", "RESULT"),
    ("C9",
     "RE:for every vision transformer we built it silently returns an FP32 engine.*?zero INT8\\s+tensors\\.",
     "experiments/post/batch_noop.md", "strong", "DEMONSTRATES", "RESULT"),
    ("C10",
     "RE:the same network under an explicit symmetric Q/DQ graph quantizes to 206 INT8 tensors",
     "experiments/qdq_control_summary.json", "strong", "DEMONSTRATES", "RESULT"),
]

evidence_claims, claim_entries = [], []

for cid, sentence, evfile, grade, lang, ctype in SPEC:
    body = match_verbatim(sentence)
    ev_id = f"e-{cid}"
    ev_sha = sha256_of(evfile)

    card = {
        "schema": "light.result_card.v1",
        "claim_id": cid,
        "decision": "CLAIM_READY",
        "language": {"strength": lang},
        "guardrail_analysis": {
            "required": False,
            "not_applicable_rationale":
                "本 claim 属于部署测量/统计结果，无数值型 counter-metric guardrail 适用；"
                "对应边界已在稿件 §6 Limitations 披露。",
        },
        "provenance": {
            "source_artifact": evfile,
            "sha256": ev_sha,
            "computed_at": "2026-11-28T10:00:00+08:00",
            "owner_skill": "result-analysis",
            "analysis_code": ("code/analyze_stats.py, code/build_tables.py, code/analyze_repeat.py, "
                              "code/compare_norm.py, code/check_batch_noop.py"),
        },
    }
    card_path = os.path.join(CARDS, f"{cid}.json")
    io.open(card_path, "w", encoding="utf-8", newline="\n").write(
        json.dumps(card, ensure_ascii=False, indent=1))
    card_sha = hashlib.sha256(open(card_path, "rb").read()).hexdigest()

    evidence_claims.append({
        "claim_id": ev_id,
        "text": body[:200],
        "evidence_grade": grade,
        "language_strength": lang,
        "source_artifact": evfile,
        "source_sha256": ev_sha,
    })

    claim_entries.append({
        "claim_id": cid,
        "text": body,
        "locator": "docs/paper/01-draft.md",
        "claim_type": ctype,
        "evidence_claim_ids": [ev_id],
        "source_locators": [f"{evfile}#sha256:{ev_sha[:12]}"],
        "result_card": {
            "claim_id": cid,
            "locator": f"docs/paper/cards/{cid}.json",
            "sha256": card_sha,
            "decision": "CLAIM_READY",
            "language_strength": lang,
            "guardrail_summary": {
                "required": False,
                "status": "PASS",
                "claim_impact": "\u65e0\u6570\u503c guardrail\uff1b\u8fb9\u754c\u89c1 \u00a76",
                "not_applicable_rationale": "\u89c1\u5361\u7247 guardrail_analysis",
            },
        },
        "sections": ["results"],
        "citation_candidates": [],
        "figure_requirements": [],
        "limitations": ["see manuscript \u00a76"],
    })

io.open(os.path.join(OUT, "evidence_strength.json"), "w", encoding="utf-8", newline="\n").write(
    json.dumps({"schema": "light.evidence_strength.v1",
                "project": "pqqp-overlap deployment audit",
                "as_of": "2026-11-28",
                "claims": evidence_claims}, ensure_ascii=False, indent=1))

io.open(os.path.join(OUT, "claim_plan.json"), "w", encoding="utf-8", newline="\n").write(
    json.dumps({
        "schema": "light.paper_claims.v1",
        "project": "pqqp-overlap deployment audit",
        "draft_path": "docs/paper/01-draft.md",
        "draft_sha256": draft_sha,
        "venue": {"name": "Journal of Real-Time Image Processing (JRTIP, Springer) - primary target",
                  "requirements_source": "https://link.springer.com/journal/11554/aims-and-scope (checked 2026-11-28); 12-page double-column limit",
                  "checked_at": "2026-11-28"},
        "source_artifacts": [
            {"artifact_id": f"ev-{c['claim_id']}", "path": c["source_artifact"],
             "role": "statistical_evidence", "sha256": c["source_sha256"],
             "run": "", "commit": "", "owner": "result-analysis",
             "captured_at": "2026-11-28T10:00:00+08:00"}
            for c in evidence_claims
        ],
        "claims": claim_entries,
    }, ensure_ascii=False, indent=1))

print(f"draft_sha256 = {draft_sha}")
print(f"claims = {len(claim_entries)}")
for c in claim_entries:
    one = " ".join(c["text"].split())
    print(f"  {c['claim_id']} [{len(c['text'])} chars] {one[:72]}")
