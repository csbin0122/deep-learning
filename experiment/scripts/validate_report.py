"""Automated Markdown & Grounding Validator for Solar Pro 4 drug-report skill (v2.3)."""
import re
import sys
from pathlib import Path

REQUIRED_FIGS = [
    "fig1_funnel.png",
    "fig2_stage1_cns_mpo_dist.png",
    "fig2b_criteria_overlap.png",
    "fig2c_tier1_admet.png",
    "fig3_target_matrix.png",
    "fig5_candidates_2d.png",
    "fig6_chemical_space_and_roc.png",
    "fig7_before_after_pareto_overtake.png",
    "fig8_toxicity41_and_mmp_diff.png",
    "fig9_openmm_md_stability.png",
]


def validate(report_path: Path):
    txt = report_path.read_text(encoding="utf-8")
    lines = txt.splitlines()
    errs = []

    # 1. Exact 10 Markdown images pointing to ../experiment/figures/*.png on standalone lines in ascending order
    imgs = re.findall(r"!\[([^\]]+)\]\((\.\./(?:experiment|results)/figures/[^)]+\.png)\)", txt)
    found_files = [Path(p).name for _, p in imgs]
    for req in REQUIRED_FIGS:
        cnt = found_files.count(req)
        if cnt != 1:
            errs.append(f"Image {req}: expected 1 standard ![...](...) embed, found {cnt}")
    for _, rel in imgs:
        if not (report_path.parent / rel).resolve().exists():
            errs.append(f"Missing image file on disk: {rel}")
    bare = [
        i + 1
        for i, l in enumerate(lines)
        if ("/figures/" in l) and not re.search(r"!\[[^\]]+\]\(\.\./(?:experiment|results)/figures/", l)
    ]
    if bare:
        errs.append(f"Bare non-Markdown image paths on lines: {bare}")
    non_standalone = [
        i + 1
        for i, l in enumerate(lines)
        if "![" in l
        and "/figures/" in l
        and not re.match(r"^!\[[^\]]+\]\(\.\./(?:experiment|results)/figures/[^)]+\.png\)$", l.strip())
    ]
    if non_standalone:
        errs.append(f"Images must be on standalone lines on lines: {non_standalone}")
    if len(found_files) == len(REQUIRED_FIGS) and set(found_files) == set(REQUIRED_FIGS):
        if found_files != REQUIRED_FIGS:
            errs.append(f"Images out of order: expected {REQUIRED_FIGS}, got {found_files}")

    # 1b. Inline section placement (NEVER dumped after Section 6; fig9 before ### 5.3; 표 13 after ### 5.3)
    sec6_lines = [i + 1 for i, l in enumerate(lines) if l.strip().startswith("## 6.")]
    if sec6_lines:
        sec6_start = sec6_lines[0]
        after_sec6 = [
            i + 1
            for i, l in enumerate(lines)
            if (i + 1) > sec6_start and "![" in l and "/figures/" in l
        ]
        if after_sec6:
            errs.append(f"Figures must be placed inline in Sections 2-5 (found {len(after_sec6)} after line {sec6_start})")

    sec53_lines = [i + 1 for i, l in enumerate(lines) if l.strip().startswith("### 5.3")]
    fig9_lines = [i + 1 for i, l in enumerate(lines) if "fig9_openmm_md_stability.png" in l]
    tab13_lines = [i + 1 for i, l in enumerate(lines) if "**표 13." in l]
    if sec53_lines and fig9_lines and fig9_lines[0] > sec53_lines[0]:
        errs.append(f"그림 10 (fig9_openmm_md_stability.png, line {fig9_lines[0]}) must appear inside ### 5.2 BEFORE ### 5.3 (line {sec53_lines[0]})")
    if sec53_lines and tab13_lines and tab13_lines[0] < sec53_lines[0]:
        errs.append(f"**표 13.** (line {tab13_lines[0]}) must appear inside ### 5.3 AFTER ### 5.3 (line {sec53_lines[0]})")

    # 2. All Markdown tables: header cols == separator cols, max 10 cols, clean separator syntax
    tnum = 0
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith("|") and s.endswith("|") and i + 1 < len(lines):
            nxt = lines[i + 1].strip()
            if nxt.startswith("|") and "-" in nxt and re.match(r"^\|[\s:|-]+\|$", nxt):
                tnum += 1
                h_cols = len(s.split("|")[1:-1])
                s_cols = len(nxt.split("|")[1:-1])
                if h_cols != s_cols:
                    errs.append(f"Table #{tnum} (line {i+1}): header={h_cols} cols != separator={s_cols} cols")
                if h_cols > 10:
                    errs.append(f"Table #{tnum} (line {i+1}): too wide ({h_cols} cols > 10 max)")
                if "|:|" in nxt:
                    errs.append(f"Table #{tnum} (line {i+2}): malformed separator '|:|'")

    # 3. Anti-hallucination, epistemic-tone & clean wording guards
    for banned in [
        "0.716(NLRP3)",
        "ADCNet BDNF",
        "[주석:",
        "8JOT | 1.69",
        "6JOT",
        "1.42 Å",
        "SKILL.md v1.5",
        "SKILL.md v1.6",
        "독성 플래시",
        "사체선택성",
        "Donepezil(MCC",
        "등가 프레임",
        "마우더",
        "또움",
        "0.0228",
        "ROC-AUC를 PCA로",
        "임상 독성 회피",
        "완결 보고서",
        "완결형",
        "Youden",
        "입증한다",
        "동일 4축 타겟 선택 매트릭스",
        "어머니 CHEMBL",
        "Scffold",
        "Stage 4 6대 챔피언 모두 기존 ChEMBL 화합물의 재배치",
        "C:\\Users\\csbin",
        "experiment/SKILL.md",
        "Skill v2.2",
        "skill v2.2",
        "[Boothroyd",
        "1,280-dim",
        "OFA vs HexB",
        "비범용",
        "Briefings in Bioinformatics, bbaf228",
    ]:
        if banned in txt:
            errs.append(f"Banned/overclaiming/erroneous phrase found: {banned}")

    # 3a. Anti-duplication guards (no top YAML frontmatter, no back-to-back duplicate IDs, no 4x MD forcefield spam)
    if txt.lstrip().startswith("---"):
        errs.append("Remove top YAML frontmatter (---); start directly with '# Title'.")
    dup_id = re.search(r"\b([A-Za-z0-9_]{5,})\s*[,·]\s*\1\b", txt)
    if dup_id:
        errs.append(f"Consecutive duplicate identifier found: {dup_id.group(0)}")
    if txt.count("AMBER14-SB") > 2:
        errs.append(f"MD forcefield string 'AMBER14-SB' repeated {txt.count('AMBER14-SB')} times (keep full spec in Table 15 only, <=2 occurrences).")
    if (txt.count("28.8±17.3%") + txt.count("28.8 ± 17.3%")) > 2:
        errs.append("20-seed variability (28.8±17.3%) repeated >2 times; summarize ONCE in Section 5.1 (below Table 11).")

    # 3b. Structural checks + exact sequential 그림 1. .. 그림 10. + 참고문헌 [1]-[15]
    for req_h in ["### 3.1", "### 3.2", "### 5.3", "## 참고문헌", "| v1.0 |", "| v2.3 |", "skill/SKILL.md"]:
        if req_h not in txt:
            errs.append(f"Required structural element missing: {req_h}")
    for n in range(1, 11):
        if f"![그림 {n}." not in txt:
            errs.append(f"Missing sequential figure caption prefix: ![그림 {n}.")
    for r in (1, 6, 9, 10, 11, 12, 14, 15):
        if f"[{r}]" not in txt:
            errs.append(f"Missing numbered citation [{r}] in report body/references.")
    if tnum > 15 and txt.count("| Stage 3-1") > 1:
        errs.append("Duplicate Stage 3-1 table detected! Remove duplicate table.")

    # 4. Required v2.3 methodological audit tokens (dynamically match declared reasoning_effort in skill/SKILL.md)
    declared_effort = "medium"
    skill_md = report_path.resolve().parent.parent / "skill" / "SKILL.md"
    if skill_md.exists():
        m_eff = re.search(r"^reasoning_effort:\s*(\w+)", skill_md.read_text(encoding="utf-8"), re.M)
        if m_eff:
            declared_effort = m_eff.group(1)

    for req_tok in [
        "v2.3",
        declared_effort,
        "345,400",
        "153,804",
        "16,821",
        "49,518",
        "6T2W",
        "3HS4",
        "69.7%",
        "DUD-E",
        "0.9375",
        "0.8824",
        "1,924",
        "9,744",
        "-2.27",
        "트레이드오프",
        "특허",
        "선택적 확장",
        "옵션 B",
        "1.623",
        "2.493",
        "0.870",
        "100.0%",
        "EF5%",
        "HepG2",
    ]:
        if req_tok not in txt:
            errs.append(f"Required v2.3 methodological token missing: {req_tok}")

    if tnum < 13 or tnum > 17:
        errs.append(f"Expected 13-17 structured Markdown tables, found {tnum}")

    # 5. Conciseness guard for exact 11pt <= 19p including [1]-[15] references (strictly under 20p hard cap)
    if len(txt) > 46500:
        errs.append(f"Report is too verbose ({len(txt)} chars > 46,500 char cap for 11pt <=19p). Tighten prose without losing facts!")

    print(f"Validated {report_path.name}: {len(lines)} lines, {len(txt)} chars, {len(imgs)} images, {tnum} tables")
    if errs:
        print("VALIDATION FAILED:")
        for e in errs:
            print("  -", e)
        sys.exit(1)
    print("VALIDATION PASSED 100%!")


if __name__ == "__main__":
    validate(Path(sys.argv[1]))
