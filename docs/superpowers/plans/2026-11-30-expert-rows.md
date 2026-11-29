# Expert Rows (Table 1, 5% Expert-RAG / Expert-CFG with ground-truth annotation) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the paper-style 5% Expert-RAG and Expert-CFG rows to `phi35cfg`, kept apart from the compliant rows.

**Architecture:** One pure text helper in `common/highlights.py`, one annotation function in `phi35cfg/retrieval.py`, two new `infer` modes whose names end in `_gt`, two new report rows labelled `relaxed`, and notebook cells.

**Tech Stack:** Python, CPU tests run as plain scripts (`python phi35/tests/test_x.py`, no pytest).

**Spec:** `docs/superpowers/specs/2026-11-29-expert-rows-design.md`

## Global Constraints

- Only `expert_rag_gt` and `expert_cfg_gt` may put a test answer into the model input, and only for OPEN questions.
- Rows `ExpertRAG-5-GT` and `ExpertCFG-5-GT` carry `rule: relaxed`; every other row stays `compliant`.
- Paper values (open, closed, overall): VQA-RAD Expert-RAG 72.06 / 90.44 / 83.37, Expert-CFG 74.86 / 91.18 / 84.70; SLAKE Expert-RAG 83.56 / 89.90 / 86.05, Expert-CFG 85.27 / 91.59 / 87.75.
- CFG: gamma 1.5, alpha 0.01, beta 3. Selection: top 5% by eq. 4 entropy.
- The retrieval builder, retrieval method, compliant rows and Table 6 do not change.
- No commit or push without the user's request. Notebook is saved with outputs cleared.

## Review Focus

- Answer present in the caption with other letter case: highlight is the caption's spelling (the authors' processor is case sensitive). Task 1.
- Answer found only inside a longer word ("ct" in "fracture"): it is appended, not treated as present. Task 1.
- A closed question in a `_gt` mode: reference and highlights contain nothing taken from the answer. Task 2.
- A `_gt` run passed to a compliant report option (or the reverse): rejected, nothing written. Task 3.
- A selected closed question whose highlights match nothing: counted in the report note, not hidden. Task 3.

Known and unchanged: the authors' processor searches every prompt chunk, so a highlight that also occurs in the question is marked there too.

---

### Task 1: Annotation text

**Files:** Modify `common/highlights.py`, `phi35/phi35cfg/retrieval.py`; Test `tests/test_common.py`, `phi35/tests/test_retrieval.py`

**Interfaces — Produces:**
- `common.highlights.expert_annotation(reference: str, answer: str) -> tuple[str, str]` (new reference, highlight)
- `phi35cfg.retrieval.gt_annotation(answer: str, answer_type: str, reference: str, file_highlights: list) -> tuple[str, list]`

- [ ] **Step 1: Write the failing tests**

```python
def test_expert_annotation():
    E = H.expert_annotation
    assert E('A mass in the Liver.', 'liver') == ('A mass in the Liver.', 'Liver')
    assert E('Rib fracture.', 'ct') == ('Rib fracture. ct.', 'ct')
    assert E('A mass.', 'Left lung.') == ('A mass. Left lung.', 'Left lung')
    assert E('', 'liver') == ('liver.', 'liver')
    assert E('Size 2x3 (cm) mass.', '(cm)') == ('Size 2x3 (cm) mass.', '(cm)')
```

```python
def test_gt_annotation():
    assert gt_annotation('liver', 'OPEN', 'A Liver mass.', ['mass']) == ('A Liver mass.', ['Liver'])
    assert gt_annotation('yes', 'CLOSED', 'A mass.', ['mass']) == ('A mass.', ['mass'])
```

- [ ] **Step 2: Run** `python tests/test_common.py` and `python phi35/tests/test_retrieval.py`. Expected: FAIL (names not defined).
- [ ] **Step 3: Implement both functions.** Word-boundary, case-insensitive search with `(?<![A-Za-z0-9])` + `re.escape` + `(?![A-Za-z0-9])`; the answer is stripped of surrounding space and trailing periods. Existing `inject_*` functions stay as they are.
- [ ] **Step 4: Run both tests.** Expected: PASS.

### Task 2: Inference modes

**Files:** Modify `phi35/phi35cfg/infer.py`; Test `phi35/tests/test_infer.py`

**Interfaces — Consumes:** `gt_annotation`. **Produces:** modes `expert_rag_gt` (no guidance, highlights None) and `expert_cfg_gt` (guidance); both need `--retrieval`, `--top-percent`, `--entropy`; records have the same keys as `rag` / `expert_cfg`.

- [ ] **Step 1: Failing test** `test_gt_modes`: over the 23 selected fixture rows, for CLOSED rows `reference == 'caption {i}.'` and (cfg mode) `highlights == ['caption']`; for OPEN rows `(reference, highlights) == gt_annotation(answer, 'OPEN', 'caption {i}.', ['caption'])` (rag mode: highlights None, cfg None). Both modes without `--top-percent` exit with `SystemExit`. Assert at least one OPEN row is among the selected.
- [ ] **Step 2: Run** `python phi35/tests/test_infer.py`. Expected: FAIL (invalid choice).
- [ ] **Step 3: Implement.** Update the module docstring: the two `_gt` modes are the only ones that read the answer into the input.
- [ ] **Step 4: Run.** Expected: PASS.

### Task 3: Report rows

**Files:** Modify `phi35/phi35cfg/evaluate.py`; Test `phi35/tests/test_evaluate.py`

**Interfaces — Consumes:** the two modes. **Produces:** options `--expert-rag5`, `--expert-cfg5` (both need `--entropy`); rows `ExpertRAG-5-GT`, `ExpertCFG-5-GT`.

- [ ] **Step 1: Failing tests.** Replace `test_no_relaxed_rows` with `test_rule_labels`: with all options, `rule == 'relaxed'` for exactly the two GT rows and `'compliant'` for the rest; source still has no `s1s2`. `test_gt_rows`: GT rows have the paper values printed, `gate` set, ExpertCFG-5-GT has `cfg`; the note of both CFG rows contains `cfg_applied` and `closed without highlight 0/0` for the open-only fixture, and `1/1` for a closed target with `highlight_tokens` 0. Passing the `expert_cfg_gt` file to `--cfg5`, or the `expert_cfg` file to `--expert-cfg5`, raises `ValueError` matching `mode` and writes nothing.
- [ ] **Step 2: Run** `python phi35/tests/test_evaluate.py` (timeout 10 min). Expected: FAIL.
- [ ] **Step 3: Implement.** The printed table shows each row's rule; the footnote says the GT rows put open-question test answers into the input and conflict with `docs/RULES.md`.
- [ ] **Step 4: Run.** Expected: PASS.

### Task 4: Notebook and README

**Files:** Modify `phi35/Phi35V_run.ipynb`, `phi35/README.md`; Test `phi35/tests/test_delivery.py`

- [ ] **Step 1:** Copy the executed notebook to `phi35/Phi35V_run_1129_local.ipynb`; confirm its cell sources differ from `HEAD` in no way that must be kept; restore `HEAD`'s version.
- [ ] **Step 2: Failing test:** add `'infer:expert_rag_gt:gated'`, `'infer:expert_cfg_gt:gated'` to the set in `test_notebook_commands_parse`.
- [ ] **Step 3:** In section 6 add a markdown cell (states relaxed, professor not yet informed) and a code cell writing `expert_rag5_gt.jsonl`, `expert_cfg5_gt.jsonl`; add the two options to the report cell. README: modes, rows, and the sentence that no mode puts the answer into the input.
- [ ] **Step 4:** Run every `phi35/tests/test_*.py` and `tests/test_common.py`. Expected: all pass.
