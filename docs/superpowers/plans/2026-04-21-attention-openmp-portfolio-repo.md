# attention-openmp Portfolio Repo Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reshape the current `attention-openmp` directory into a clean public-facing GitHub portfolio repository.

**Architecture:** Keep the implementation, benchmarks, and report as three clear pillars. Remove duplicate packaging artifacts, rewrite the repository narrative around results and reproducibility, and leave a minimal top-level structure that is easy to browse on GitHub.

**Tech Stack:** C11, OpenMP, OpenBLAS/CBLAS, Markdown, Make

---

### Task 1: Preserve the intended public structure

**Files:**
- Create: `docs/superpowers/specs/2026-04-21-attention-openmp-portfolio-repo-design.md`
- Create: `docs/superpowers/plans/2026-04-21-attention-openmp-portfolio-repo.md`

- [ ] **Step 1: Write the portfolio repo design doc**
- [ ] **Step 2: Write the implementation plan**
- [ ] **Step 3: Verify both files exist and describe the keep/remove split**
- [ ] **Step 4: Proceed inline with implementation in this session**

### Task 2: Remove redundant and generated repository noise

**Files:**
- Remove: `.DS_Store`
- Remove: `attention_main`, `test_small`
- Remove: `build/`
- Remove: `final_report_input_bundle/`
- Remove: `tg3077/`
- Remove: `tg3077.zip`
- Remove: `readme.txt`
- Remove: `DESIGN_V4.md`
- Remove: `results/.DS_Store`

- [ ] **Step 1: Delete duplicate packaging and generated artifacts**
- [ ] **Step 2: Re-list the top-level tree and confirm only portfolio-relevant content remains**

### Task 3: Polish repository documentation

**Files:**
- Create: `.gitignore`
- Modify: `README.md`
- Create: `results/README.md`
- Create: `report/README.md`
- Rename: `report/final_report_draft.md` to `report/final_report.md`
- Rename: `report/final_report_draft.pdf` to `report/final_report.pdf`
- Remove: `report/00_report_order.md`, `report/00_abstract.md`, `report/01_introduction.md`, `report/02_literature_survey.md`, `report/03_experimental_setup.md`, `report/04_results_and_analysis.md`, `report/05_conclusions.md`, `report/06_references_todo.md`, `report/conclusions_draft.md`, `report/experimental_setup.md`, `report/results_analysis.md`, `report/presentation_outline.md`, `report/final_submission_checklist.md`, `report/final_report.docx`

- [ ] **Step 1: Add ignore rules for generated files and macOS noise**
- [ ] **Step 2: Rewrite the top-level README for portfolio presentation**
- [ ] **Step 3: Add concise guide files under `results/` and `report/`**
- [ ] **Step 4: Collapse report assets down to the final public report**

### Task 4: Verify and initialize version control

**Files:**
- Create: `.git/` via `git init -b main`

- [ ] **Step 1: Run `make clean && make`**
- [ ] **Step 2: Run `./attention_main --verify`, `./test_small`, `./test_openmp`, and `./test_blas`**
- [ ] **Step 3: Initialize git and inspect `git status --short`**
- [ ] **Step 4: Stage the cleaned tree and create an initial commit**
