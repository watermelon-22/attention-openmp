# attention-openmp Portfolio Repo Design

**Date:** 2026-04-21

## Goal

Turn the current course-project directory into a clean public GitHub portfolio repository that highlights the implementation, benchmark results, and final report without exposing redundant submission packaging or generated build artifacts.

## Target Presentation

The repository should read like a systems-performance project, not a course submission bundle. The landing page should lead with the project story, strongest benchmark outcomes, reproducibility notes, and a clear map of where to find code, results, and the final report.

## Keep

- `src/`, `include/`, `tests/`, `scripts/`
- `results/` with summary tables, figures, and raw benchmark evidence
- `report/` with a cleaned final report in Markdown and PDF form
- `README.md`, `Makefile`

## Remove Or Fold Away

- generated binaries and transient build output
- duplicate submission bundles and zip archives
- course-only packaging leftovers, `.DS_Store`, and duplicate readme files
- draft report fragments that are already incorporated into the final report

## Content Polish

- Rewrite `README.md` for portfolio presentation
- Add `.gitignore` for binaries and generated files
- Add lightweight `results/README.md` and `report/README.md` files so visitors can navigate supporting material quickly
- Rename final report assets from `*_draft` to public-facing names

## Verification

- `make clean && make`
- `./attention_main --verify`
- `./test_small`
- `./test_openmp`
- `./test_blas`

## Publish Readiness

Initialize git in the cleaned project, make a single intentional first commit, and leave the tree ready to push to a public GitHub repository.
