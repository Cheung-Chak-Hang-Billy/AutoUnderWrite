# Paper

`main.tex` is the working paper draft. It is self-contained: the bibliography is
inline, so no BibTeX run is required.

## Build

```bash
cd paper
pdflatex main.tex
pdflatex main.tex
```

## What the draft contains

- Framework: ten-stage pipeline, personas, verification, scoring, gates,
  sandbox, registry.
- Puzzle specifications and target tables with provenance.
- The 2.69 average reconciliation and the annual-time-unit correction.
- Experimental protocol and negative controls.
- Deterministic pilot results, clearly labeled as authored fixtures rather than
  LLM discoveries.
- Appendices on target reconciliation, prompt structure, and reproducibility.

## Before submission

1. Run Phase 0 and replace provisional targets in
   `src/auto_underwrite/puzzles/*/spec.yaml`.
2. Run the 1,000-run experiment for both puzzles and archive the registry.
3. Replace the pilot table with the main-run distribution table.
4. Add an independent referee and a human interpretability audit.
5. Add the frozen-data hash, model versions, and API cost accounting.
6. Expand the literature review and add the final bibliography.

The paper is deliberately explicit that the pilot is an engineering check. Do
not present the fixture scores as discovery results.
