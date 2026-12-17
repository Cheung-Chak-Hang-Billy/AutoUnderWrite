"""Prompt templates for each pipeline stage."""

from __future__ import annotations

import json
from typing import Any, Dict, List

from .personas import persona_prompt
from .types import PuzzleSpec


def _target_lines(spec: PuzzleSpec, include_holdout: bool = False) -> str:
    targets = list(spec.targets)
    if include_holdout:
        targets += list(spec.holdout)
    return "\n".join(
        f"- {t.name}: target {t.value} (tolerance {t.tolerance})"
        for t in targets
        if t.role == "fit" or include_holdout
    )


def analysis_prompt(spec: PuzzleSpec, persona: str) -> Dict[str, str]:
    system = (
        "You are an expert insurance economist and actuary analyzing empirical pricing puzzles. "
        "Your task is to explain why standard models fail and to identify promising mechanisms. "
        "Be mechanistic, not hand-wavy. Think about capital, ambiguity, information, competition, "
        "regulation, and behavioral frictions.\n\n"
        + persona_prompt(persona)
    )
    user = f"""# Puzzle
{spec.title}

{spec.description}

# Empirical Facts
{chr(10).join('- ' + f for f in spec.facts)}

# Visible Targets
{_target_lines(spec)}

# Baseline
{spec.baseline_name}

# Additional Context
{spec.prompt_fragments.get('baseline_failure', '')}

# Your Analysis
Provide a structured analysis covering:
1. The 2-4 key facts that need explaining.
2. Why the baseline fails, mechanistically.
3. Which assumptions are likely wrong.
4. 3-5 promising theoretical directions, with specific functional forms.
5. Dead ends and why they are unlikely to work.
6. Constraints any successful theory must satisfy.
7. One unconventional angle worth exploring.

Be specific. Avoid vague suggestions such as "add frictions"; say exactly what friction and how it enters the premium.
"""
    return {"system": system, "user": user}


def evolution_prompt(
    spec: PuzzleSpec,
    analysis: str,
    strategy: str,
    parents: List[Dict[str, Any]],
) -> Dict[str, str]:
    system = (
        "You are an expert theoretical insurance economist. You propose novel pricing models "
        "that are mathematically precise and economically plausible. Parsimony is paramount: "
        f"you are fitting {len(spec.fit_targets)} visible target moments. Models with more free "
        "parameters than targets will be penalized. Before elaborating, verify that your mechanism "
        "can plausibly hit the targets with reasonable parameters. Do not use fudge factors, "
        "target lookups, or constants copied from the targets. Every output must be derived from "
        "the model's primitives."
    )
    parent_text = ""
    if parents:
        parent_text = "\n\n# Successful Parents\n"
        for p in parents[:2]:
            parent_text += (
                f"\n## {p.get('model_name', 'parent')} (score {p.get('total', 0)})\n"
                f"Insight: {p.get('proposal', {}).get('key_insight', '')}\n"
                f"Proposal: {json.dumps(p.get('proposal', {}), indent=2)[:4000]}\n"
                f"Referee: {json.dumps(p.get('referee', {}), indent=2)[:2000]}\n"
            )

    if strategy == "mutate":
        instruction = (
            "Mutate one parent. Prefer simplification: remove a parameter or combine terms. "
            "Then modify the mechanism, add an interaction, or add a new effect only if essential. "
            "Address at least one weakness identified by the referee."
        )
    elif strategy == "crossover":
        instruction = (
            "Combine the best elements of two parents. Aim for fewer total parameters than the "
            "sum of the parents. Find overlap and eliminate redundancy."
        )
    else:
        instruction = (
            "Propose a completely new theory that is different from the parents and from the "
            "obvious baseline. Focus on a mechanism, not a flexible curve."
        )

    user = f"""# Puzzle
{spec.title}

{spec.description}

# Empirical Facts
{chr(10).join('- ' + f for f in spec.facts)}

# Visible Targets
{_target_lines(spec)}

# Baseline
{spec.baseline_name}

# Problem Analysis
{analysis}

# Strategy
{strategy}: {instruction}
{parent_text}

# Output
Return JSON with these fields:
- model_name: short descriptive name
- key_insight: 1-2 sentence core insight
- formulas: object mapping each output name to a mathematical formula
- parameters: list of objects with name, economic_interpretation, and whether free or externally calibrated
- mechanism_explanation: why the mechanism produces the target values
- full_proposal: complete derivation from primitives to premium and moments
"""
    return {"system": system, "user": user}


def audit_prompt(proposal: Dict[str, Any]) -> Dict[str, str]:
    system = (
        "You are a mathematical insurance economist who audits derivations. Check every step. "
        "Verify dimensional consistency, layer identities, first-order conditions, market clearing, "
        "boundary conditions, monotonicity, and whether the final premium formulas follow from the "
        "primitives. Do not check calibrated numerical values. End with OVERALL: PASS or OVERALL: FAIL."
    )
    user = "Audit this proposal:\n\n" + json.dumps(proposal, indent=2)
    return {"system": system, "user": user}


def fix_prompt(proposal: Dict[str, Any], audit: str) -> Dict[str, str]:
    system = (
        "You are a theoretical insurance economist. Fix only the mathematical errors identified "
        "by the audit. Preserve the economic mechanism and model structure. Output the complete "
        "corrected proposal in the same JSON format as the original."
    )
    user = (
        "Original proposal:\n"
        + json.dumps(proposal, indent=2)
        + "\n\nAudit feedback:\n"
        + audit
    )
    return {"system": system, "user": user}


def pseudocode_prompt(spec: PuzzleSpec, proposal: Dict[str, Any]) -> Dict[str, str]:
    system = (
        "You write structured pseudocode for insurance pricing models. Every output must be "
        "derived from the model's primitives through the loss distribution and premium functional. "
        "No fudge factors, scaling knobs, lookup tables, or constants copied from targets. "
        "Organize the pseudocode into PARAMETERS, DERIVATION, COMPUTE OUTPUTS, and CONDITIONAL MOMENTS."
    )
    user = (
        f"Puzzle: {spec.title}\nOutputs: {', '.join(spec.outputs)}\n\n"
        "Proposal:\n"
        + json.dumps(proposal, indent=2)
    )
    return {"system": system, "user": user}


def pseudocode_review_prompt(proposal: Dict[str, Any], pseudocode: str) -> Dict[str, str]:
    system = (
        "You review pseudocode against a theoretical model. PASS only if the core mechanism is "
        "preserved, every output is derived from the model, and there are no target-encoding "
        "fudge factors. Return JSON with verdict (PASS/FAIL), issues, and summary."
    )
    user = (
        "Proposal:\n"
        + json.dumps(proposal, indent=2)
        + "\n\nPseudocode:\n"
        + pseudocode
    )
    return {"system": system, "user": user}


def code_prompt(spec: PuzzleSpec, proposal: Dict[str, Any], pseudocode: str) -> Dict[str, str]:
    function_name = str(spec.metadata.get("function_name", "compute_moments"))
    system = (
        "You are an expert Python programmer implementing an insurance pricing model. "
        "Write a self-contained, pure, deterministic function. Do not read files, access the "
        "network, print, or use target values. Only math and numpy/scipy are allowed. "
        "Return a dictionary with exactly the required output keys. Use the provided common "
        "random inputs when the model is dynamic."
    )
    user = (
        f"Implement `{function_name}(params, inputs)` for this puzzle.\n\n"
        f"Required outputs: {', '.join(spec.outputs)}\n\n"
        f"Calibration inputs available: {json.dumps(spec.calibration_inputs, indent=2)}\n\n"
        "Pseudocode:\n"
        + pseudocode
        + "\n\nProposal:\n"
        + json.dumps(proposal, indent=2)
        + "\n\nReturn only a Python code block."
    )
    return {"system": system, "user": user}


def code_review_prompt(spec: PuzzleSpec, pseudocode: str, code: str) -> Dict[str, str]:
    system = (
        "You review Python code against pseudocode for an insurance pricing model. PASS only if "
        "the code implements the pricing kernel or premium functional, computes every target "
        "output, contains no hardcoded target values, no file or network access, and no fudge "
        "parameters. Return JSON with verdict (PASS/FAIL), issues, and summary."
    )
    user = (
        f"Required outputs: {', '.join(spec.outputs)}\n\n"
        "Pseudocode:\n"
        + pseudocode
        + "\n\nCode:\n```python\n"
        + code
        + "\n```"
    )
    return {"system": system, "user": user}


def calibration_prompt(spec: PuzzleSpec, proposal: Dict[str, Any], code: str) -> Dict[str, str]:
    system = (
        "You specify parameter bounds, defaults, and robustness test values for an insurance "
        "pricing model. Bounds should be wide enough for optimization but economically sensible. "
        "Return JSON with a `parameters` list; each entry has name, bounds, default, and test_values."
    )
    user = (
        f"Puzzle outputs: {', '.join(spec.outputs)}\n\n"
        "Proposal:\n"
        + json.dumps(proposal, indent=2)
        + "\n\nCode:\n```python\n"
        + code[:8000]
        + "\n```"
    )
    return {"system": system, "user": user}


def referee_prompt(
    spec: PuzzleSpec,
    proposal: Dict[str, Any],
    scores: Dict[str, Any],
    outputs: Dict[str, float],
    verification: Dict[str, Any],
) -> Dict[str, str]:
    system = (
        "You are a senior referee for a top insurance economics or actuarial journal. Judge "
        "empirical fit, economic plausibility, novelty, parsimony, and implementation quality. "
        "Be constructive, specific, and rigorous. Return JSON with score (0-100), recommendation "
        "(reject/major_revision/minor_revision/accept), summary, strengths, weaknesses, suggestions, "
        "novelty_assessment, economic_plausibility, and reasoning."
    )
    user = (
        f"Puzzle: {spec.title}\n\n"
        "Proposal:\n"
        + json.dumps(proposal, indent=2)
        + "\n\nQuantitative scores:\n"
        + json.dumps(scores, indent=2)
        + "\n\nModel outputs:\n"
        + json.dumps(outputs, indent=2)
        + "\n\nVerification:\n"
        + json.dumps(verification, indent=2)
    )
    return {"system": system, "user": user}
