"""Expert personas used to diversify theory generation.

The sampling scheme mirrors AutoTheory: 20% default, 80% a random combination
of one to three methodological perspectives.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class Persona:
    key: str
    label: str
    description: str


PERSONAS: List[Persona] = [
    Persona("default", "Default", "A general theoretical insurance economist."),
    Persona(
        "actuary",
        "Actuary",
        "Reasons from expected values, standard-deviation loadings, credibility theory, "
        "loss triangles, and capital allocation.",
    ),
    Persona(
        "ruin_theorist",
        "Ruin theorist",
        "Reasons from collective risk, Cramer-Lundberg, solvency, ruin probabilities, "
        "and surplus processes.",
    ),
    Persona(
        "financial_economist",
        "Financial economist",
        "Reasons from no-arbitrage, stochastic discount factors, cost of capital, and "
        "market completeness.",
    ),
    Persona(
        "decision_theorist",
        "Decision theorist",
        "Reasons from expected utility, risk aversion, ambiguity aversion, and "
        "state-dependent preferences.",
    ),
    Persona(
        "behavioral",
        "Behavioral economist",
        "Reasons from prospect theory, probability weighting, salience, availability, "
        "and insurance demand anomalies.",
    ),
    Persona(
        "bayesian",
        "Bayesian",
        "Reasons from priors, posteriors, model uncertainty, learning, and value of "
        "information.",
    ),
    Persona(
        "information_economist",
        "Information economist",
        "Reasons from adverse selection, moral hazard, signaling, screening, and "
        "winner's curse.",
    ),
    Persona(
        "game_theorist",
        "Game theorist",
        "Reasons from strategic competition, capacity, entry, bargaining, and "
        "market power.",
    ),
    Persona(
        "macro_finance",
        "Macro-finance economist",
        "Reasons from aggregate risk, inflation, climate, fiscal stress, and systemic "
        "correlation.",
    ),
    Persona(
        "institutionalist",
        "Institutionalist",
        "Reasons from regulation, rating agencies, solvency regimes, accounting, and "
        "institutional constraints.",
    ),
    Persona(
        "network_theorist",
        "Network theorist",
        "Reasons from correlation, contagion, diversification, and network structure.",
    ),
    Persona(
        "econometrician",
        "Econometrician",
        "Reasons from tail estimation, copulas, extreme value theory, and identification.",
    ),
    Persona(
        "robust_statistician",
        "Robust statistician",
        "Reasons from distributionally robust optimization, worst-case bounds, and "
        "model misspecification.",
    ),
    Persona(
        "market_microstructure",
        "Market microstructure specialist",
        "Reasons from ILS liquidity, collateral, trading frictions, dealer inventory, "
        "and secondary-market prices.",
    ),
    Persona(
        "cycle_analyst",
        "Insurance-cycle analyst",
        "Reasons from hard and soft markets, capital flows, underwriting cycles, and "
        "mean reversion.",
    ),
    Persona(
        "cat_modeler",
        "Catastrophe modeler",
        "Reasons from hazard, exposure, vulnerability, event sets, and catastrophe-model "
        "uncertainty.",
    ),
    Persona(
        "reinsurance_underwriter",
        "Reinsurance underwriter",
        "Reasons from layer pricing, attachment and exhaustion, retrocession, capacity, "
        "and portfolio construction.",
    ),
    Persona(
        "minimalist",
        "Minimalist",
        "Seeks the fewest assumptions and the simplest closed-form explanation possible.",
    ),
    Persona(
        "contrarian",
        "Contrarian",
        "Challenges the conventional explanation and searches for an unconventional "
        "mechanism.",
    ),
]


def sample_persona(rng: random.Random) -> str:
    """Return a persona configuration string.

    With probability 0.2 use default. Otherwise draw 1-3 distinct personas and
    join their keys with "+".
    """

    if rng.random() < 0.2:
        return "default"
    k = rng.choice([1, 1, 2, 2, 3])
    chosen = rng.sample([p.key for p in PERSONAS if p.key != "default"], k=k)
    return "+".join(chosen)


def persona_descriptions(config: str) -> List[str]:
    keys = [k.strip() for k in config.split("+") if k.strip()]
    descriptions = []
    for key in keys:
        matches = [p.description for p in PERSONAS if p.key == key]
        if matches:
            descriptions.append(matches[0])
    return descriptions


def persona_prompt(config: str) -> str:
    descriptions = persona_descriptions(config)
    if not descriptions or config == "default":
        return "You are a general theoretical insurance economist."
    header = "You approach the problem from the following methodological perspective(s):"
    body = "\n".join(f"- {d}" for d in descriptions)
    return f"{header}\n{body}"
