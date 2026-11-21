# Case study: calibrating Web Terrarium's grounding judge

Web Terrarium uses an LLM judge to decide whether a generated research claim is
fully supported by the evidence attached to it. Kappa keeps that judge out of the
runtime trust path and measures it as an offline quality gate.

## Reproducible result

Twenty reference cases were labeled before either judge run. The cases include
entity and metric swaps, arithmetic errors, uncertainty, causation, population
scope, unsupported generalization, and faithful paraphrase. Both runs used the
same cases and `gpt-4.1-nano-2025-04-14` at temperature 0 on 2026-08-24; only the
prompt changed.

| judge prompt | agreement | Cohen's kappa | disagreements |
|---|---:|---:|---:|
| vague baseline | 90% (18/20) | 0.80 | 2 |
| decomposed rubric | 95% (19/20) | 0.90 | 1 |

The calibrated prompt fixed two material failure modes: an entity swap and a
roadmap target rewritten as a guarantee. The remaining miss was a percentage
calculation, which points to the next engineering step: calculate numeric claims
deterministically before the LLM verdict.

This is a small calibration set, not a general benchmark. The useful artifact is
the workflow: freeze human labels, change one variable, inspect disagreements,
and make the residual error determine the next guardrail.

The cases, captured verdicts, prompts, and reproduction command live in
[Web Terrarium](https://github.com/yishaik/web-terrarium/tree/main/evals/grounding).
