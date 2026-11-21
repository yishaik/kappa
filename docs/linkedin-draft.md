# LinkedIn draft

An LLM judging another LLM can feel like quality control.

Until you measure the judge, it is mostly a second opinion with excellent
confidence.

I built Kappa: a tiny, zero-dependency toolkit for calibrating LLM-as-a-Judge
systems. It computes Cohen's kappa, shows the confusion matrix and disagreements,
checks drift, and lints judge prompts for common bias traps.

Then I used it on a real project instead of stopping at the README.

Web Terrarium is a living research interface. Its grounding judge checks whether
a generated claim is actually supported by the supplied evidence. I froze 20
human-labeled cases, ran the same small model with the same settings, and changed
only the judge prompt.

Baseline:
90% agreement, kappa 0.80, two disagreements.

Calibrated rubric:
95% agreement, kappa 0.90, one disagreement.

The rubric fixed an entity swap and a roadmap target that had been rewritten as a
guarantee. The remaining failure was more interesting: the model accepted bad
percentage arithmetic.

That result changed the design. The next guardrail is not a more eloquent prompt;
it is a deterministic numeric check before the LLM verdict.

That is the pattern I want Kappa to encourage:

1. label a small real set;
2. measure agreement beyond chance;
3. inspect disagreements;
4. let the residual errors choose the next engineering control;
5. keep the judge in eval/CI, not as an unquestioned source of truth.

Kappa: https://github.com/yishaik/kappa
Web Terrarium case study: https://github.com/yishaik/web-terrarium/tree/main/evals/grounding

#LLM #AIEngineering #Evals #OpenSource #RAG
