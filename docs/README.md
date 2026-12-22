# Team notes

Working notes for the DL Fall 2026 final project: designing an anti-collapse
criterion for a JEPA trained on The Well's `active_matter` dataset.

These notes are kept separate from the baseline code. To diff only code
against the untouched baseline, exclude this folder:

```bash
git diff baseline -- . ':!docs'
```

## Contents

| File | What it covers |
|---|---|
| [dataset.md](dataset.md) | How `active_matter` is generated (physics, equations, parameters, initial conditions), what is stored, and how the baseline loader turns it into training samples |
| [arm-noanti-results.md](arm-noanti-results.md) | The noanti baseline arm: full run results, collapse-signature diagnosis, probe scores, compute accounting |
| [sacreg-screen-progress.md](sacreg-screen-progress.md) | Our criterion's screening campaign: SACReg grid, the 15-epoch dip-peak-decline curve, two 30-epoch screening rounds (beta sweep, covariance and warmup ablations), selected configuration, official scorer readings, compute ledger |
| [b200-final-results.md](b200-final-results.md) | Final results of seven lane models trained on our private B200 server (SIGReg flip-invariance, Pooled Slow SVReg v3 widened and flip-invariance variants, SVReg clip and widened variants, the Barlow Twins editions; test linear 0.1255 is the lowest so far), official scorer receipts, GPU, time and memory accounting |
| [a100-v6-baselines.md](a100-v6-baselines.md) | Brief section 4 fairness: the three baselines (VICReg, no-anti-collapse, SIGReg) retrained on NYU HPC A100s with the final model's v6 encoder, identical to the originals except for the encoder (SIGReg also uses weight 1 instead of 20); test linear 0.0681 (ours, without flip) vs 0.2412 / 0.3016 / 0.4220 (baselines), same-encoder proof, receipts, GPU, time and memory accounting |

## Conventions

Every factual claim carries a source tag, so the report only cites what was checked:

| Tag | Meaning |
|---|---|
| **[card]** | The Well dataset card: `PolymathicAI/the_well`, `datasets/active_matter/README.md` |
| **[gen]** | Public generator script: `SuryanarayanaMK/Learning_closures`, `Kinetic_simulations.py` |
| **[code]** | This repo, with file and line |
| **[brief]** | Course project brief (`project-2.pdf`) |
| **[inferred]** | Our reasoning from the sources above; plausible but not directly confirmed |
| **[unverified]** | From memory or the literature; check before relying on it or citing it |

Add an entry under "Open questions" in the relevant file when something needs checking,
and move it into the main text (with a source tag) once it is confirmed.
