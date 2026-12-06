# 2x fine-tune of the small-sigma expert (sigma 0.001-1), 48 h on 3 cards.
# Seed: native step-90,000 snapshot (EMA weights), new optimiser, lr 1e-4, warm-up 500,
# cosine to 0. Global batch 2 x 3 x 8 = 48, as in the native run.
# STEPS=auto: as many steps as fit 45 h at the speed this job measures on its own cards
# (about 25,000 if a Blackwell equals an A100).
MODE=train
EXPERT=small
STEPS=auto
BUDGET_H=45
BATCH=2
ACCUM=8
