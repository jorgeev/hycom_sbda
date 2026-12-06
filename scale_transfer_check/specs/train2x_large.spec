# 2x fine-tune of the large-sigma expert (sigma 0.1-200), 48 h on 3 cards.
# Same settings as train2x_small.spec; see there.
MODE=train
EXPERT=large
STEPS=auto
BUDGET_H=45
BATCH=2
ACCUM=8
