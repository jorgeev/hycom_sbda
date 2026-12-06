# 2x fine-tune, smoke job (about 25 min on 3 cards; submit with --time=00:40:00).
# 1. one card each: batch 2, batch 3, batch 16 with gradient checkpointing (40 steps of the
#    small expert): seconds per step and peak memory on a Blackwell;
# 2. all cards: 30 steps of each expert from its step-90,000 seed with a checkpoint every 10
#    and a validation at 20, then the small one resumed to 40 and its checkpoint reloaded.
MODE=smoke
BATCH=2
ACCUM=8
BUDGET_H=45
