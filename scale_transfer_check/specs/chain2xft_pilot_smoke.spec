# Smoke of chain2xft_pilot_train: one sequence, two members, the blended pass only (the chain refuses a pilot
# that does not hold every sequence of the case, so the second pass cannot be smoked on a subset).
source "$(dirname "${BASH_SOURCE[0]}")/chain2xft_pilot_train.spec"
RUN=tide_nt_sda_chain_2xft_pilot_smoke
BLEND_RUN=tide_nt_sda_2xft_smoke
K=2
SEQS=0
STAGES="blend"
