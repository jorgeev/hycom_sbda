# Smoke test of the fine-tuned chain (chain2xft_train.spec): one training sequence, 2 members, control and guided.
# Checks that the fine-tuned pair loads in the chain code, runs on the island-filled case, and the time per member.
source "$(dirname "${BASH_SOURCE[0]}")/chain2xft_train.spec"
RUN=tide_nt_sda_chain_2xft_smoke
CASE_RUN=tide_nt_sda_chain_2xft
K=2
SEQS=0
MEMBER_BATCH=2
