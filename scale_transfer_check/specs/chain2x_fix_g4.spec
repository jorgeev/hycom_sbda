# Stabilisation test for the guided chain on the 2x grid. With the native settings (gamma x2)
# training sequences 1, 3 and 5 left the data range in the small-sigma stage, in fp32 too
# (jobs 13460817, 13460846). Here: the same three sequences, 4 members, guidance gain halved
# (gamma x4: step fraction x gain 0.82 instead of 1.64).
source "$(dirname "${BASH_SOURCE[0]}")/chain2x_rep.inc"
RUN=tide_nt_sda_chain_2x_fix
CASE_RUN=tide_nt_sda_chain_2x
SPLIT=train
K=4
SEQS="1,3,5"
STAGES=guided
ARM=g4
SDA_ARGS="$SDA_BASE --gamma-scale 4"
