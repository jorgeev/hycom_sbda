# Stabilisation test for the guided chain on the 2x grid, second arm: native gain (gamma x2)
# but the guidance does not go through the network's Jacobian (--detach). If this is stable
# and gamma x2 with the Jacobian is not, the Jacobian of the experts on the coarse grid is
# what amplifies the misfit. Same sequences and members as chain2x_fix_g4.spec.
source "$(dirname "${BASH_SOURCE[0]}")/chain2x_rep.inc"
RUN=tide_nt_sda_chain_2x_fix
CASE_RUN=tide_nt_sda_chain_2x
SPLIT=train
K=4
SEQS="1,3,5"
STAGES=guided
ARM=detach
SDA_ARGS="$SDA_BASE --detach"
