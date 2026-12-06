# Smoke test of chain2x.slurm: one training-date sequence, 4 members, control and guided.
# Checks that the chain runs on the coarse case, its memory, and the time per member.
RUN=tide_nt_sda_chain_2x_smoke
SPLIT=train
K=4
SEQS=0
MEMBER_BATCH=4
CHAIN_ARGS="--overlap-std 0.05 --day-rep ssh_aviso=0.01873,sst_l4=0.2347,sss_l4=0.09108 --carry-rep ssh_swot=0.01855:0.03446:0.04791:0.05894:0.06858:0.07588:0.07805:0.08343:0.08754:0.09175:0.09646:0.1021:0.1094:0.1183:0.1335:0.143:0.1563:0.1563:0.1595:0.1745:0.1745:0.1745:0.1745"
