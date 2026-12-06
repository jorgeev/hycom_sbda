# Chained-window SBDA on the 2x block-mean grid (3.64 km pixels, 931 km tiles), training dates.
# Case: scale_transfer_check/chain2x_case.py from tide_nt_sda_chain/case_train (same days; each
# tile contains the native patch). Sampler settings are those of tide_nt_sda_chain (job 2805):
# gamma x2, gamma-rows 2, stride 3, bf16, year fraction clipped to 0.38, overlap std 0.05.
# The two error tables of the chain are re-measured on the coarse training case
# (sda.assimilate_chain --measure-day-rep; native values in brackets):
#   daily mean inside a 6 h window: ssh_aviso 0.0187 (0.0183), sst_l4 0.235 (0.223), sss_l4 0.091 (0.071)
#   a pass used d hours away: within 6 % of the native table, made non-decreasing as there
RUN=tide_nt_sda_chain_2x
SPLIT=train
K=8
MEMBER_BATCH=4
CHAIN_ARGS="--overlap-std 0.05 --day-rep ssh_aviso=0.01873,sst_l4=0.2347,sss_l4=0.09108 --carry-rep ssh_swot=0.01855:0.03446:0.04791:0.05894:0.06858:0.07588:0.07805:0.08343:0.08754:0.09175:0.09646:0.1021:0.1094:0.1183:0.1335:0.143:0.1563:0.1563:0.1595:0.1745:0.1745:0.1745:0.1745"
