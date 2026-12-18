# Pilot + chained SBDA on the 2x grid with the 2x fine-tuned experts, training dates (sda/README_chain.md, "the
# pilot"). Two passes on the case of tide_nt_sda_chain_2xft, same members and seed: the blended run (stage blend,
# out/tide_nt_sda_2xft), then the chain, whose member m takes its 6 h mean temperature target from blended member m
# (--pilot, error 0.05 as the native tide_nt_sda_chain_pilot). The control is the one of tide_nt_sda_chain_2xft.
source "$(dirname "${BASH_SOURCE[0]}")/chain2xft_train.spec"
RUN=tide_nt_sda_chain_2xft_pilot
CASE_RUN=tide_nt_sda_chain_2xft
BLEND_RUN=tide_nt_sda_2xft
STAGES="blend guided"
BLEND_MEMBER_BATCH=2
CHAIN_ARGS="$CHAIN_ARGS --pilot $ROOT/out/$BLEND_RUN/$PAIR/$SPLIT/hat_s3/all/samples_sda_video_256.npz"
