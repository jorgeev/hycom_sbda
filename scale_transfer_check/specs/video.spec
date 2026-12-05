# Two-expert video prior (step 90,000, switch at sigma 0.5), full sample:
# 16 training-date windows x 6 boxes, three variants. 0.5 goes to the small expert, 0.65 to the large one.
PRIOR=video
SIGMAS="0.05 0.1 0.2 0.5 0.65 1 2 5 20"
BATCH=8
