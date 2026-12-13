#!/bin/bash
# Trains and evaluates all configurations reported in the article.
#
#   bash scripts/run_all.sh /path/to/datasets            # seed 42 for all 32 configurations,
#                                                        # seeds 1 and 2 for the repeated ones
#   bash scripts/run_all.sh /path/to/datasets all-seeds  # seeds 1 and 2 for all 32 configurations
#
# The dataset folder must contain Dataset_BUSI_with_GT/, BUS-BRA/ and BUSI_groups.csv.
# Results are written to results/; finished runs are skipped, so the script can be restarted.
set -e
D=${1:?usage: bash scripts/run_all.sh /path/to/datasets [all-seeds]}
MODE=${2:-paper}
OUT=results
cd "$(dirname "$0")/.."

run () {  # model optimizer seed
  python training/run_revision_experiments.py \
    --busi "$D/Dataset_BUSI_with_GT" --busbra "$D/BUS-BRA" \
    --busi-groups "$D/BUSI_groups.csv" --out "$OUT" \
    --models "$1" --optimizers "$2" --seed "$3"
}

MODELS="resnet18 vgg16_bn densenet121 mobilenet_v3_large efficientnet_b0 convnext_tiny vit_b_16 swin_t"
OPTIMIZERS="adam adamw rmsprop lion"

# seed 42: all 32 configurations
for M in $MODELS; do for O in $OPTIMIZERS; do run "$M" "$O" 42; done; done

# seeds 1 and 2
REPEATED="convnext_tiny:adam convnext_tiny:adamw vgg16_bn:adamw swin_t:lion vit_b_16:adam vit_b_16:rmsprop
mobilenet_v3_large:adam mobilenet_v3_large:adamw mobilenet_v3_large:rmsprop mobilenet_v3_large:lion
vgg16_bn:adam convnext_tiny:lion convnext_tiny:rmsprop densenet121:adam swin_t:rmsprop"
if [ "$MODE" = "all-seeds" ]; then
  REPEATED=""
  for M in $MODELS; do for O in $OPTIMIZERS; do REPEATED="$REPEATED $M:$O"; done; done
fi
for SEED in 1 2; do
  for C in $REPEATED; do run "${C%%:*}" "${C##*:}" "$SEED"; done
done

python analysis/tables.py
python analysis/statistics.py
python analysis/figures.py
