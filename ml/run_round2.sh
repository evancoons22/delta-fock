#!/bin/sh
# Round 2 of the transfer experiment: train on all 25 small molecules, hold out four
# larger ones. Trains a 3-member ensemble of direct surrogates and one delta model.
# Run from ml/ after ../scripts/gen_ml_datasets.sh. About 2.5 hours on a laptop.
set -e
TRAIN="h2 hf n2 co nh3 ch4 h2o hcn c2h2 co2 h2o2 formaldehyde ch2nh ch3f ethylene ch3oh n2h4 c2h6 ch3nh2 formic_acid formamide acetonitrile acetaldehyde ethanol propane"
HELD="dimethyl_ether acetic_acid acetamide acetone"
paths() { for m in $1; do printf '../data/ml/%s_6-31g ' "$m"; done; }
OPTS="--cutoff 7 --max-train 800 --hidden 96 --layers 4 --epochs ${EPOCHS:-150}"
mkdir -p runs/transfer2

uv run relabel.py --basis sto-3g --data $(paths "$TRAIN $HELD")
for seed in 0 1 2; do
    [ -f runs/transfer2/direct_s$seed.pt ] || uv run train_surrogate.py --data $(paths "$TRAIN") $OPTS \
        --seed $seed --out runs/transfer2/direct_s$seed.pt > runs/transfer2/direct_s$seed.log
done
[ -f runs/transfer2/delta_s0.pt ] || uv run train_surrogate.py --data $(paths "$TRAIN") $OPTS --delta \
    --out runs/transfer2/delta_s0.pt > runs/transfer2/delta_s0.log
uv run evaluate_transfer.py --data $(paths "$HELD") --pointwise $(paths "$TRAIN") \
    --surrogate runs/transfer2/direct_s0.pt runs/transfer2/direct_s1.pt runs/transfer2/direct_s2.pt \
    --delta runs/transfer2/delta_s0.pt --out runs/transfer2/transfer.json | tee runs/transfer2/transfer.log
