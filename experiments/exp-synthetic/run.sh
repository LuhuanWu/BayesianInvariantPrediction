#!/usr/bin/env bash

# Run from the script directory so relative paths (e.g., ./conf/...) resolve
cd "$SCRIPT_DIR"


dimtype="lowdim"
n=200
act_prob_value=0.8
python run_synthetic_vi.py --${dimtype} --output_dir_name=output-test --E_list 10 --n_list ${n} --act_prob_list ${act_prob_value} --int_frac_list 0.6 --dgp_seed_list 10 --data_seed_list 10
