#!/bin/bash

# List of act_prob values
act_prob_values=(0.05 0.2)
int_frac_values=(0.2 0.4 0.6 0.8 1.0)
n_list=(50 200 500)

# Define the dimtype variable
dimtype="highdim"
output_dir_name="highdim-sweep"

# Loop over each act_prob value
for act_prob_value in "${act_prob_values[@]}"; do
    for n in "${n_list[@]}"; do
        for int_frac in "${int_frac_values[@]}"; do
            python run_synthetic_vi.py --${dimtype} --output_dir_name=${output_dir_name} --n_list ${n} --act_prob_list ${act_prob_value} --int_frac_list ${int_frac} --dgp_seed_list 10 20 30 40 50 60 70 80 90 100 --data_seed_list 10 20 30 40 50 60 70 80 90 100
        done
    done
done
