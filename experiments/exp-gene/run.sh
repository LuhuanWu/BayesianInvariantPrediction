
# example: run the first two genes
#python run_sweep_discovery.py start_gene_idx=0 end_gene_idx=2 save_dir=output-test run_icp=True run_bip_exact=True run_marginal=True run_lassocv=True run_vi=False seed=10

# example: run with specific target genes
python run_sweep_discovery.py target_gene=\'YMR103C,YMR321C\' save_dir=output-test run_icp=True run_bip_exact=True run_marginal=True run_lassocv=True run_vi=False seed=10
