import matplotlib.pyplot as plt
import numpy as np
import h5py
import os


def log(msg, logger=None):
    if logger is None:
        print(msg)
    else:
        logger.write(msg)
        logger.flush()


def raise_error(err_msg, logger=None):
    if logger is None:
        raise RuntimeError(err_msg)
    logger.write(err_msg)
    logger.flush()
    logger.close()
    raise RuntimeError()



def load_gene_data(basedir='./'):
    file_name = os.path.join(basedir, 'data/Kemmeren.hdf5')
    f = h5py.File(file_name, 'r')

    observations = f['obser']['data'][:] # (n_genes, n_obs)
    interventions = f['inter']['data'][:] # (n_genes, n_int) each intervension is operated on a gene

    # change the array type to string
    genes = np.array([x.decode('utf-8') for x in f['ids']['genes'][:]])
    mutants = np.array([x.decode('utf-8') for x in f['ids']['mutants'][:]])
    return observations, interventions, genes, mutants


def get_gene_idx(gene_name, genes):
    return np.where(genes==gene_name)[0][0]


def check_sie(selected_gene_idx, target_gene_idx, genes, mutants, observations, interventions, 
              save_name=None, plot_when_verified=True, plot=True):
    # check the strong intervention effect    
    can_verify = False
    sie = False
    
    assert 0<=selected_gene_idx<len(genes), \
        f"selected_gene_idx should be in the range [0, {len(genes)-1}] but got {selected_gene_idx}"
    
    target_gene = genes[target_gene_idx]
    selected_gene = genes[selected_gene_idx]
    
    selected_cause_lower = np.percentile(observations[selected_gene_idx, :], 1)
    selected_cause_upper = np.percentile(observations[selected_gene_idx, :], 99)


    target_lower = np.percentile(observations[target_gene_idx, :], 1)
    target_upper = np.percentile(observations[target_gene_idx, :], 99)

    
    selected_gene_in_mutant_idx = np.where(mutants == selected_gene)[0]
    if selected_gene_in_mutant_idx.shape[0] > 0:
        intervention_val = (interventions[selected_gene_idx, selected_gene_in_mutant_idx].squeeze(), interventions[target_gene_idx, selected_gene_in_mutant_idx].squeeze())
        can_verify = ((intervention_val[0] > selected_cause_upper) or (intervention_val[0] < selected_cause_lower)) 
        sie = can_verify and ((intervention_val[1] > target_upper) or (intervention_val[1] < target_lower))
    
    if plot:
        if (plot_when_verified and can_verify) or (not plot_when_verified):
            plt.figure()
        
            plt.plot(interventions[selected_gene_idx, :], interventions[target_gene_idx, :], 'o', label='intervention', alpha=0.1)
            plt.axvline(selected_cause_lower, color='grey', linestyle='--')
            plt.axvline(selected_cause_upper, color='grey', linestyle='--')
            plt.axhline(target_lower, color='grey', linestyle='--')
            plt.axhline(target_upper, color='grey', linestyle='--')

            plt.plot(observations[selected_gene_idx, :], observations[target_gene_idx, :], 'x', label='observation', alpha=0.2)
            
            if can_verify:
                plt.scatter([intervention_val[0]], [intervention_val[1]], color='red', label='intervention value')

            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.xlabel(selected_gene)
            plt.ylabel(target_gene);
            plt.title(f"{selected_gene} can_verify={can_verify} sie={sie}")
            if save_name is not None:
                plt.savefig(save_name, bbox_inches='tight')
                plt.close()
            else:
                plt.show()
    return can_verify, sie


def check_sie_genes(selected_gene_idc, target_gene_idx, 
                    genes, mutants, observations, interventions, 
                    save_dir=None, plot_when_verified=True, plot=True, verbose=False, logger=None, 
                    save_prefix=None):
    n_can_verify = 0
    n_sie = 0
    sie_result = []
    verify_result = []
    for selected_gene_idx in selected_gene_idc:
        selected_gene = genes[selected_gene_idx]
        save_name = os.path.join(save_dir, f"{save_prefix}_{selected_gene}.png") if save_dir is not None else None
        can_verify, sie = check_sie(selected_gene_idx, target_gene_idx, 
                                    genes, mutants, observations, interventions,
                                    save_name=save_name,
                                    plot_when_verified=plot_when_verified, plot=plot)
        if can_verify:
            n_can_verify += 1
        if sie:
            n_sie += 1
        sie_result.append(sie)
        verify_result.append(can_verify)
        if verbose:
            log(f"\n{selected_gene} can_verify={can_verify} sie={sie}", logger)
    
    return sie_result, verify_result, n_sie, n_can_verify


def get_selected_gene_idx(selected_idx, target_gene_idx):
    # selected_idx is the index in the X_train, where X_train is all genes excluding the target
    # target_gene_idx is the index of the target gene in the original gene data
    # returns the selected_gene index in the original gene data
    
    selected_gene_idx = selected_idx
    if selected_gene_idx >= target_gene_idx:
            selected_gene_idx = selected_gene_idx + 1
    return selected_gene_idx

