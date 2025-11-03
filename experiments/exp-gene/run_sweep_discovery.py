import torch
import numpy as np
import pandas as pd
import pickle

import os
import time

from gene_data_utils import get_selected_gene_idx, load_gene_data, check_sie_genes, log, raise_error, get_gene_idx
from gene_model_utils import screen, train_icp, train_hidden_icp, train_bip_exact, train_eills, train_marginal, train_vi,  \
    val_icp, val_hidden_icp, val_bip_exact, val_marginal, val_screen, val_vi, val_eills


from bip.utils import Logger


import hydra
from omegaconf import DictConfig, OmegaConf


def train(cfg, observations, int_train, selected_gene_idc, target_gene_idx, block_id, logger=None,
          screen_model_name=None, screen_model=None):    

    models = {}

    # observations: (n_genes, n_obs), n_int: (n_genes, n_int)
    n_obs = observations.shape[1]
    n_int = int_train.shape[1]
    assert observations.shape[0] == int_train.shape[0], f"observations.shape[0]={observations.shape[0]} int_train.shape[0]={int_train.shape[0]}"
    print(f"n_obs: {n_obs}, n_int: {n_int}")
    
    if cfg.split_intervention > 1:
        perm = torch.randperm(n_int)
        slices = torch.split(perm, int(n_int/cfg.split_intervention))
        if len(slices)>=2 and (slices[-1].shape[0] < (n_obs/2)):
            # merge the last two slices
            last_slice = torch.cat([slices[-2], slices[-1]])
            slices = slices[:-2] + (last_slice,)
        E = 1 + len(slices)
    else:
        E = 2

    if cfg.run_icp or cfg.run_bip_exact or cfg.run_eills or cfg.run_hidden_icp:
        # select genes based on screening results
        data_obs_x = observations[selected_gene_idc, :].T
        data_obs_y = observations[target_gene_idx]
        data_int_x = int_train[selected_gene_idc, :].T
        data_int_y = int_train[target_gene_idx]
        
        if cfg.split_intervention == 1:
            xs = [data_obs_x, data_int_x]
            ys = [data_obs_y, data_int_y]
        else:
            xs = [data_obs_x] + [data_int_x[slice] for slice in slices]
            ys = [data_obs_y] + [data_int_y[slice] for slice in slices]
        
        assert len(xs) == len(ys) == E, f"len(xs)={len(xs)}, len(ys)={len(ys)} E={E}"
        
        if cfg.run_icp:
            models[f'icp-E{E}'] = train_icp(cfg, xs, ys, logger)
            
        if cfg.run_hidden_icp:
            models[f'hidden_icp-E{E}'] = train_hidden_icp(cfg, xs, ys, logger)
            
        if cfg.run_bip_exact:
            models[f'bip_exact-E{E}'] = train_bip_exact(cfg, xs, ys, logger)
            
        if cfg.run_eills:
            models[f'eills-E{E}'] = train_eills(cfg, xs, ys, logger)
        

    # Prepare pooled dataset without screening
    if cfg.run_marginal:
        pool_data = np.concatenate([observations, int_train], axis=1).T
        X_train = np.delete(pool_data, target_gene_idx, axis=1)
        y_train = pool_data[:, target_gene_idx]
        
        if cfg.run_marginal:
            models[f'marginal'] = train_marginal(cfg, X_train, y_train, target_gene_idx, logger)
            
    if cfg.run_lassocv:
        assert screen_model_name == 'lassocv', screen_model_name
        models['lassocv'] = screen_model # could be None if lasso failed
        
    if cfg.run_vi:
        data_obs_x = np.delete(observations, target_gene_idx, axis=0).T
        data_obs_y = observations[target_gene_idx]    
        data_int_x = np.delete(int_train, target_gene_idx, axis=0).T
        data_int_y = int_train[target_gene_idx]

        if cfg.split_intervention == 1:
            xs = [data_obs_x, data_int_x]
            ys = [data_obs_y, data_int_y]
        else:
            data_int_x_split = [data_int_x[slice] for slice in slices]
            data_int_y_split = [data_int_y[slice] for slice in slices]
            xs = [data_obs_x, *data_int_x_split]
            ys = [data_obs_y, *data_int_y_split]

        xs = [torch.tensor(x, dtype=torch.float32) for x in xs]
        ys = [torch.tensor(y, dtype=torch.float32) for y in ys]
            
        assert len(xs) == E, f"len(xs)={len(xs)} E={E}"
        data = {"xs": xs, "ys": ys, "E": len(xs), "type": "gene-perturbation", 
                "target_gene_idx": target_gene_idx, "block_id": block_id}
        models[f'vi-E{E}'] = train_vi(cfg, data, logger)

    return models
    

def val(cfg, models, 
        interventions_val, 
        selected_gene_idc,
        selected_genes,
        target_gene_idx,  
        genes, mutants_val, observations,
        selected_verify_result, selected_sie_result, logger=None):
    
    # make held-out predictions
    prediction_summary = pd.DataFrame()

    interventions_val_T = interventions_val.T # (n_val_obs, n_genes)
    interventions_val_selected_x = interventions_val_T[:, selected_gene_idc]
    interventions_val_y = interventions_val_T[:, target_gene_idx]
    interventions_val_x = np.delete(interventions_val_T, target_gene_idx, axis=1) # (n_val_obs, n_genes-1)

    discovery_summary = pd.DataFrame()
    
    for model_name, model_result in models.items():
        method = model_name.split('-')[0]
        if method == 'icp':
            _prediction, _discovery = val_icp(cfg, model_name, model_result, 
                                  selected_genes, selected_sie_result, selected_verify_result, 
                                  interventions_val_selected_x, interventions_val_y,
                                  logger)
            prediction_summary = pd.concat([prediction_summary, pd.DataFrame(_prediction)], ignore_index=True)
            discovery_summary = pd.concat([discovery_summary, pd.DataFrame(_discovery)], ignore_index=True)
        
        elif method == 'eills':
            _prediction, _discovery = val_eills(cfg, model_name, model_result, 
                                  selected_genes, selected_sie_result, selected_verify_result, 
                                  interventions_val_selected_x, interventions_val_y,
                                  logger)
            prediction_summary = pd.concat([prediction_summary, pd.DataFrame(_prediction)], ignore_index=True)
            discovery_summary = pd.concat([discovery_summary, pd.DataFrame(_discovery)], ignore_index=True)
        
        elif method == 'hidden_icp':
            _prediction, _discovery = val_hidden_icp(cfg, model_name, model_result, 
                                  selected_genes, selected_sie_result, selected_verify_result, 
                                  interventions_val_selected_x, interventions_val_y,
                                  logger)
            prediction_summary = pd.concat([prediction_summary, pd.DataFrame(_prediction)], ignore_index=True)
            discovery_summary = pd.concat([discovery_summary, pd.DataFrame(_discovery)], ignore_index=True)    
        
        elif method == 'bip_exact':
            _prediction, _discovery = val_bip_exact(cfg, model_name, model_result, 
                                                                    selected_genes, 
                                                                    selected_sie_result, selected_verify_result,
                                                                    interventions_val_selected_x, interventions_val_y,
                                                                    logger)
            prediction_summary = pd.concat([prediction_summary, pd.DataFrame(_prediction)], ignore_index=True)
            discovery_summary = pd.concat([discovery_summary, pd.DataFrame(_discovery)], ignore_index=True)
       
        elif method == 'marginal':
            _prediction, _discovery \
                = val_marginal(cfg, model_name, model_result, 
                               target_gene_idx, 
                               genes, mutants_val, observations, interventions_val, 
                               logger)

            discovery_summary = pd.concat([discovery_summary, pd.DataFrame(_discovery)], ignore_index=True)
        
        elif method == 'lassocv':
            _prediction, _discovery = val_screen(cfg, model_name, model_result, 
               selected_genes, 
               selected_sie_result, selected_verify_result, 
               interventions_val_x, interventions_val_y,
               logger)

            prediction_summary = pd.concat([prediction_summary, pd.DataFrame(_prediction)], ignore_index=True)       
            discovery_summary = pd.concat([discovery_summary, pd.DataFrame(_discovery)], ignore_index=True)
        
        elif method == 'vi':
            _prediction, _discovery = val_vi(cfg, model_name, model_result,
                                              target_gene_idx, 
                                              genes, mutants_val, observations, 
                                              interventions_val, 
                                              interventions_val_x, interventions_val_y, 
                                              logger)
            print("\n", model_name)
            print(_prediction)
            prediction_summary = pd.concat([prediction_summary, pd.DataFrame(_prediction)], ignore_index=True)
            discovery_summary = pd.concat([discovery_summary, pd.DataFrame(_discovery)], ignore_index=True)

        else:
            raise_error(f"\n\nModel {model_name} is not implemented.\n\n", logger)
    
    return prediction_summary, discovery_summary


def run_single_target_gene(cfg,  
                           target_gene_idx, block_id, 
                           observations, interventions, genes, mutants, 
                           training_slices, validation_slice, 
                           save_dir,
                           logger=None):
    """ 
        observations: np.array of shape (n_genes, n_obs)
        interventions: np.array of shape (n_genes, n_int)
    """
    interventions_train = interventions[:, training_slices]
    # removing the intervention data wher target gene is intervented on
    target_gene = genes[target_gene_idx]
    target_mutant_idx = np.where(mutants == target_gene)[0].squeeze()
    interventions_train = np.delete(interventions, target_mutant_idx, axis=1)

    if cfg.bootstrap:
        np.random.seed(cfg.seed)
        nobs = observations.shape[1]
        observations = observations[:, np.random.choice(nobs, nobs)]
        assert observations.shape[1] == nobs, f"observations.shape[1]={observations.shape[1]} nobs={nobs}"
        
        nint = interventions_train.shape[1]
        interventions_train = interventions_train[:, np.random.choice(nint, nint)]
        assert interventions_train.shape[1] == nint, f"interventions_train.shape[1]={interventions_train.shape[1]} nint={nint}"
            
    interventions_val = interventions[:, validation_slice]
    mutants_val = mutants[validation_slice]    
        
    # screening
    to_screen = cfg.run_icp or cfg.run_bip_exact or cfg.run_lassocv or cfg.run_eills or cfg.run_hidden_icp
    if to_screen:
        if cfg.screen.method is None:
            raise_error("Screening method is not provided", logger)
        # Make pool data of X_train and y_train
        _pool_data = np.concatenate([observations, interventions_train], axis=1)
        _pool_data = np.transpose(_pool_data, [1,0]) # (n_total, n_genes)
        _pool_y_train = _pool_data[:, target_gene_idx]
        _pool_X_train = np.delete(_pool_data, target_gene_idx, axis=1)
        
        _selected_idc, (screen_model_name, screen_model) = screen(cfg, _pool_X_train, _pool_y_train, logger)
        selected_gene_idc = np.array([get_selected_gene_idx(i, target_gene_idx) for i in _selected_idc])
        selected_genes = genes[selected_gene_idc]

        selected_sie_result, selected_verify_result, n_sie, n_verify = check_sie_genes(
            selected_gene_idc, target_gene_idx, genes, mutants_val, observations, interventions_val, 
            save_dir, 
            plot_when_verified=True, plot=True, verbose=True, logger=logger, 
            save_prefix=cfg.screen.method)
        logger.write(f"\n\n{n_verify} out of {len(selected_sie_result)} can be verified")
        logger.write(f"\n{n_sie} out of {len(selected_verify_result)} have strong intervention effect\n")

    else:
        selected_genes = selected_gene_idc = selected_verify_result = selected_sie_result = None
        screen_model_name = screen_model = None   
    
    
    models = train(cfg, observations, interventions_train, selected_gene_idc, 
                   target_gene_idx, block_id,
                   logger, 
                   screen_model_name, screen_model)

    prediction_summary, discovery_summary = val(cfg, models, 
        interventions_val, 
        selected_gene_idc,
        selected_genes,
        target_gene_idx,  
        genes, mutants_val, observations,
        selected_verify_result, selected_sie_result, logger)
    
    return prediction_summary, discovery_summary, models


@hydra.main(version_base=None, config_path="conf", config_name="sweep.yaml")
def main(cfg: DictConfig):

    # Step 0. Setup
    if cfg.save_dir[:2] == './':
        # replace './' with the current working directory
        cfg.save_dir = os.path.join(os.getcwd(), cfg.save_dir[2:])
    
    if not os.path.exists(cfg.save_dir):
        os.makedirs(cfg.save_dir)
    
    save_dir = cfg.save_dir   
    OmegaConf.save(cfg, os.path.join(save_dir, "conf.yaml"))
    
    
    logger = Logger(fpath=os.path.join(save_dir, "log_sweep.txt"))
    logger.write(f"\nSaving to directory: {save_dir}\n")
    logger.flush()

    
    exp_start_time = time.time()

    # Step 1. load data
    observations, interventions, genes, mutants = load_gene_data()

    n_genes, n_obs = observations.shape
    n_genes, n_int = interventions.shape
    # genes: an array of gene names, length: n_genes
    # mutants: an array of mutant names, length: n_obs+n_int
    
    logger.write(f"n_genes: {n_genes}, n_obs: {n_obs}, n_int: {n_int}\n")
    logger.flush()

    if cfg.icp.alpha_adjust_factor is None:
        cfg.icp.alpha_adjust_factor = n_int
    if cfg.hidden_icp.alpha_adjust_factor is None:
        cfg.hidden_icp.alpha_adjust_factor = n_int

    # Step 2. split the intervention genes into 5 blocks

    torch.manual_seed(cfg.seed)
    perm = torch.randperm(n_int)
    num_blocks = 5
    slices = torch.split(perm, int(n_int/num_blocks))
    if len(slices) > num_blocks:
        last_slice = torch.cat([slices[-2], slices[-1]])
        slices = slices[:-2] + (last_slice,)

    assert len(slices) == num_blocks, f"len(slices)={len(slices)} num_blocks={num_blocks}"


    # Step 3.
    if cfg.target_gene is None:
        start_gene_idx = cfg.start_gene_idx if cfg.start_gene_idx is not None else 0
        end_gene_idx = cfg.end_gene_idx if cfg.end_gene_idx is not None else n_genes
        assert 0<=start_gene_idx<end_gene_idx<=n_genes, f"start_gene_idx={start_gene_idx} end_gene_idx={end_gene_idx} n_genes={n_genes}"
            
        target_genes = genes[start_gene_idx:end_gene_idx]
    else:
        target_genes = cfg.target_gene.split(",")

    ## For each target gene, train a model to predict the target gene using the training set
    ## and then use validation to check the strong intervention effect
    for target_gene in target_genes:
        target_gene_start_time = time.time()
        target_gene_idx = get_gene_idx(target_gene, genes)
        
        target_gene_dir = os.path.join(save_dir, f"id{target_gene_idx}-{genes[target_gene_idx]}")
        if cfg.skip_existing and os.path.exists(target_gene_dir):
            logger.write(f"Skipping target_gene {target_gene_idx}: {target_gene}\n")
            continue
        
        if not os.path.exists(target_gene_dir):
            os.makedirs(target_gene_dir)
        
        # For each block, leave it out as validation, and using the remaining block as training set
        logger.write(f"\n\n#######################\nTarget gene {target_gene_idx}: {target_gene}\n#######################\n")
        
        prediction_across_blocks = []
        discovery_across_blocks = []
        
        for held_out_block in range(num_blocks):
            if (cfg.target_gene is not None) and (cfg.held_out_block is not None) and (held_out_block != cfg.held_out_block):
                continue
            
            logger.write(f"\n\n#######Block {held_out_block}#######\n")
            logger.flush()
            
            # get the slices which index is not held_out_block
            target_gene_block_dir= os.path.join(target_gene_dir, f"block{held_out_block}")
            if not os.path.exists(target_gene_block_dir):
                os.makedirs(target_gene_block_dir)
            cfg.vi.save_dir = os.path.join(target_gene_block_dir, "vi")
            logger_block = Logger(fpath=os.path.join(target_gene_block_dir, 'log.txt'))

            training_slices = torch.cat([slices[i] for i in range(num_blocks) if i != held_out_block]).numpy()
            validation_slices = slices[held_out_block].numpy()

            # run the experiment for a single target gene and a single held_out_block
            prediction_summary_df, discovery_summary_df, models = run_single_target_gene(cfg,  
                            target_gene_idx, held_out_block, 
                            observations, interventions, 
                            genes, mutants, 
                            training_slices, validation_slices, 
                            save_dir=target_gene_block_dir,
                            logger=logger_block)
            
            prediction_summary_df['held_out_block'] = held_out_block
            discovery_summary_df['held_out_block'] = held_out_block
            prediction_across_blocks.append(prediction_summary_df)
            discovery_across_blocks.append(discovery_summary_df)
            
            # save models
            with open(os.path.join(target_gene_block_dir, "models.pkl"), "wb") as f:
                pickle.dump(models, f)
            
            logger_block.flush()
            logger_block.close()
            
            if cfg.test or cfg.run_one_block: break

        ## aggregate prediction results across blocks
        prediction_across_blocks = pd.concat(prediction_across_blocks)
        # columns: method, val_rmse
        # group by method and compute the mean of val_rmse
        target_prediction_summary = prediction_across_blocks.groupby('method')['val_rmse'].agg(['mean', 'std']).reset_index()
        target_prediction_summary.columns = ['method', 'val_rmse', 'val_rmse_std']
        target_prediction_summary['target_gene_idx'] = target_gene_idx
        target_prediction_summary['target_gene'] = target_gene
        # re-order columns
        target_prediction_summary = target_prediction_summary[['target_gene_idx', 'target_gene', 'method', 'val_rmse', 'val_rmse_std']]        
        target_prediction_summary.to_csv(os.path.join(target_gene_dir, f"prediction.csv"), index=False)
        
        ## aggreagate discovery results across blocks
        discovery_across_blocks = pd.concat(discovery_across_blocks)
        # merge discovered genes
        target_discovery_summary = discovery_across_blocks.groupby('Model_name').agg({'Discovered_genes': lambda sets: set().union(*sets),
                                                                                     'Verified_genes': lambda sets: set().union(*sets),
                                                                                     'SIE_genes': lambda sets: set().union(*sets)})
        target_discovery_summary['target_gene_idx'] = target_gene_idx
        target_discovery_summary['target_gene'] = target_gene
        # re-order columns
        target_discovery_summary = target_discovery_summary[['target_gene_idx', 'target_gene', 'Discovered_genes', 'Verified_genes', 'SIE_genes']]
        
        # calculate statistics
        target_discovery_summary['n_discovered'] = target_discovery_summary['Discovered_genes'].apply(lambda x: len(x))
        target_discovery_summary['n_verified'] = target_discovery_summary['Verified_genes'].apply(lambda x: len(x))
        target_discovery_summary['n_sie'] = target_discovery_summary['SIE_genes'].apply(lambda x: len(x))

        # Index column is Model_name
        # only kept the name of genes if their number <=10
        for model_name in target_discovery_summary.index:
            for gene_name in ['Discovered_genes', 'Verified_genes', 'SIE_genes']:
                len_genes = len(target_discovery_summary.loc[model_name, gene_name])
                if len_genes > 10:
                    target_discovery_summary.loc[model_name , gene_name] = len_genes
        # final columns: Model_name,target_gene_idx,target_gene,Discovered_genes,Verified_genes,SIE_genes,n_discovered,n_verified,n_sie
        target_discovery_summary.to_csv(os.path.join(target_gene_dir, f"discovery.csv"))

        target_gene_end_time = time.time()
        logger.write(f"\n\n#########Target gene {target_gene_idx}: {target_gene} took {target_gene_end_time - target_gene_start_time} seconds.#########\n")
        if cfg.test: return

    exp_end_time = time.time()
    logger.write(f"\n\n------------------\nExperiment took {exp_end_time - exp_start_time} seconds.\n")
    logger.write(f"\nTotal number of target genes run: {len(target_genes)}\n")
    logger.flush()
    logger.close()


if __name__ == "__main__":
    main()