import numpy as np
import torch
import itertools
import os
import sys
import time


from sklearn.linear_model import LinearRegression
import scipy
import omegaconf

from gene_data_utils import log, raise_error, get_selected_gene_idx, check_sie_genes


from bip.utils import get_all_zs
from bip.core_utils import pi_analytical, _np_pad_select_xs
from bip.train_bip_vi_linear import train as train_bip_vi


def marginal_regression(_x, _y):
    # Generate p marginal regression models
    #: _x: (n, p)
    #: _y: (n,)
    # regression _y on each dimension of _x and an additional intercept
    n, _p = _x.shape
    _y_mean = _y.mean()
    _x_mean = _x.mean(axis=0) # (p,)
    _x_centered = _x - _x_mean #(n,p)
    _y_centered = _y - _y_mean
    cov_xy = np.dot(_x_centered.T, _y_centered) / (_x_centered.shape[0] - 1)
    var_y = np.dot(_y_centered, _y_centered) / (_y_centered.shape[0] - 1)
    var_x = _x_centered.var(axis=0, ddof=1)
    se_x = np.sqrt(var_x) # (p,)
    assert se_x.shape == (_p,), f"se_x.shape={se_x.shape} _p={_p}"
    se_y = np.sqrt(var_y)
    coeff = cov_xy / (se_x*se_y)
    assert coeff.shape == (_p,), f"coeff.shape={coeff.shape} _p={_p}"
    
    intercept = _y_mean - coeff * _x_mean
    assert intercept.shape == (_p,), f"intercept.shape={intercept.shape} _p={_p}"
    
    # (n,p) * (p,) + (p,) -> (n,p)
    y_pred = _x * coeff + intercept
    sigma_hat = np.mean((y_pred - _y[:,None])**2, axis=0) # (p,)
    se = sigma_hat / (se_x * np.sqrt(n-2))
    t_stats = coeff / se
    
    return coeff, intercept, t_stats



def screen(cfg, X_train, y_train, logger=None):
    log("\n\n# Screen covariates\n", logger)
    
    start = time.time()

    if cfg.screen.method == 'lasso':
        log(f"\nUsing Lasso to screen covariates")

        from sklearn.linear_model import Lasso
        
        lasso_alpha = cfg.screen.lasso.alpha
        lasso = Lasso(alpha=lasso_alpha, fit_intercept=cfg.screen.lasso.include_intercept)
        lasso.fit(X_train, y_train)
        
        lasso_coef = lasso.coef_
        non_zero_idc = np.where(lasso_coef != 0)[0]
        log(f"\nNumber of non-zero coefficients = {len(non_zero_idc)}")
        if len(non_zero_idc) == 0:
            raise_error(f"\nAll covariates are zero. Try decreasing the lasso_alpha to smaller than {cfg.screen.lasso.alpha}", logger)
        
        screen_p_max = min(cfg.screen.p_max, len(non_zero_idc))
        non_zero_idc_sorted = np.argsort(np.abs(lasso_coef[non_zero_idc]))[::-1][:screen_p_max]
        selected_idc = non_zero_idc[non_zero_idc_sorted]
        model = lasso
    
    elif cfg.screen.method == 'lassocv':
        from sklearn.linear_model import LassoCV
        lasso = LassoCV(cv=cfg.screen.lassocv.nfolds,alphas=cfg.screen.lassocv.alphas,random_state=cfg.alg_seed)
        lasso.fit(X_train, y_train)
        
        lasso_coef = lasso.coef_
        non_zero_idc = np.where(lasso_coef != 0)[0]
        log(f"\nNumber of LassoCV non-zero coefficients = {len(non_zero_idc)}")
        if len(non_zero_idc) == 0:
            log(f"\nLasso failed. Use marginal regression to screen")
            
            marginal_coeff, marginal_intercept, marginal_coeff_t_stats = marginal_regression(X_train, y_train)
            non_zero_idc = np.where(marginal_coeff != 0)[0]
            log(f"\nNumber of Marginal non-zero coefficients = {len(non_zero_idc)}")
            
            coeff = marginal_coeff
            model = None
        else:
            coeff = lasso_coef
            model = lasso  
        screen_p_max = min(cfg.screen.p_max, len(non_zero_idc))
        non_zero_idc_sorted = np.argsort(np.abs(coeff[non_zero_idc]))[::-1][:screen_p_max]
        selected_idc = non_zero_idc[non_zero_idc_sorted]
    else:
        raise_error(f"Screening method {cfg.screen_method} is not implemented", logger)

    end = time.time()
    log(f"\nScreening took {end-start:.2f} seconds", logger)
    
    return selected_idc, (cfg.screen.method, model)
    
def val_screen(cfg, model_name, model_result, 
               selected_genes, 
               selected_sie_result, selected_verify_result, 
               interventions_val_x, interventions_val_y,
               logger):
    log(f"\n\n# Validating {model_name}\n", logger)
    screen_model = model_result
    if screen_model is None:
        log("\nNo screen model found, using marginal regression for validation")
        prediction_summary = {'method': [model_name], 'val_rmse': [None]}
        screen_discovery_summary = dict(Model_name=[model_name], Discovered_genes=[set()], Verified_genes=[set()], SIE_genes=[set()])
        return prediction_summary, screen_discovery_summary
        
    # make discovery using the selected genes

    discovered_idc = np.arange(len(selected_genes))
    discovered_genes, verifiable_genes, sie_genes = \
        get_discovery(discovered_idc, selected_sie_result, selected_verify_result, selected_genes)
    
    # directly make prediction using lasso model
    screen_pred = screen_model.predict(interventions_val_x)
    assert screen_pred.shape == interventions_val_y.shape, f"screen_pred.shape={screen_pred.shape} interventions_val_y.shape={interventions_val_y.shape}"
    screen_rmse = np.sqrt(np.mean((interventions_val_y - screen_pred)**2))
    prediction_summary = {'method': [model_name], 
                          'val_rmse': [screen_rmse]}
            
    discovery_msg = f"{model_name}: Discovered genes: {discovered_genes}, Verified genes: {verifiable_genes}, SIE genes: {sie_genes}\n"
    screen_discovery_summary = dict(Model_name=[model_name], Discovered_genes=[discovered_genes], Verified_genes=[verifiable_genes], SIE_genes=[sie_genes])
    
    log(discovery_msg, logger)
    
    return prediction_summary, screen_discovery_summary
    

def train_icp(cfg, xs, ys, verbose=True, logger=None):
    from causalicp import icp

    log("\n\n# Running ICP\n", logger)
    start = time.time()
    
    data = [np.concatenate([x, y[:,None]], axis=1) for x, y in zip(xs, ys)]
    target_dim = data[0].shape[1]-1

    E = len(data)
    p = data[0].shape[1]-1
    candidates = None
    if cfg.icp.p_max is not None:
        base = set(range(p))
        icp_p_max = min(cfg.icp.p_max, p)
        candidates = []
        for set_size in range(icp_p_max+1):
            candidates += list(itertools.combinations(base, set_size))
        candidates = [set(s) for s in candidates]
    icp_model = icp.fit(data, target_dim,
                        sets=candidates,
                        alpha=cfg.icp.alpha/cfg.icp.alpha_adjust_factor, precompute=True, verbose=False, color=False)
    
    if cfg.verbose:
        log(f"\nICP-E{E} estimate set: {icp_model.estimate}")
    end = time.time()
    log(f"\nICP-E{E} took {end-start:.2f} seconds", logger)
    return icp_model


def val_icp(cfg, model_name, model_result, 
            selected_genes, 
            selected_sie_result, selected_verify_result, 
            interventions_val_selected_x, interventions_val_y,
            logger):

    log(f"\n\n# Validating {model_name}\n", logger)    

    if model_result.conf_intervals is None:
        val_rmse = None
    else:
        coeff_conf_interval =model_result.conf_intervals[:,:-1]
        coeff_point_estimate = np.mean(coeff_conf_interval, axis=0)
        intercept_estimate = np.mean(model_result.intercept_conf_intervals)
        
        val_rmse = compute_rmse(x=interventions_val_selected_x, y=interventions_val_y,
                                coeff=coeff_point_estimate, intercept=intercept_estimate)
    
    prediction_summary = {"method": [model_name], 
                          "val_rmse": [val_rmse]}
    
    model_name_list = []
    discovered_genes_list = []
    verified_genes_list = []
    sie_genes_list = []
    discovery_msg = ''
    for alpha in cfg.icp.val.alpha:
        _model_name = f'{model_name}-alpha{alpha}'
        if alpha == cfg.icp.alpha:
            estimate = model_result.estimate
        else:
            estimate = model_result.fit(alpha=alpha/cfg.icp.alpha_adjust_factor)
            
        if estimate is None:
            discovered_genes, verifiable_genes, sie_genes = set(), set(), set()
        else:
            discovered_idc = np.array(list(estimate))
            discovered_genes, verifiable_genes, sie_genes = \
                get_discovery(discovered_idc, selected_sie_result, selected_verify_result, selected_genes)
        
        discovery_msg += f"\n{_model_name}: Discovered genes: {discovered_genes}, Verified genes: {verifiable_genes}, SIE genes: {sie_genes}"
        
        model_name_list.append(_model_name)
        discovered_genes_list.append(discovered_genes)
        verified_genes_list.append(verifiable_genes)
        sie_genes_list.append(sie_genes)
        
    icp_discovery_summary = dict(Model_name=model_name_list,
                                 Discovered_genes=discovered_genes_list,
                                 Verified_genes=verified_genes_list,
                                 SIE_genes=sie_genes_list)

    log(discovery_msg, logger)
    return prediction_summary, icp_discovery_summary


def train_hidden_icp(cfg, xs, ys, logger=None):
    from causal_dantzig import fit_hiddenICP
    log("\n\n# Running Hidden ICP\n", logger)
    start = time.time()
    
    def prepare_hidden_icp_data(xs, ys):
        env_indices = []
        n_cum = 0
        for x in xs:
            env_indices.append(np.arange(n_cum, n_cum+x.shape[0]))
            n_cum += x.shape[0]
        
        xs = np.concatenate(xs, axis=0)
        ys = np.concatenate(ys, axis=0)

        return xs, ys, env_indices
    
    xs_hiddenICP, ys_hiddenICP, env_indices_hiddenICP = prepare_hidden_icp_data(xs, ys)
    try:
        alpha = cfg.hidden_icp.alpha
        # keys:"betahat", "maximinCoefficients",  "ConfInt",  "pvalues", "colnames", "alpha"  
        # only betahat and pvalues would be used in validation  
        hidden_icp_result = fit_hiddenICP(xs_hiddenICP, ys_hiddenICP, env_indices_hiddenICP, 
                                          alpha=alpha, mode="asymptotic", 
                                          intercept=cfg.hidden_icp.include_intercept)
            
    except Exception as e:
        logger.write(f"\nError encountered in HiddenICP: {e}\n")
        hidden_icp_result = None
    
    end = time.time()
    log(f"\nHidden ICP took {end-start:.2f} seconds", logger)
    return hidden_icp_result


def val_hidden_icp(cfg, model_name, model_result,
                   selected_genes,
                   selected_sie_result, selected_verify_result,
                   interventions_val_selected_x, interventions_val_y,
                   logger):
    log(f"\n\n# Validating {model_name}\n", logger)
    
    if model_result is None:
        val_rmse = None
        discovered_genes, verifiable_genes, sie_genes = set(), set(), set()
        discovery_msg = f"{model_name}: algorithm failed\n"
    else:
        full_coeff = model_result['betahat']
        coeff = full_coeff[:-1]
        intercept = full_coeff[-1]
        val_rmse = compute_rmse(x=interventions_val_selected_x, y=interventions_val_y,
                                coeff=coeff, intercept=intercept)
    
        # discovery
        model_name_list = []
        discovered_genes_list = []
        verified_genes_list = []
        sie_genes_list = []
        discovery_msg = ""
        pvalues = model_result['pvalues']
        alpha_correct_list = [False]
        if cfg.icp.val.alpha != 1:
            alpha_correct_list.append(True)
        for alpha_correct in alpha_correct_list:
            for alpha in cfg.icp.val.alpha:
                _model_name = f'{model_name}-alpha{alpha}'
                if alpha_correct:
                    _model_name += '-corrected'
                    alpha = alpha / cfg.icp.alpha_adjust_factor
                significant_idc_including_intercept = np.where(pvalues<alpha)[0]
                if len(significant_idc_including_intercept) == 0:
                    discovered_idc = set()
                else:
                    p = len(full_coeff) - 1
                    discovered_idc = significant_idc_including_intercept[significant_idc_including_intercept < p]
            
                if discovered_idc is None:
                    discovered_genes, verifiable_genes, sie_genes = set(), set(), set()
                else:
                    discovered_genes, verifiable_genes, sie_genes = \
                        get_discovery(discovered_idc, selected_sie_result, selected_verify_result, selected_genes)
                    discovery_msg += f"{_model_name}: Discovered genes: {discovered_genes}, Verified genes: {verifiable_genes}, SIE genes: {sie_genes}\n"
                    
                model_name_list.append(_model_name)
                discovered_genes_list.append(discovered_genes)
                verified_genes_list.append(verifiable_genes)
                sie_genes_list.append(sie_genes)
                
    discovery_summary = dict(Model_name=model_name_list,
                                Discovered_genes=discovered_genes_list,
                                Verified_genes=verified_genes_list,
                                SIE_genes=sie_genes_list)
    log(discovery_msg, logger)
    prediction_summary = {"method": [model_name],
                            "val_rmse": [val_rmse]}
    return prediction_summary, discovery_summary


def get_discovery(discovered_idc, sie_result, verify_result, selected_genes):
    """
    Args:
        discovered_idc: indices in selected_genes that are discovered by a model
        sie_result: the sie result for each of the selected genes
        verify_result: the verifiable result for each of the selected genes
        selected_genes: all the genes considered by a model

    Returns:
        discovered_genes: a set of discovered genes
        verifiable_genes: a set of verifiable genes
        sie_genes: a set of genes where SIE=True
    """
    assert len(sie_result) == len(selected_genes), f"len(sie_result)={len(sie_result)} len(selected_genes)={len(selected_genes)}"
    assert len(verify_result) == len(selected_genes), f"len(verify_result)={len(verify_result)} len(selected_genes)={len(selected_genes)}"
    
    if len(discovered_idc) > 0:
        assert min(discovered_idc) >= 0, f"min(discovered_idc)={min(discovered_idc)}"
        assert max(discovered_idc) < len(selected_genes), f"max(discovered_idc)={max(discovered_idc)} len(selected_genes)={len(selected_genes)}"
        discovered_genes = set(selected_genes[discovered_idc])
        verifiable_genes = set([selected_genes[i] for i in discovered_idc if verify_result[i] > 0])
        sie_genes = set([selected_genes[i] for i in discovered_idc if sie_result[i] > 0])
    else:
        discovered_genes = verifiable_genes = sie_genes = set()
    
    return discovered_genes, verifiable_genes, sie_genes


def train_bip_exact(cfg, xs, ys, logger=None):
    log("\n\n# Running BIP Exact\n", logger)
    start = time.time()
    E = len(xs)
        
    xs = [torch.tensor(x, dtype=torch.float32) for x in xs]
    ys = [torch.tensor(y, dtype=torch.float) for y in ys]
    p = xs[0].shape[1]

    zs = get_all_zs(p, p_max=cfg.bip_exact.analytical_p_max) # (num_zs, p_max)
    ols_result, log_posterior, posterior = pi_analytical(zs, xs, ys, use_vectorize=cfg.bip_exact.vectorize, 
                                                         include_intercept=cfg.bip_exact.include_intercept, 
                                                         keep_intercept=cfg.bip_exact.keep_intercept)
    # posterior: (num_zs, )

    zs = zs.numpy()
    posterior = posterior.numpy()
    marginal_posterior = np.zeros(p)
    for i in range(p):
        marginal_posterior[i] = np.sum(posterior[zs[:,i]==1])
        
    posterior_sorted_idx = np.argsort(posterior)[::-1]
    marginal_sorted_idx = np.argsort(marginal_posterior)[::-1]
    
    # ols_result are in torch.tensors
    result = {'ols_result': ols_result, 
              'posterior': posterior, 
              'marginal_posterior': marginal_posterior, 
              'posterior_sorted_idx': posterior_sorted_idx, 
              'marginal_sorted_idx': marginal_sorted_idx, 
              }
    if cfg.verbose:
        log(f"\nBIP Exact-E{E} estimate set: {marginal_posterior[marginal_sorted_idx]}", logger)        
    end = time.time()
    log(f"\nBIP Exact-E{E} took {end-start:.2f} seconds", logger)
    return result


def val_bip_exact(cfg, model_name, model_result, 
            selected_genes, 
            selected_sie_result, selected_verify_result, 
            interventions_val_selected_x, interventions_val_y,
            logger
           ):
    """exact BIP inference, which is exhaustive search over all possible subsets of the covariates"""
    log(f"\n\n# Validating {model_name}\n", logger)
        
    marginal_sorted_idx = model_result['marginal_sorted_idx']
    marginal_posterior = model_result['marginal_posterior']
    posterior = model_result['posterior'] # (M,)
    posterior_sorted_idx = model_result['posterior_sorted_idx']
    global_coeff_arr = model_result['ols_result'][5] # (M, p)
    posterior_mean_coeff = np.dot(posterior, global_coeff_arr.numpy()) # (p,)
    posterior_mode_coeff = global_coeff_arr[posterior_sorted_idx[0]]                
    mode_idx = marginal_sorted_idx[0]
    
    if cfg.bip_exact.include_intercept:
        val_rmse = compute_rmse(x=interventions_val_selected_x, y=interventions_val_y,
                                coeff=posterior_mean_coeff[:-1], intercept=posterior_mean_coeff[-1])
        val_rmse_mode = compute_rmse(x=interventions_val_selected_x, y=interventions_val_y,
                                        coeff=posterior_mode_coeff[:-1], intercept=posterior_mode_coeff[-1])
    else:
        val_rmse = compute_rmse(x=interventions_val_selected_x, y=interventions_val_y,
                                coeff=posterior_mean_coeff, intercept=None)
        val_rmse_mode = compute_rmse(x=interventions_val_selected_x, y=interventions_val_y,
                                        coeff=posterior_mode_coeff, intercept=None)
        
    prediction_summary = {"method": [model_name, model_name+"-mode"],
                          "val_rmse": [val_rmse, val_rmse_mode]}
    
    model_name_list = []
    discovered_genes_list = []
    verifiable_genes_list = []
    sie_genes_list = []
    
    discovery_msg = ""
    for marginal_threshold in cfg.bip_exact.val.marginal_threshold:
        assert 0 < marginal_threshold < 1, f"marginal_threshold={marginal_threshold}"
        
        mode_method_name = f'{model_name}-ts{marginal_threshold}-mode'
        likely_method_name = f'{model_name}-ts{marginal_threshold}-likely'

        ## only add the result when the marginal posterior is greater than 0.5
        bip_exact_mode_posterior_prob = marginal_posterior[mode_idx]
        if bip_exact_mode_posterior_prob > marginal_threshold:
            if mode_idx == len(selected_genes):
                bip_exact_mode_discovered_idc = []
            else:
                bip_exact_mode_discovered_idc = [mode_idx]
        else:
            bip_exact_mode_discovered_idc = []
        
        mode_discovered_genes, mode_verifiable_genes, mode_sie_genes = \
            get_discovery(bip_exact_mode_discovered_idc, selected_sie_result, selected_verify_result, selected_genes)
        discovery_msg += f"\n{mode_method_name}: Discovered genes: {mode_discovered_genes}, Verified genes: {mode_verifiable_genes}, SIE genes: {mode_sie_genes}"

        # take the solutions where marginal > marginal_threshold (marginal)
        bip_exact_likely_discovered_idc = np.where(marginal_posterior > marginal_threshold)[0]
        bip_exact_likely_discovered_idc = bip_exact_likely_discovered_idc[bip_exact_likely_discovered_idc!=len(selected_genes)]
        likely_discovered_genes, likely_discovered_verifiable_genes, likely_discovered_sie_genes \
            = get_discovery(bip_exact_likely_discovered_idc, selected_sie_result, selected_verify_result, selected_genes)
        discovery_msg += f"\n{likely_method_name}: Discovered genes: {likely_discovered_genes}, Verified genes: {likely_discovered_verifiable_genes}, SIE genes: {likely_discovered_sie_genes}"
        
        model_name_list+= [mode_method_name, likely_method_name]
        discovered_genes_list += [mode_discovered_genes, likely_discovered_genes]
        verifiable_genes_list += [mode_verifiable_genes, likely_discovered_verifiable_genes]
        sie_genes_list += [mode_sie_genes, likely_discovered_sie_genes]
        
        
    log(discovery_msg, logger)
        
    discovery_summary = dict(Model_name=model_name_list, 
                            Discovered_genes=discovered_genes_list, 
                            Verified_genes=verifiable_genes_list, 
                            SIE_genes=sie_genes_list)
    
    return prediction_summary, discovery_summary
    

def train_vi(cfg, data, logger):
    logger.write("\n\n# Running VI\n")
    start = time.time()
    if cfg.vi.use_wandb:
        cfg.vi.wandb_project = cfg.vi.wandb_project_base + f"-{data['target_gene_idx']}"
        if cfg.vi.wandb_run_name is None:
            cfg.vi.wandb_run_name = f"E{data['E']}-b{data['block_id']}"
    result = train_bip_vi(cfg.vi, data, logger)
    final_sigma = result['optimization']['final_sigma']
    best_sigma = result['optimization']['best_sigma']
    if cfg.vi.pi.include_intercept:
        assert best_sigma[-1] ==1, best_sigma[-1]
        assert final_sigma[-1] == 1, final_sigma[-1]
    
    best_sigma = best_sigma[:-1]
    final_sigma = final_sigma[:-1]

    final_iter = result['optimization']['final_iter']
    best_iter = result['optimization']['best_iter']
    best_elbo = result['optimization']['best_elbo']
    final_elbo = result['optimization']['final_elbo']
    
    
    ## Generate posterior samples
    sample_size = 20
    us = np.random.rand(sample_size, best_sigma.shape[0])
    zs = us < best_sigma # (sample_size, p) boolean
    
    # compute betas given zs
    pooled_x = np.concatenate([x for x in data['xs']], axis=0) # (N_total, p)
    if cfg.vi.pi.include_intercept:
        pooled_x = np.concatenate([pooled_x, np.ones((pooled_x.shape[0], 1))], axis=1) # (N_total, p+1)
        zs = np.concatenate([zs, np.ones((sample_size, 1), dtype=bool)], axis=1) # (sample_size, p+1)
    pooled_y = np.concatenate([y for y in data['ys']], axis=0) # (N_total,)
    pooled_x_given_zs = _np_pad_select_xs(zs, pooled_x) # (M, N_total, l0_max)
    
    xtx = np.einsum('mni,mnj->mij', pooled_x_given_zs, pooled_x_given_zs) # (M, l0_max, l0_max)
    xty = np.einsum('mni,nj->mij', pooled_x_given_zs, pooled_y[:,None]) # (M, l0_max, 1)
    betas = np.linalg.solve(xtx+1e-4*np.eye(xtx.shape[-1]), xty).squeeze(-1) # (M, l0_max)
    
    # get the mode and beta given mode
    z_mode = best_sigma > 0.5
    if cfg.vi.pi.include_intercept:
        z_mode = np.concatenate([z_mode, [True]], axis=0)
    pooled_x_given_mode = pooled_x[:,z_mode]
    xtx = np.einsum('ni,nj->ij', pooled_x_given_mode, pooled_x_given_mode) # (p0, p0)
    xty = np.einsum('ni,nj->ij', pooled_x_given_mode, pooled_y[:,None]) # (p0, 1)
    beta_given_mode = np.linalg.solve(xtx+1e-4*np.eye(xtx.shape[-1]), xty).squeeze(-1)

    end = time.time()
    logger.write(f"\nVI took {end-start:.2f} seconds")
    return dict(final_sigma=final_sigma, final_iter=final_iter,
                best_sigma=best_sigma, best_iter=best_iter,
                best_zs_samples=zs, best_betas_given_zs=betas,
                best_mode=z_mode, best_beta_given_mode=beta_given_mode,
                best_elbo=best_elbo, final_elbo=final_elbo)


def val_vi(cfg, model_name, model_result, 
           target_gene_idx,
           genes, mutants_val, observations, 
           interventions_val,
           interventions_val_x, interventions_val_y,
           logger=None):
    """variational inference version of probabilistic invariance method"""
    log(f"\n\n# Validating {model_name}\n", logger)
    
    if not os.path.exists(cfg.vi.save_dir):
        os.makedirs(cfg.vi.save_dir)
    
    if cfg.vi.pi.include_intercept:
        interventions_val_x = np.concatenate([interventions_val_x, np.ones((interventions_val_x.shape[0], 1))], axis=1)

    # compute RMSE
    # use best sigma    
    zs, betas = model_result['best_zs_samples'], model_result['best_betas_given_zs']

    interventions_val_x_given_zs_indices = _np_pad_select_xs(zs, interventions_val_x)
    # (M, N, p0) @ (M, p0, 1) -> (M, N, 1) -> (M, N)
    pred = (interventions_val_x_given_zs_indices @ betas[:,:,None]).squeeze(-1)
    pred_err = pred - interventions_val_y
    val_rmse = np.sqrt(np.mean(pred_err**2))
    
    z_mode, beta_mode = model_result['best_mode'], model_result['best_beta_given_mode']
    interventions_val_x_given_mode = interventions_val_x[:,z_mode]
    pred = interventions_val_x_given_mode @ beta_mode
    pred_err = pred - interventions_val_y
    val_rmse_mode = np.sqrt(np.mean(pred_err**2))    
        
    prediction_sumary = {"method": [model_name, model_name+"-mode"],
                         "val_rmse": [val_rmse, val_rmse_mode]}
    
    model_name_list = []
    discovered_genes_list = []
    verifiable_genes_list = []
    sie_genes_list = []
    
    discovery_msg = ""

    for sigma_type in ['best', 'final']:
        sigma = model_result[sigma_type+'_sigma'] # not including intercept
        assert sigma.shape[0] == len(genes) - 1, sigma.shape[0]
        top_feature_dims = np.argsort(sigma)[::-1][:10]
        assert np.all(top_feature_dims < len(genes)-1), top_feature_dims
        top_feature_probs = sigma[top_feature_dims]

        # pre-compute the SIE results for the top 10 features
        selected_gene_idc = []
        for feature_dim in top_feature_dims:
            selected_gene_idc.append(get_selected_gene_idx(feature_dim, target_gene_idx))
        selected_gene_idc = np.array(selected_gene_idc)
        selected_genes = genes[selected_gene_idc]    

        selected_sie_result, selected_verify_result, n_sie, n_verify \
            = check_sie_genes(
                selected_gene_idc, target_gene_idx, genes, mutants_val, observations, interventions_val, 
                cfg.vi.save_dir, 
                plot_when_verified=True, plot=True, verbose=True, logger=logger, 
                save_prefix="vi")
        logger.write(f"\n\n{n_verify} out of {len(selected_sie_result)} can be verified")
        logger.write(f"\n{n_sie} out of {len(selected_verify_result)} have strong intervention effect\n")
        
        for marginal_threshold in cfg.vi.val.marginal_threshold:
            assert 0 < marginal_threshold < 1, f"marginal_threshold={marginal_threshold}"
            
            mode_method_name = f'{model_name}-{sigma_type}-ts{marginal_threshold}-mode'
            likely_method_name = f'{model_name}-{sigma_type}-ts{marginal_threshold}-likely'

            ## only add the result when the marginal posterior is greater than 0.5
            pi_mode_posterior_prob = top_feature_probs[0]
            mode_idx = 0
            if pi_mode_posterior_prob > marginal_threshold:
                pi_mode_discovered_idc = [mode_idx]
            else:
                pi_mode_discovered_idc = []
            
            mode_discovered_genes, mode_verifiable_genes, mode_sie_genes = \
                get_discovery(pi_mode_discovered_idc, selected_sie_result, selected_verify_result, selected_genes)
            discovery_msg += f"\n{mode_method_name}: Discovered genes: {mode_discovered_genes}, Verified genes: {mode_verifiable_genes}, SIE genes: {mode_sie_genes}"

            # take the solutions where marginal > marginal_threshold (marginal)
            pi_likely_discovered_idc = np.where(top_feature_probs > marginal_threshold)[0]
            likely_discovered_genes, likely_discovered_verifiable_genes, likely_discovered_sie_genes \
                = get_discovery(pi_likely_discovered_idc, selected_sie_result, selected_verify_result, selected_genes)
            discovery_msg += f"\n{likely_method_name}: Discovered genes: {likely_discovered_genes}, Verified genes: {likely_discovered_verifiable_genes}, SIE genes: {likely_discovered_sie_genes}"
            
            model_name_list+= [mode_method_name, likely_method_name]
            discovered_genes_list += [mode_discovered_genes, likely_discovered_genes]
            verifiable_genes_list += [mode_verifiable_genes, likely_discovered_verifiable_genes]
            sie_genes_list += [mode_sie_genes, likely_discovered_sie_genes]
            
    
    log(discovery_msg, logger)
        
    discovery_summary = dict(Model_name=model_name_list, 
                            Discovered_genes=discovered_genes_list, 
                            Verified_genes=verifiable_genes_list, 
                            SIE_genes=sie_genes_list)
    return prediction_sumary, discovery_summary

    

def train_regression(cfg, X_train, y_train, logger=None):
    log("\n\n# Running Regression\n", logger)
    start = time.time()
    ols = LinearRegression(fit_intercept=True)
    ols.fit(X_train, y_train)
    end = time.time()
    log(f"\nRegression took {end-start:.2f} seconds", logger)
    return ols


def val_regression(cfg, model_name, model_result, 
                   interventions_val_x, interventions_val_y, 
                   logger=None):
    # this does not end up being used because p>n
    log(f"\n\n# Validating {model_name}\n", logger)
    
    ols = model_result
    # cannot compute SIE because n<p            
    
    # compute prediction using all coefficients
    ols_pred = ols.predict(interventions_val_x)
    assert ols_pred.shape == interventions_val_y.shape, f"ols_pred.shape={ols_pred.shape} interventions_val_y.shape={interventions_val_y.shape}"
    ols_rmse = np.sqrt(np.mean((interventions_val_y - ols_pred)**2))
    
    regression_summary = {"method": model_name,
                    "val_rmse": ols_rmse}
    return regression_summary, None


def train_marginal(cfg, X_train, y_train, target_gene_idx, logger=None):
    log("\n\n# Running Marginal\n", logger)
    start = time.time()
    
    n, p = X_train.shape
    marginal_coeff, marginal_intercept, marginal_coeff_t_stats = marginal_regression(X_train, y_train)
    
    # adjust the significance level for multiple testing of p covariates
    marginal_alpha_adjusted = cfg.marginal.alpha / p
    cutoff = scipy.stats.t.ppf(1-marginal_alpha_adjusted/2,n-2)
    
    # get the gene idc that are significant
    significant_idc = np.where(np.abs(marginal_coeff_t_stats) > cutoff)[0]
    significant_gene_idc = np.array([get_selected_gene_idx(significant_idx, target_gene_idx) for significant_idx in significant_idc])

    result = {'coeff': marginal_coeff,
                'intercept': marginal_intercept,
                't_stats': marginal_coeff_t_stats,
                'cutoff': cutoff, 
                'significant_gene_idc': significant_gene_idc}
    end = time.time()
    log(f"\nMarginal took {end-start:.2f} seconds", logger)
    return result


def val_marginal(cfg, model_name, model_result, target_gene_idx,
                 genes, mutants_val, observations, interventions_val, 
                 logger=None):
    log(f"\n\n# Validating {model_name}\n", logger)

    # compute SIE using significant coefficients
    significant_gene_idc = model_result['significant_gene_idc']
    marginal_sie_result, marginal_verify_result, n_sie, n_verify = check_sie_genes(
        significant_gene_idc, target_gene_idx,
        genes, mutants_val, observations, interventions_val, 
        save_dir=None, 
        plot=False,
        logger=logger,
        save_prefix='marginal')
    
    log(f"\n\n{n_verify} out of {len(marginal_sie_result)} can be verified", logger)
    log(f"\n{n_sie} out of {len(marginal_verify_result)} have strong intervention effect\n", logger)
    
    sie_genes = set(genes[significant_gene_idc[marginal_sie_result]])
    verifiable_genes = set(genes[significant_gene_idc[marginal_verify_result]])
    discovered_genes = set(genes[significant_gene_idc])
    
    prediction_summary = None
    # because there could be a lot of genes, we only print their numbers, and only print out the name of SIE genes
    discovery_msg = f"\n{model_name}: No. of Discovered genes: {len(discovered_genes)}, Verified genes: {len(verifiable_genes)}, SIE genes: {sie_genes}"
    
    log(discovery_msg, logger)
    
    discovery_summary = dict(Model_name=[model_name], 
                            Discovered_genes=[discovered_genes], 
                            Verified_genes=[verifiable_genes], 
                            SIE_genes=[sie_genes])
 
                        
    return prediction_summary, discovery_summary
                                

def train_eills(cfg, xs, ys, logger=None):
    from eills import fit_eills
    
    log("\n\n# Running EILLS\n", logger)
    
    p = xs[0].shape[1]
    
    gamma_list = cfg.eills.gamma
    if not isinstance(gamma_list, (list, omegaconf.listconfig.ListConfig)):
        # assert it is a float or int
        assert isinstance(gamma_list, (float, int)), f"gamma_list={gamma_list} should be a list or a float/int, but got {type(gamma_list)}"
        gamma_list = [gamma_list]
    
    results = {}
    
    for gamma in gamma_list:
        start = time.time()
        full_coeff, discovered_idc = fit_eills(xs, ys, true_para=None, show_log=False, include_intercept=cfg.eills.include_intercept, gamma=gamma)
        assert full_coeff.shape == (p+1,), f"full_coeff.shape={full_coeff.shape} p={p}"
        assert p not in discovered_idc, f"p={p} discovered_idc={discovered_idc}" # not including intercept
        
        end = time.time()
        log(f"\nEILLS-gamma{gamma} took {end-start:.2f} seconds", logger)
        
        results[gamma] = {
            'full_coeff': full_coeff,
            'discovered_idc': discovered_idc,
        }
        
        
    return results
    


def val_eills(cfg, model_name, model_result, 
              selected_genes, selected_sie_result, selected_verify_result, 
              interventions_val_selected_x, intervations_val_y,
              logger):
    log(f"\n\n# Validating {model_name}\n", logger)

    model_name_list = []
    discovered_genes_list = []
    verifiable_genes_list = []
    sie_genes_list = []
    val_rmse_list = []
    for gamma, model_result in model_result.items():
        model_name_gamma = model_name + f"-gamma{gamma}"
        log(f"\nValidating {model_name_gamma}\n", logger)
        full_coeff, discovered_idc = model_result['full_coeff'], model_result['discovered_idc']
        
        # make prediction
        coeff = full_coeff[:-1]
        intercept = full_coeff[-1]
        val_rmse = compute_rmse(x=interventions_val_selected_x, y=intervations_val_y, 
                                coeff=coeff, intercept=intercept)
        
        # make discovery
        if len(discovered_idc) == 0:
            # empty discovery
            discovered_genes = verifiable_genes = sie_genes = set()
            discovery_msg = f"\n{model_name_gamma}: No genes discovered"
        else:
            discovered_genes, verifiable_genes, sie_genes = \
                get_discovery(discovered_idc, selected_sie_result, selected_verify_result, selected_genes)
            
            discovery_msg = f"\n{model_name_gamma}: Discovered genes: {discovered_genes}, Verified genes: {verifiable_genes}, SIE genes: {sie_genes}"

        model_name_list.append(model_name_gamma)
        discovered_genes_list.append(discovered_genes)
        verifiable_genes_list.append(verifiable_genes)
        sie_genes_list.append(sie_genes)
        val_rmse_list.append(val_rmse)
            
        log(discovery_msg, logger)
            
    
    discovery_summary = dict(Model_name=model_name_list,
                             Discovered_genes=discovered_genes_list,
                             Verified_genes=verifiable_genes_list,
                             SIE_genes=sie_genes_list)
    
    prediction_summary = dict(method=model_name_list, 
                            val_rmse=val_rmse_list)
            
    return prediction_summary, discovery_summary    
    

# Compute RMSE of a linear model
def compute_rmse(x, y, coeff, intercept=None):
    if isinstance(coeff, torch.Tensor):
        coeff = coeff.numpy()
    if isinstance(intercept, torch.Tensor):
        intercept = intercept.numpy()
    ypred = np.dot(x, coeff)
    if intercept is not None:
        ypred += intercept
    assert ypred.shape == y.shape, f"ypred.shape={ypred.shape} int_val_y.shape={y.shape}"
    rmse = np.sqrt(np.mean((y - ypred)**2))
    return rmse

# TODO: log VI warning
