import numpy as np
from sklearn.linear_model import LassoCV, LinearRegression
import warnings
import time

from toy_ablation_utils import get_posterior_estimate
from bip.train_bip_vi_linear import train
from bip.utils import Logger
import torch
import os

from utils import compute_coeff_coverage, compute_confidence_intervals, compute_set_coverage, \
    evaluate_predicted_idc, compute_significant_idc, evaluate_predicted_idces, _sample_idc, screen, \
        bernoulli_log_prob, find_position_in_top_k_idc, find_sublist_index


def get_oracle_result(xs_pooled, ys_pooled, invariant_idc, full_coeff_true, alpha, log_func=None, logger=None):
    start_time = time.time()
    p = xs_pooled.shape[-1]
    oracle_lm = LinearRegression().fit(xs_pooled[:,invariant_idc], ys_pooled)
    end_time = time.time()
    
    full_coeff_oracle = np.zeros(p+1)
    full_coeff_oracle[invariant_idc] = oracle_lm.coef_
    full_coeff_oracle[-1] = oracle_lm.intercept_
    rmse_oracle = np.linalg.norm(full_coeff_oracle - full_coeff_true) / np.sqrt(p+1)
    conf_intervals_oracle = compute_confidence_intervals(xs_pooled, ys_pooled, invariant_idc, oracle_lm, alpha=alpha/p)
    coeff_coverage_oracle = compute_coeff_coverage(full_coeff_true, conf_intervals_oracle)
    
    predicted_idc_oracle = compute_significant_idc(conf_intervals_oracle, consider_intercept=True)
    coverage_oracle, precision_oracle, recall_oracle, \
        null_discovery_oracle, empty_discovery_oracle, exact_discovery_oracle \
            = compute_set_coverage(predicted_idc_oracle, invariant_idc)

    
    if log_func is not None:
        oracle_result = {
            "method": 'oracle',
            "full_coeff": full_coeff_oracle,
            "conf_intervals": conf_intervals_oracle,
            "predicted_idc": predicted_idc_oracle,
            "rmse": rmse_oracle,
            "coeff_coverage": coeff_coverage_oracle,
            "coverage": coverage_oracle,
            "precision": precision_oracle,
            "recall": recall_oracle,
            "null_discovery": null_discovery_oracle,
            "empty_discovery": empty_discovery_oracle,
            "exact_discovery": exact_discovery_oracle,
            "elapsed_time": end_time - start_time
        }
        log_func(oracle_result)
        
    return None


def get_lm_result(xs_pooled, ys_pooled, full_coeff_true, invariant_idc, alpha, log_func=None, logger=None):
    start_time = time.time()
    n, p = xs_pooled.shape
    assert n > p+1, f"Not enough samples for linear regression, got n = {n} and p = {p}"
    lm = LinearRegression().fit(xs_pooled, ys_pooled)
    end_time = time.time()
    
    full_coeff_lm = np.concatenate([lm.coef_, [lm.intercept_]])
    rmse_lm = np.linalg.norm(full_coeff_lm - full_coeff_true) / np.sqrt(p+1)
    conf_intervals_lm = compute_confidence_intervals(xs_pooled, ys_pooled, np.arange(p), lm, alpha=alpha/p)
    coeff_coverage_lm = compute_coeff_coverage(full_coeff_true, conf_intervals_lm)

    predicted_idc_lm = compute_significant_idc(conf_intervals_lm, consider_intercept=True)
    coverage_lm, precision_lm, recall_lm, null_discovery_lm, empty_discovery_lm, exact_discovery_lm \
        = compute_set_coverage(predicted_idc_lm, invariant_idc) 

    result_dict = {
        "method": 'regression', 
        "full_coeff": full_coeff_lm,
        "conf_intervals": conf_intervals_lm,
        "predicted_idc": predicted_idc_lm,

        "rmse": rmse_lm,
        "coeff_coverage": coeff_coverage_lm,
        "coverage": coverage_lm,
        "precision": precision_lm,
        "recall": recall_lm,
        "null_discovery": null_discovery_lm,
        "empty_discovery": empty_discovery_lm,
        "exact_discovery": exact_discovery_lm, 
        
        "elapsed_time": end_time - start_time
    }
    
    if log_func is not None:
        log_func(result_dict)
    
    return lm


def get_lasso_result(xs_pooled, ys_pooled, full_coeff_true, invariant_idc, screen_top_k, log_func=None, logger=None):
    start_time = time.time()
    warning_raised_lasso = False
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
            
        lassocv = LassoCV(cv=10, random_state=0, max_iter=5000).fit(xs_pooled, ys_pooled)
        if len(w) > 0:
            warning_message = str(w[-1].message)
            if logger is not None:
                logger.write(f"LassoCV: {warning_message}\n")
            warning_raised_lasso = True
    end_time = time.time()
    
    p = xs_pooled.shape[-1]
    full_coeff_lassocv = np.concatenate([lassocv.coef_, [lassocv.intercept_]])
    rmse_lasso = np.linalg.norm(full_coeff_lassocv - full_coeff_true) / np.sqrt(p+1)
    predicted_idc_lasso = screen(lassocv.coef_, screen_top_k)
    
    conf_intervals_lasso = None
    coeff_coverage_lasso = np.nan
    coverage_lasso, precision_lasso, recall_lasso, \
        null_discovery_lasso, empty_discovery_lasso, exact_discovery_lasso \
            = compute_set_coverage(predicted_idc_lasso, invariant_idc)

    result_dict = {
        "method": 'lasso', 
        "full_coeff": full_coeff_lassocv,
        "conf_intervals": conf_intervals_lasso,
        "predicted_idc": predicted_idc_lasso,
        "rmse": rmse_lasso,
        "coeff_coverage": coeff_coverage_lasso,
        "coverage": coverage_lasso,
        "precision": precision_lasso,
        "recall": recall_lasso,
        "null_discovery": null_discovery_lasso,
        "empty_discovery": empty_discovery_lasso,
        "exact_discovery": exact_discovery_lasso,
        
        "elapsed_time": end_time - start_time
    }
    
    if log_func is not None:
        log_func(result_dict)
    return lassocv, warning_raised_lasso


def get_eills_result(xs, ys, screen_model, screen_top_k, full_coeff_true, invariant_idc, log_func=None, logger=None):
    from eills import fit_eills

    start_time = time.time()
    p = xs.shape[-1]
    if screen_model is not None:
        top_k_idc = screen(screen_model.coef_, screen_top_k)
    else:
        top_k_idc = np.arange(p)

    xs_eills = xs[...,top_k_idc]
    ys_eills = ys
    
    _full_coeff_eills, _predicted_idc_eills = fit_eills(xs_eills, ys_eills)
    end_time = time.time()
    
    full_coeff_eills = np.zeros(p+1)
    if len(_predicted_idc_eills) == 0:
        predicted_idc_eills = np.array([])
    else:
        predicted_idc_eills = top_k_idc[_predicted_idc_eills]
        full_coeff_eills[top_k_idc] = _full_coeff_eills[:-1].copy()
    full_coeff_eills[-1] = _full_coeff_eills[-1].copy()
    
    conf_intervals_eills = None
    rmse_eills = np.linalg.norm(full_coeff_eills - full_coeff_true) / np.sqrt(p+1)
    coeff_coverage_eills = np.nan
    coverage_eills, precision_eills, recall_eills, \
        null_discovery_eills, empty_discovery_eills, exact_discovery_eills \
            = compute_set_coverage(predicted_idc_eills, invariant_idc)
    
    result_dict = {
        "method": 'eills', 
        "full_coeff": full_coeff_eills,
        "conf_intervals": conf_intervals_eills, 
        "predicted_idc": predicted_idc_eills,

        "rmse": rmse_eills,
        "coeff_coverage": coeff_coverage_eills,
        "coverage": coverage_eills,
        "precision": precision_eills,
        "recall": recall_eills,
        "null_discovery": null_discovery_eills,
        "empty_discovery": empty_discovery_eills,
        "exact_discovery": exact_discovery_eills, 
        
        "elapsed_time": end_time - start_time
    }
    
    if log_func is not None:
        log_func(result_dict)
    return None


def get_hidden_icp_result(screen_model, screen_top_k, 
                          E, n, xs_pooled, ys_pooled, full_coeff_true, invariant_idc, alpha, 
                          log_func=None, logger=None):
    from causal_dantzig import fit_hiddenICP

    start_time = time.time()
    p = xs_pooled.shape[-1]
    assert xs_pooled.shape[0] == E*n, f"xs_pooled should have shape (E*n, p), but got xs_pooled.shape={xs_pooled.shape}, E={E}, n={n}"
    if screen_model is None:
        top_k_idc = np.arange(p)
    else:
        top_k_idc = screen(screen_model.coef_, screen_top_k)
    
    def prepare_hidden_icp_data(xs_pooled, top_k_idx):
        assert xs_pooled.ndim == 2, f"xs_pooled should be 2D, but got xs_pooled.shape={xs_pooled.shape}"
        xs_selected = xs_pooled[...,top_k_idx]
        env_indices = np.repeat(np.arange(E), n)
        return xs_selected, env_indices
    
    xs_hiddenICP, env_indices_hiddenICP = prepare_hidden_icp_data(xs_pooled, top_k_idc)
    try:
        hidden_icp_result = fit_hiddenICP(xs_hiddenICP, ys_pooled, env_indices_hiddenICP, alpha=alpha, mode="asymptotic", intercept=True)
    except Exception as e:
        logger.write(f"\nErrorr encountered in HiddenICP: {e}\n")
        return "error"
    end_time = time.time()
    
    _coeff_hidden_icp = hidden_icp_result["betahat"]
    full_coeff_hidden_icp = np.zeros(p+1)
    full_coeff_hidden_icp[top_k_idc] = _coeff_hidden_icp[:-1]
    full_coeff_hidden_icp[-1] = _coeff_hidden_icp[-1]
    rmse_hidden_icp = np.linalg.norm(full_coeff_hidden_icp - full_coeff_true) / np.sqrt(p+1)
            
    conf_intervals_hidden_icp = np.zeros((2, p+1))
    conf_intervals_hidden_icp[:,top_k_idc] = hidden_icp_result["ConfInt"][:,:-1]
    conf_intervals_hidden_icp[:,-1] = hidden_icp_result["ConfInt"][:,-1]
    coeff_coverage_hidden_icp = compute_coeff_coverage(full_coeff_true, conf_intervals_hidden_icp)
    
    _significant_idc_including_intercept_hidden_icp = np.where(hidden_icp_result['pvalues']<alpha)[0]
    if len(_significant_idc_including_intercept_hidden_icp) == 0:
        predicted_idc_hidden_icp = None
    else:
        _p = len(_coeff_hidden_icp) - 1
        _significant_idc_excluding_intercept_hidden_icp = _significant_idc_including_intercept_hidden_icp[_significant_idc_including_intercept_hidden_icp < _p]
        if len(_significant_idc_excluding_intercept_hidden_icp) == 0:
            predicted_idc_hidden_icp = np.array([])
        else:
            predicted_idc_hidden_icp = top_k_idc[_significant_idc_excluding_intercept_hidden_icp]
    
    coverage_hidden_icp, precision_hidden_icp, recall_hidden_icp, \
        null_discovery_hidden_icp, empty_discovery_hidden_icp, exact_discovery_hidden_icp \
            = compute_set_coverage(predicted_idc_hidden_icp, invariant_idc)
    
    if screen_model is None:
        method_name = 'hidden-icp-ns'
    else:
        method_name = 'hidden-icp'
    result_dict = {
        "method": method_name,
        "full_coeff": full_coeff_hidden_icp,
        "conf_intervals": conf_intervals_hidden_icp,
        "predicted_idc": predicted_idc_hidden_icp,

        "rmse": rmse_hidden_icp,
        "coeff_coverage": coeff_coverage_hidden_icp,
        "coverage": coverage_hidden_icp,
        "precision": precision_hidden_icp,
        "recall": recall_hidden_icp,
        "null_discovery": null_discovery_hidden_icp,
        "empty_discovery": empty_discovery_hidden_icp,
        "exact_discovery": exact_discovery_hidden_icp,
        
        "elapsed_time": end_time - start_time
    }
    
    if log_func is not None:
        log_func(result_dict)
    return None


def get_icp_result(screen_model, screen_top_k, xs, ys, full_coeff_true, invariant_idc, alpha, log_func=None, logger=None):
    from causalicp import icp

    start_time = time.time()
    p = xs[0].shape[-1]

    def prepare_icp_data(xs, ys, top_k_idc):
        data = np.concatenate([xs[..., top_k_idc], ys[..., None]], axis=-1)
        feature_dim = data.shape[-1] - 1
        return data, feature_dim

    if screen_model is not None:
        top_k_idc = screen(screen_model.coef_, screen_top_k)
    else:
        top_k_idc = np.arange(p)
    data_icp, feature_dim = prepare_icp_data(xs, ys, top_k_idc)
    
    icp_result = icp.fit(data_icp, feature_dim, alpha=alpha)
    end_time = time.time()
         
    if icp_result.estimate is None:
        full_coeff_icp = None
        conf_intervals_icp = None
        icp_rmse = np.nan
        coeff_coverage_icp = 0
        predicted_idc_icp = None
        
    else:
        full_coeff_icp = np.zeros(p+1)
        full_coeff_icp[top_k_idc] = icp_result.conf_intervals[:,:-1].mean(axis=0)
        full_coeff_icp[-1] = icp_result.intercept_conf_intervals.mean()
        
        icp_rmse = np.linalg.norm(full_coeff_icp - full_coeff_true) / np.sqrt(p+1)
        
        conf_intervals_icp = np.zeros((2, p+1))
        conf_intervals_icp[:,top_k_idc] = icp_result.conf_intervals[:,:-1]
        conf_intervals_icp[:,-1] = icp_result.intercept_conf_intervals

        coeff_coverage_icp = compute_coeff_coverage(full_coeff_true, conf_intervals_icp)

        predicted_idc_icp = np.array(list(icp_result.estimate))
        if len(predicted_idc_icp) > 0:
            predicted_idc_icp = top_k_idc[predicted_idc_icp]
        else:
            predicted_idc_icp = np.array([])

    coverage_icp, precision_icp, recall_icp, \
        null_discovery_icp, empty_discovery_icp, exact_discovery_icp \
            = compute_set_coverage(predicted_idc_icp, invariant_idc)

    result_dict = {
        "method": 'icp', 
        "full_coeff": full_coeff_icp,
        "conf_intervals": conf_intervals_icp,
        "predicted_idc": predicted_idc_icp,

        "rmse": icp_rmse,
        "coeff_coverage": coeff_coverage_icp,
        "coverage": coverage_icp,
        "precision": precision_icp,
        "recall": recall_icp,
        "null_discovery": null_discovery_icp,
        "empty_discovery": empty_discovery_icp,
        "exact_discovery": exact_discovery_icp, 
        
        "elapsed_time": end_time - start_time
    }
    
    if log_func is not None:
        log_func(result_dict)
    return None


def get_bip_exact_result(screen_model, screen_top_k, xs, ys, xs_pooled, ys_pooled, full_coeff_true, invariant_idc, alpha, M, 
                  log_func, logger):
    "running exact BIP inference, which is exhaustive search over all possible subsets of the covariates"
    start_time = time.time()
    p = xs.shape[-1]
    if screen_model is None:
        top_k_idc = np.arange(p)
    else:
        top_k_idc = screen(screen_model.coef_, screen_top_k)
        
    zs, posterior, log_joint_unnormalized = get_posterior_estimate(xs[...,top_k_idc], ys)
    end_time = time.time()

    # evaluate the posterior value at the true z
    true_z = full_coeff_true[:-1] != 0
    true_z_idc = np.where(true_z)[0]
    true_z_positions_in_top_k_idc = find_position_in_top_k_idc(true_z_idc, top_k_idc)
    if true_z_positions_in_top_k_idc is None:
        posterior_at_true_z = np.nan
    else:
        true_z_index_in_zs = find_sublist_index(zs, true_z_positions_in_top_k_idc)
        assert true_z_index_in_zs != -1, f"true_z_idc = {true_z_idc} not found in zs"
        posterior_at_true_z = posterior[true_z_index_in_zs]
        # sanity check
        true_z_idc_recovered = set([top_k_idc[i] for i in zs[true_z_index_in_zs]])
        assert true_z_idc_recovered == set(true_z_idc), f"true_z_idc = {true_z_idc} not recovered, got true_z_idc_recovered = {true_z_idc_recovered}"

    # evaluate posterior mode
    z_mode_idx = posterior.argmax()
    z_mode_bip_exact = zs[z_mode_idx] # indices
    posterior_at_z_mode = posterior[z_mode_idx]
    z_mode = top_k_idc[z_mode_bip_exact] # mapped to the original index

    full_coeff_bip_exact, conf_intervals_bip_exact, predicted_idc_bip_exact, \
        rmse_bip_exact, coeff_coverage_bip_exact, \
            coverage_bip_exact, precision_bip_exact, recall_bip_exact, \
                null_discovery_bip_exact, empty_discovery_bip_exact, exact_discovery_bip_exact \
                    = evaluate_predicted_idc(\
                        invariant_idc, full_coeff_true, z_mode, xs_pooled, ys_pooled, \
                            alpha, return_confident_predicted_idc=False)
    if log_func is not None:
        bip_exact_mode_result = {
            "method": 'bip-exact-mode',
            "full_coeff": full_coeff_bip_exact,
            "conf_intervals": conf_intervals_bip_exact,
            "predicted_idc": predicted_idc_bip_exact,

            "rmse": rmse_bip_exact,
            "coeff_coverage": coeff_coverage_bip_exact,
            "coverage": coverage_bip_exact,
            "precision": precision_bip_exact,
            "recall": recall_bip_exact,
            "null_discovery": null_discovery_bip_exact,
            "empty_discovery": empty_discovery_bip_exact,
            "exact_discovery": exact_discovery_bip_exact,
            
            "posterior_at_true_z": posterior_at_true_z, 
            "posterior_at_z_mode": posterior_at_z_mode,
            
            "elapsed_time": end_time - start_time
            
        }
        log_func(bip_exact_mode_result)
    
    # evaluate posterior samples
    zs_samples = np.random.choice(np.arange(len(posterior)), size=M, p=posterior, replace=True)
    zs_samples = [top_k_idc[zs[_i]] for _i in zs_samples]
    full_coeff_list_bip_exact_samples, conf_intervals_list_bip_exact_samples, \
        rmse_bip_exact_mean, coeff_coverage_bip_exact_mean, \
        coverage_bip_exact_mean, precision_bip_exact_mean, recall_bip_exact_mean, \
            null_discovery_bip_exact_mean, empty_discovery_bip_exact_mean, exact_discovery_bip_exact_mean \
                = evaluate_predicted_idces(
                    zs_samples, invariant_idc, 
                    full_coeff_true, xs_pooled, ys_pooled, alpha=alpha)
    
    if log_func is not None:
        bip_exact_mean_result = {
            "method": 'bip-exact-mean',
            "full_coeff": full_coeff_list_bip_exact_samples,
            "conf_intervals": conf_intervals_list_bip_exact_samples,
            "predicted_idc": None,

            "rmse": rmse_bip_exact_mean,
            "coeff_coverage": coeff_coverage_bip_exact_mean,
            "coverage": coverage_bip_exact_mean,
            "precision": precision_bip_exact_mean,
            "recall": recall_bip_exact_mean,
            "null_discovery": null_discovery_bip_exact_mean,
            "empty_discovery": empty_discovery_bip_exact_mean,
            "exact_discovery": exact_discovery_bip_exact_mean, 
            
            "posterior_at_true_z": posterior_at_true_z,
            "posterior_at_z_mode": posterior_at_z_mode,
            
            "elapsed_time": end_time - start_time
        }
        log_func(bip_exact_mean_result)
        
    return None


def get_vi_result(vi_cfg, xs, ys, xs_pooled, ys_pooled, full_coeff_true, invariant_idc, alpha, M, 
                  init_sigma_uninformative, init_sigma_informative, _init_model,
                  log_func=None, logger=None):
    xs_tensor = torch.tensor(xs, dtype=torch.float32)
    ys_tensor = torch.tensor(ys, dtype=torch.float32)
    p = xs.shape[-1]
    data = {"xs": xs_tensor, 
            "ys": ys_tensor}

    start_time = time.time()

    _vi_best_elbo_list = []
    _vi_sigma_list = []
    for init_sigma, init_type in zip([init_sigma_uninformative, init_sigma_informative], 
                                        ['uninformative', f'informative_{_init_model}']):
        logger_vi = Logger(fpath=os.path.join(vi_cfg.save_dir, f"log_{init_type}.txt"))    
        logger_vi.write(f"\nmax_p={vi_cfg.loss.max_p}")
        logger_vi.write(f"\ninit expected p={init_sigma.sum()}")
        logger_vi.write(f"\ntrue p={len(invariant_idc)}")
        logger_vi.write(f"\ntotal p={p}")
        logger_vi.write(f"\nInit sigma type = {init_type}")
        if init_type == 'uninformative':
            logger_vi.write(f"\ninit sigma={init_sigma[0]}")
        else:
            logger_vi.write(f"\ninit sigma min={init_sigma.min()}, max={init_sigma.max()}") 


        result = train(vi_cfg, data, logger_vi, true_coeff=full_coeff_true, init_sigma=init_sigma, return_batch_f_pi_func=True)

        _vi_sigma = result['optimization']['best_sigma'][:-1]
        _vi_best_elbo = result['optimization']['best_elbo']
        _vi_best_elbo_list.append(_vi_best_elbo)
        _vi_sigma_list.append(_vi_sigma)

    _vi_best_elbo_list = np.array(_vi_best_elbo_list)
    _vi_sigma_list = np.array(_vi_sigma_list)
    
    end_time = time.time()
    
    logger.write(f"\n\tVI best loss: {_vi_best_elbo_list}")
    _argmax = np.argmax(_vi_best_elbo_list)
    vi_sigma = _vi_sigma_list[_argmax]
    elbo_optimized = _vi_best_elbo_list[_argmax]
    # Choose the larger ELBO term, ELBO should be <=0 when using analytical KL
    warning_vi_elbo = elbo_optimized > 0
    if warning_vi_elbo:
        logger.write(f"\nWarning: VI elbo optimized = {warning_vi_elbo} > 0\n")
    l0 = vi_sigma.sum()
    warning_vi_l0 = l0 > vi_cfg.loss.max_p
    if warning_vi_l0:
        logger.write(f"\nWarning: VI has l0 = {l0} > max_p = {vi_cfg.loss.max_p}\n")
    
    # vi_sigma shape: (p,)
    z_mode = np.where(vi_sigma > 0.5)[0]
    z_mode_binary = np.zeros(p+1, dtype=bool)
    z_mode_binary[z_mode] = True
    z_mode_binary[-1] = True # always include the intercept
    
    # evaluate the ELBO at the true z
    batch_f_pi_func = result['batch_f_pi_func']
    true_z = full_coeff_true != 0
    _z_to_eval = torch.stack([torch.tensor(true_z, dtype=torch.bool), torch.tensor(z_mode_binary, dtype=torch.bool)], dim=0)
    _eval_result = batch_f_pi_func(_z_to_eval)
    # since KL=0 when the posterior is concentrated on a single z, elbo = - loss
    elbo_at_true_z = -_eval_result['total_loss'][0].detach().cpu().numpy()
    elbo_at_z_mode = -_eval_result['total_loss'][1].detach().cpu().numpy()
    if elbo_at_true_z < elbo_at_z_mode:
        logger.write(f"\nELBO at true z is lower than ELBO at z_mode\n")
    if elbo_at_true_z < elbo_optimized:
        logger.write(f"\nELBO at true z is lower than optimized ELBO\n")
        
    # evaluate the density at the true z
    posterior_at_true_z = np.exp(bernoulli_log_prob(true_z[:-1], vi_sigma))
    posterior_at_z_mode = np.exp(bernoulli_log_prob(z_mode_binary[:-1], vi_sigma))
    
    full_coeff_vi, conf_intervals_vi, predicted_idc_vi, \
            rmse_vi, coeff_coverage_vi, \
                coverage_vi, precision_vi, recall_vi, \
                    null_discovery_vi, empty_discovery_vi, exact_discovery_vi \
                        = evaluate_predicted_idc(\
                            invariant_idc, full_coeff_true, z_mode, xs_pooled, ys_pooled, \
                                alpha, return_confident_predicted_idc=True)

    if log_func is not None:
        vi_mode_result = {
            "method": 'bip-vi-mode',
            "full_coeff": full_coeff_vi,
            "conf_intervals": conf_intervals_vi,
            "predicted_idc": predicted_idc_vi,

            "rmse": rmse_vi,
            "coeff_coverage": coeff_coverage_vi,
            "coverage": coverage_vi,
            "precision": precision_vi,
            "recall": recall_vi,
            "null_discovery": null_discovery_vi,
            "empty_discovery": empty_discovery_vi,
            "exact_discovery": exact_discovery_vi, 
            
            "posterior_at_true_z": posterior_at_true_z,
            "posterior_at_z_mode": posterior_at_z_mode,
            
            "elapsed_time": end_time - start_time
        }
        log_func(vi_mode_result)

    # posterior mean results
    predicted_idces_vi_samples = _sample_idc(vi_sigma, M)
    full_coeff_list_vi_samples, conf_intervals_list_vi_samples, \
        rmse_vi_mean, coeff_coverage_vi_mean, \
            coverage_vi_mean, precision_vi_mean, recall_vi_mean, \
                null_discovery_vi_mean, empty_discovery_vi_mean, exact_discovery_vi_mean \
                    = evaluate_predicted_idces(
                        predicted_idces_vi_samples, 
                        invariant_idc, 
                        full_coeff_true, 
                        xs_pooled, ys_pooled, 
                        alpha=alpha)

    if log_func is not None:
        vi_mean_result = {
            "method": 'bip-vi-mean',
            "full_coeff": full_coeff_list_vi_samples,
            "conf_intervals": conf_intervals_list_vi_samples,
            "predicted_idc": None,

            "rmse": rmse_vi_mean,
            "coeff_coverage": coeff_coverage_vi_mean,
            "coverage": coverage_vi_mean,
            "precision": precision_vi_mean,
            "recall": recall_vi_mean,
            "null_discovery": null_discovery_vi_mean,
            "empty_discovery": empty_discovery_vi_mean,
            "exact_discovery": exact_discovery_vi_mean, 
            
            "posterior_at_true_z": posterior_at_true_z, 
            "posterior_at_z_mode": posterior_at_z_mode,
            
            "elapsed_time": end_time - start_time
        }
        log_func(vi_mean_result)
    
    return vi_sigma, elbo_optimized, elbo_at_z_mode, elbo_at_true_z, warning_vi_elbo, warning_vi_l0
