import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from omegaconf import OmegaConf

from bip.utils import Logger

from toy_ablation_utils import ObsDGP, IntDGP, get_heterogeneity, get_zs, get_index_of_true_z
from utils import screen, log_method_pred_rmse
from method_wrapper import get_oracle_result, get_lm_result, get_lasso_result, get_eills_result, get_hidden_icp_result, \
    get_icp_result, get_bip_exact_result, get_vi_result

import os
import time


def log_method_result(logger, method, rmse, coeff_coverage, coverage, precision, recall, null_discovery, empty_discovery, exact_discovery, 
                      posterior_at_true_z=None, posterior_at_z_mode=None, elapsed_time=None):
    if empty_discovery:
        logger.write(f"{method}: empty discovery\n")
    elif null_discovery:
        logger.write(f"{method}: null discovery\n")
    else:
        logger.write(f"{method}: rmse {rmse:.4f}, coeff_coverage {coeff_coverage:.4f},coverage={coverage}, precision={precision:.4f}, recall={recall:.4f}, exact_discovery={exact_discovery}")
        if posterior_at_true_z is not None:
            logger.write(f", posterior_at_true_z={posterior_at_true_z:.4f}")
        if posterior_at_z_mode is not None:
            logger.write(f", posterior_at_z_mode={posterior_at_z_mode:.4f}")
        if elapsed_time is not None:
            logger.write(f", elapsed_time={elapsed_time:.2f}s")
        logger.write("\n")
    logger.flush()
    
    
def set_intervention(e, data_type):
    if data_type == 'lowdim':
        return set_int_lowdim(e)
    elif data_type == 'meddim':
        return set_int_meddim(e)
    elif data_type == 'highdim':
        return set_int_highdim(e)
    else:
        raise ValueError(f"Unknown data_type: {data_type}")


def set_int_lowdim(e):
    _e = np.random.uniform(0, 1)
    return {
                'int_noise_mult_lb': np.random.uniform(0.1, 0.2), 
                'int_noise_mult_diff': np.random.uniform(0.1, 0.5),
                'int_coeff_lb': (_e+0.01)*2, 
                'int_coeff_ub': (_e + 0.5)*2, 
                'int_coeff_change_prob': np.random.uniform(0.1, 0.3),
                'int_intercept_mean': _e, 
                'int_frac': np.random.uniform(0.5, 1.0),
            }

def set_int_meddim(e):
    _e = np.random.uniform(0, 1)
    return {
                'int_noise_mult_lb': np.random.uniform(0.1, 0.2), 
                'int_noise_mult_diff': np.random.uniform(0.1, 0.5),
                #'int_coeff_lb': _e*2,
                #'int_coeff_ub': (_e + 0.5)*2,
                'int_coeff_lb': _e+0.01,
                'int_coeff_ub': (_e+0.01)*1.5,
                'int_coeff_change_prob': np.random.uniform(0.1, 0.3),
                'int_intercept_mean': _e, 
                'int_frac': np.random.uniform(0.5, 1.0),
            }


def set_int_highdim(e):
    _e = np.random.uniform(0, 0.4)
    return {
                'int_noise_mult_lb': np.random.uniform(0.1, 0.2), 
                'int_noise_mult_diff': np.random.uniform(0.1, 0.5),
                'int_coeff_lb': (_e+0.01),
                'int_coeff_ub': (_e+0.01)*1.5,
                'int_coeff_change_prob': np.random.uniform(0.1, 0.3),
                'int_intercept_mean': _e, 
                'int_frac': np.random.uniform(0.5, 1.0),
            }


def main(E, n, p, act_prob, int_frac,
         dgp_seed, data_seed, 
         data_type, 
         output_dir_name, 
         save_plot_results=True,
         only_vi=False,
         ):
    time_begin = time.time()

    output_dir = f"./output-synthetic-comparison/{output_dir_name}_{data_type}"
    vi_wandb_name = output_dir.split("/")[-1]
    if int_frac is not None:
        int_frac_str = f"_intfrac{int_frac:.2f}"
    else:
        int_frac_str = ""
    output_dir = os.path.join(output_dir, f"E{E}_n{n}_p{p}_actprob{act_prob:.2f}{int_frac_str}_dgpseed{dgp_seed}_dataseed{data_seed}")
    vi_wandb_run_name = output_dir.split("/")[-1]

    os.makedirs(output_dir, exist_ok=True)

    logger = Logger(fpath=os.path.join(output_dir, "log.txt"))    
    logger.write(f"Save to dir: {output_dir}\n")
    
    logger.write(f"E={E}, n={n}, p={p}, act_prob={act_prob}\n")

    warning_raised_data = False
    warning_raised_lasso = False
    error_hidden_icp = None
    error_hidden_icp_no_screen = None
    # for VI only
    warning_vi_elbo = None
    warning_vi_l0 = None
    elbo_optimized = None
    elbo_at_z_mode = None
    elbo_at_true_z = None
    vi_sigma = None
    ################
    # Step 0. Spec #
    ################
    
    fit_models = True
    if fit_models:
        if only_vi:
            run_oracle = run_eills = run_hiddenICP = run_icp = run_bip = False
            run_lm = True
            run_lassocv = True
            run_bip_vi = True
            run_hiddenICP_no_screen = False
        else:
            run_oracle = True
            run_lm = True
            run_lassocv = True
            run_eills = True
            run_hiddenICP = True
            run_icp = True
            run_bip = True # screen + analytical
            run_bip_vi = True # variational inference
            run_hiddenICP_no_screen = True
    else:
        run_lm = False
        run_lassocv = False
        run_eills = False
        run_icp = False
        run_bip = False
        run_bip_vi = False

    screen_top_k = 10
    need_screen = p>10
    alpha = 0.05
    M = 20 # number of posterior samples

    # log results
    method_list = []
    rmse_list = []
    coeff_coverage_list = []  # considers coeff + intercept
    coverage_list = [] # considers only the coeff invariant set, same for the following
    precision_list = []
    recall_list = []
    null_discovery_list = []
    empty_discovery_list = []
    exact_discovery_list = []
    posterior_at_true_z_list = []
    posterior_at_z_mode_list = []

    # for plotting
    coeff_list = []
    conf_interval_list = [] # conf_intervals for coefficients
    predicted_idc_list = []
    
    # timing
    time_list = []
    
    def update_result_list(method, full_coeff, conf_intervals, predicted_idc, 
                           rmse, coeff_coverage, coverage, precision, recall,
                           null_discovery, empty_discovery, exact_discovery, elapsed_time, 
                           posterior_at_true_z=None,
                           posterior_at_z_mode=None,
                           logger=None):
        method_list.append(method)
        rmse_list.append(rmse)
        coeff_coverage_list.append(coeff_coverage)
        coverage_list.append(coverage)
        precision_list.append(precision)
        recall_list.append(recall)
        null_discovery_list.append(null_discovery)
        empty_discovery_list.append(empty_discovery)
        exact_discovery_list.append(exact_discovery)
        coeff_list.append(full_coeff)
        conf_interval_list.append(conf_intervals)
        predicted_idc_list.append(predicted_idc)
        
        posterior_at_true_z_list.append(posterior_at_true_z)
        posterior_at_z_mode_list.append(posterior_at_z_mode)
        
        time_list.append(elapsed_time)
        
        if logger is not None:
            log_method_result(logger, method, rmse, coeff_coverage, coverage, precision, recall, 
                              null_discovery, empty_discovery, exact_discovery, posterior_at_true_z, posterior_at_z_mode, elapsed_time)

    def log_func(result_dict):
        update_result_list(**result_dict, logger=logger)
    
    logger.flush()

    ###############
    # Step 1. DGP #
    ###############
    
    if data_type == 'lowdim':
        cfg = OmegaConf.load('./conf/data_synthetic_lowdim.yaml')
    elif data_type == 'meddim':
        cfg = OmegaConf.load('./conf/data_synthetic_meddim.yaml')
    elif data_type == 'highdim':
        cfg = OmegaConf.load('./conf/data_synthetic_highdim.yaml')
    else:
        raise ValueError(f"Unknown data_type: {data_type}")

    cfg.n = n
    cfg.p = p
    cfg.act_prob = act_prob
    cfg.E = E
    obs_dgp = ObsDGP(cfg, seed=dgp_seed)
    dgp_list = [obs_dgp]
    for e in range(1, E):
        
        np.random.seed(dgp_seed+10*e)
        cfg[f"intervention_{e}"] = set_intervention(e, data_type)

        if int_frac is not None:
            cfg[f'intervention_{e}']['int_frac'] = int_frac
        cfg[f"intervention_{e}"]['type'] = 'training'
        
        int_dgp = IntDGP(cfg, seed=dgp_seed+10*e, obs_dgp=obs_dgp, e=e)
        dgp_list.append(int_dgp)
    
        # save cfg
        OmegaConf.save(cfg, os.path.join(output_dir, "data_cfg.yaml"))
        
        true_coeff = np.zeros(p)
        true_coeff[obs_dgp.invariant_sets] = obs_dgp.coeffs_list[obs_dgp.target_index]
        true_intercept = obs_dgp.intercept_list[obs_dgp.target_index]
        full_coeff_true = np.concatenate([true_coeff, [true_intercept]])
        invariant_idc = obs_dgp.invariant_sets
        assert len(invariant_idc) > 0, "No invariant features"
        
        # calcualte heterogeneity when p<=10
        if cfg.p <= 10:
            zs = get_zs(cfg.p)
            index_of_true_z = get_index_of_true_z(zs, obs_dgp.order)
            heterogeneity = get_heterogeneity(dgp_list, zs, cfg.p, index_of_true_z)
        else:
            heterogeneity = None
        
        np.random.seed(data_seed)
        xs = []
        ys = []
        for dgp in dgp_list:
            xe, ye = dgp.draw(n)
            xs.append(xe)
            ys.append(ye)

    xs = np.stack(xs, axis=0)  # (E, n, p)
    ys = np.stack(ys, axis=0)  # (E, p)

    xs_pooled = xs.reshape(-1, p)
    ys_pooled = ys.reshape(-1)

    # Sanity check the max value of the features
    logger.write("\nChecking data abs maximum values")
    xs_abs_max = np.abs(xs).max(axis=-1).max(axis=-1)
    ys_abs_max = np.abs(ys).max(axis=-1)
    logger.write(f"\n\txs_abs_max={xs_abs_max}")
    logger.write(f"\n\tys_abs_max={ys_abs_max}")
    if xs_abs_max.max() > 1000:
        logger.write(f"\nWARNING: xs_abs_max.max(): {xs_abs_max.max()}\n")
        warning_raised_data = True
    if ys_abs_max.max() > 1000:
        logger.write(f"ys_abs_max.max(): {ys_abs_max.max()}\n")
        warning_raised_data = True
    variation_xs = np.sqrt(xs_abs_max.var())/xs_abs_max.mean()
    variation_ys = np.sqrt(ys_abs_max.var())/ys_abs_max.mean()
    if variation_xs > 1:
        logger.write(f"Warning: variation of xs_abs_max is too high: {variation_xs}\n")
        warning_raised_data = True
    if variation_ys > 1:
        logger.write(f"Warning: variation of ys_abs_max is too high: {variation_ys}\n")
        warning_raised_data = True
    logger.write("\n")

    logger.write(f"\nInvariant idc = {invariant_idc}")
    logger.write(f"\nInvariant coeff = {full_coeff_true[invariant_idc]}")
    logger.write(f"\nIntercept = {full_coeff_true[-1]}\n")
    
    logger.flush()
    
    ## Create held-out set
    heldout_n = 1000
    cfg.heldout_n = heldout_n
    # in-dist heldout data, each env sample 1 dataset of size 1,000
    heldout_int_distribution_dict = {}
    for e, dgp in enumerate(dgp_list):
        np.random.seed(10)
        heldout_xs, heldout_ys = dgp.draw(heldout_n)
        heldout_int_distribution_dict[e] = (heldout_xs, heldout_ys)
    
    # heldout 10 envs, each env sample 1 dataset of size 1,000    
    heldout_change_prob = 1.0
    heldout_int_frac_list = [0.2, 0.4, 0.6, 0.8, 1.0]
    heldout_data_dict = {}
    heldout_E = 10  
    cfg.heldout_E = heldout_E
    for heldout_int_frac in heldout_int_frac_list:
        for heldout_e in range(E, E+heldout_E):
            heldout_seed = dgp_seed + 10*heldout_e
            np.random.seed(heldout_seed)
            cfg[f"intervention_{heldout_e}"] = set_intervention(e, data_type)
            cfg[f'intervention_{heldout_e}']['int_frac'] = heldout_int_frac
            cfg[f'intervention_{heldout_e}']['int_coeff_change_prob'] = heldout_change_prob
            cfg[f'intervention_{heldout_e}']['type'] = 'heldout'
            heldout_int_dgp = IntDGP(cfg, seed=heldout_seed, obs_dgp=obs_dgp, e=heldout_e)
            heldout_xs, heldout_ys = heldout_int_dgp.draw(heldout_n)
            heldout_data_dict[(heldout_int_frac, heldout_e)] = (heldout_xs, heldout_ys)


    #####################
    # Step 2. Fit modes #
    #####################
    if run_oracle and xs_pooled.shape[0] <= len(invariant_idc) + 1:
        run_oracle = False
        logger.write(f"Warning: N_total={xs_pooled.shape[0]} <= len(invariant_idc) + 1={len(invariant_idc)+1}\n Skipping oracle model\n")
    
    if run_oracle: 
        get_oracle_result(xs_pooled, ys_pooled, invariant_idc, full_coeff_true, alpha, log_func=log_func, logger=logger)
    
    if run_lm and xs_pooled.shape[0] <= p+1:
        run_lm = False
        logger.write(f"Warning: N_total={xs_pooled.shape[0]} <= p+1={p+1}\n Skipping linear regression model\n")
    
    if run_lm:
        lm = get_lm_result(xs_pooled, ys_pooled, full_coeff_true, invariant_idc, alpha, log_func=log_func, logger=logger)
        run_lassocv = False
    else:
        lm = None
    
    if run_lassocv:
        lassocv, warning_raised_lasso = get_lasso_result(xs_pooled, ys_pooled, full_coeff_true, invariant_idc, screen_top_k, log_func=log_func, logger=logger)
    else:
        lassocv = None

    if not need_screen:
        screen_model = None
    else:
        if run_lm:
            screen_model = lm
        else:
            screen_model = lassocv
    
    if run_eills:
        get_eills_result(xs, ys, screen_model, screen_top_k, full_coeff_true, invariant_idc, log_func=log_func, logger=logger)
        
    if run_hiddenICP:
        out = get_hidden_icp_result(screen_model, screen_top_k, 
                              E, n, xs_pooled, ys_pooled, full_coeff_true, invariant_idc, alpha, 
                              log_func=log_func, logger=logger)
        if out == 'error':
            error_hidden_icp = 1
        else:
            error_hidden_icp = 0

    if p> 10 and run_hiddenICP_no_screen:
        out = get_hidden_icp_result(None, screen_top_k,
                              E, n, xs_pooled, ys_pooled, full_coeff_true, invariant_idc, alpha, 
                              log_func=log_func, logger=logger)
        if out == 'error':
            error_hidden_icp_no_screen = 1
        else:
            error_hidden_icp_no_screen = 0
            
    if run_icp:
        get_icp_result(screen_model, screen_top_k, xs, ys, full_coeff_true, invariant_idc, alpha, log_func=log_func, logger=logger)
        
    if run_bip:
        get_bip_exact_result(screen_model, screen_top_k, xs, ys, xs_pooled, ys_pooled, full_coeff_true, invariant_idc, alpha, M, 
                      log_func, logger)
    
    if run_bip_vi:
        # will run two experiments with different initial sigma
        # one is uninformative, setting to a uniform value across dimensions
        # one is informative, setting to a value using results from linear model screening

        vi_cfg = OmegaConf.load('./conf/conf_synthetic.yaml')
        if vi_cfg.use_wandb:
            vi_cfg.wandb_project = vi_wandb_name
            vi_cfg.wandb_run_name = vi_wandb_run_name
        vi_cfg.loss.max_p = int(min(max(min(20, n/2),10), p))
    
        vi_cfg.save_dir = os.path.join(output_dir, "vi")

        if not os.path.exists(vi_cfg.save_dir):
            os.makedirs(vi_cfg.save_dir)

        init_sigma_uninformative = min(vi_cfg.loss.max_p  / p * 0.9, 0.4)
        init_sigma_uninformative = np.ones(p+1) * init_sigma_uninformative           
    
        init_sigma_informative = np.ones(p+1) * 0.1
        if run_lm:
            top_k_idc = screen(lm.coef_, screen_top_k)
            _init_model = 'lm'
        else:
            assert run_lassocv, "Lasso model is not run"
            top_k_idc = screen(lassocv.coef_, screen_top_k)      
            _init_model = 'lasso'      
        init_sigma_informative[top_k_idc] = 0.5
        _ratio = init_sigma_informative.sum() / vi_cfg.loss.max_p
        if _ratio > 0.9:
            init_sigma_informative *= 0.9 / _ratio

        vi_sigma, elbo_optimized, elbo_at_z_mode, elbo_at_true_z, warning_vi_elbo, warning_vi_l0 \
            = get_vi_result(vi_cfg, xs, ys, xs_pooled, ys_pooled, full_coeff_true, invariant_idc, alpha, M, 
                            init_sigma_uninformative, init_sigma_informative, _init_model,
                            log_func=log_func, logger=logger)

        plt.figure(figsize=(min(max(20, p/10), 5), 4))
        plt.plot(vi_sigma, 'o')
        plt.ylim([-0.05,1.05])
        plt.title("VI sigma")
        plt.savefig(os.path.join(output_dir, "vi_sigma.png"))
        plt.close()
    

    ###################
    # Step 3. Summary #
    ###################
    
    # Define general method_order
    method_order = ['oracle', 'regression', 'lasso', 'eills', 'hidden-icp', 'hidden-icp-ns', 'icp', 'bip-exact-mode', 'bip-exact-mean', 'bip-vi-mode', 'bip-vi-mean']
    _unique_methods = method_list
    method_order = [_method for _method in method_order if _method in _unique_methods]

    # Heldout env prediction
    df_heldout_pred_rmse = log_method_pred_rmse(method_list, coeff_list, heldout_data_dict, heldout_env=True, reduce=True)
    df_heldout_pred_rmse.to_csv(os.path.join(output_dir, "heldout_pred_rmse.csv"), index=False)
    
    g = sns.FacetGrid(df_heldout_pred_rmse, col='method', col_order=method_order, sharey=False)
    g.map_dataframe(sns.lineplot, x='int_frac', y='pred_rmse', marker='o')
    g.fig.suptitle("Heldout env pred. RMSE", fontsize=20)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "heldout_pred_rmse.png"), bbox_inches='tight')
    plt.close()

    # Heldout in-distribution prediction
    df_heldout_ind_pred_rmse = log_method_pred_rmse(method_list, coeff_list, heldout_int_distribution_dict, heldout_env=False, reduce=True)
    df_heldout_ind_pred_rmse.to_csv(os.path.join(output_dir, "heldout_ind_pred_rmse.csv"), index=False)
    sns.barplot(data=df_heldout_ind_pred_rmse, x='method', y='pred_rmse', order=method_order)
    plt.xticks(rotation=45)
    plt.xlabel("")
    plt.title("Heldout in-dist. pred. RMSE", fontsize=20)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "heldout_ind_pred_rmse.png"), bbox_inches='tight')
    plt.close()


    def plot_non_zero(ax, coeff, **kwargs):
        if coeff is None:
            return
        non_zero_idx = coeff!=0
        ax.plot(np.arange(coeff.shape[0])[non_zero_idx], coeff[non_zero_idx], linestyle='None', **kwargs)

    # Plot all methods' coefficients in one figure
    marker, color = 'o', 'C0'
    def plot_single_result(ax, method, coeff, conf_intervals, predicted_idc):
        ax.axhline(0, color='grey', linestyle='--')
        plot_non_zero(ax, coeff, marker=marker, label=method, color=color, markersize=2)
        # plot confidence intervals
        if conf_intervals is not None and method not in ['bip-exact-mode', 'bip-vi-mode']:
            ax.fill_between(np.arange(p+1), conf_intervals[0], conf_intervals[1], color=color, alpha=0.2)
        if predicted_idc is not None and len(predicted_idc) > 0:
            predicted_idc = np.concatenate([predicted_idc, [p]])
            ax.plot(predicted_idc, coeff[predicted_idc], linestyle='None', 
                    marker='o', color=color, label=f"predicted set", alpha=0.2, markersize=10)
            
        plot_non_zero(ax, full_coeff_true, marker='x', label='true', color='red', markersize=5)
        ax.set_title(f"{method}", fontsize=15)
        
    def plot_sample_result(ax, method, full_coeff_list, conf_intervals_list):
        ax.axhline(0, color='grey', linestyle='--')
        for _i, (coeff, conf_intervals) in enumerate(zip(full_coeff_list, conf_intervals_list)):
            if _i == 0:
                plot_non_zero(ax, coeff, marker=marker, label=method, color=color, markersize=2, alpha=0.2)
            else:
                #not tagging label
                plot_non_zero(ax, coeff, marker=marker, color=color, markersize=2, alpha=0.2)
            if conf_intervals is not None and "-mean" not in method:
                ax.fill_between(np.arange(p+1), conf_intervals[0], conf_intervals[1], color=color, alpha=0.1)
                
        plot_non_zero(ax, full_coeff_true, marker='x', label='true', color='red', markersize=5)
        if '-mean' in method:
            method = method[:-len('-mean')]
        ax.set_title(f"{method} {M} samples", fontsize=15)
    
    # For each method, plot its coefficients and confidence intervals
    fig, axes = plt.subplots(1, len(method_list), figsize=(3*len(method_list), 3))
    for method, coeff, conf_intervals, predicted_idc in zip(
        method_list, coeff_list, conf_interval_list, predicted_idc_list):
        _method_id = method_order.index(method)
        ax = axes[_method_id]
        if '-mean' in method:
            assert method.endswith('-mean'), method
            plot_sample_result(ax, method, coeff, conf_intervals)
        else:
            plot_single_result(ax, method, coeff, conf_intervals, predicted_idc)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "coefficients.png"))
    plt.close()
       
    if save_plot_results:
        # Save the results
        coeff_dict = {method: coeff for method, coeff in zip(method_list, coeff_list)}
        conf_interval_dict = {method: conf_intervals for method, conf_intervals in zip(method_list, conf_interval_list)}
        predicted_idc_dict = {method: predicted_idc for method, predicted_idc in zip(method_list, predicted_idc_list)}
        plot_dict = {'coeff': coeff_dict, 'conf_interval': conf_interval_dict, 'predicted_idc': predicted_idc_dict}
        if vi_sigma is not None:
            plot_dict['vi_sigma'] = vi_sigma
        np.savez(os.path.join(output_dir, "plot_results.npz"), **plot_dict, full_coeff_true=full_coeff_true)

    
    # log rmse and coeff_coverage to pandas dataframe

    time_end = time.time()
    logger.write(f"\nTotal time elapsed: {time_end - time_begin:.2f}s\n")
    logger.flush()
    logger.close()
    df = pd.DataFrame({"E": E,
                        "n": n,
                        "p": p,
                        "act_prob": act_prob,
                        "int_frac": int_frac,
                        "dgp_seed": dgp_seed,
                        "data_seed": data_seed,
                       "method": method_list,
                       "rmse": rmse_list,
                       "coeff_coverage": coeff_coverage_list,
                       "coverage": coverage_list,
                       "precision": precision_list,
                       "recall": recall_list,
                       "null_discovery": null_discovery_list,
                       "empty_discovery": empty_discovery_list,
                       "exact_discovery": exact_discovery_list,
                       "posterior_at_true_z": posterior_at_true_z_list,
                       
                       "warning_data": warning_raised_data,
                       "warning_lasso": warning_raised_lasso, 
                       "warning_vi_elbo": warning_vi_elbo,
                       "warning_vi_l0": warning_vi_l0,
                       "elbo_optimized": elbo_optimized,
                       "elbo_at_z_mode": elbo_at_z_mode,
                       "elbo_at_true_z": elbo_at_true_z,
                       
                       "error_hidden_icp": error_hidden_icp,
                       "error_hidden_icp_no_screen": error_hidden_icp_no_screen,
                       
                       "elapsed_time": time_list})
    if heterogeneity is not None:
        df['heterogeneity'] = heterogeneity
    df.to_csv(os.path.join(output_dir, "result.csv"), index=False)    

    
    
if __name__ == "__main__":
    # vary E, n, p, k(avg degree)
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--test', action='store_true', default=False)
    parser.add_argument('--lowdim', action='store_true', default=False)
    parser.add_argument('--meddim', action='store_true', default=False)
    parser.add_argument('--highdim', action='store_true', default=False)
    parser.add_argument('--output_dir_name', type=str, default=None)
    parser.add_argument('--save_plot_results', action='store_true', default=False)
    parser.add_argument('--only_vi', action='store_true', default=False)
    
    parser.add_argument('--n_list', type=int, nargs='+', default=[200])
    parser.add_argument('--act_prob_list', type=float, nargs='+', default=None)
    parser.add_argument('--int_frac_list', type=float, nargs='+', default=None)
    parser.add_argument('--E_list', type=int, nargs='+', default=[2, 5, 10])  # example --E_list 2 5 10
    parser.add_argument('--dgp_seed_list', type=int, nargs='+', default=[10]) # e.g. --dgp_seed_list 10 20 30
    parser.add_argument('--data_seed_list', type=int, nargs='+', default=[10])
    parser.add_argument('--n_dgp_seed', type=int, default=None)
    parser.add_argument('--n_data_seed', type=int, default=None)
    

    args = parser.parse_args()
    
    output_dir_name = args.output_dir_name
    def _get_date_str():
        from datetime import date
        today = date.today()
        return today.strftime("%m%d")
    
    dim_map = {'lowdim': 10, 'meddim': 60, 'highdim': 450}
    default_act_prob_list_map = {'lowdim': [0.6, 0.7, 0.8, 0.9],
                                 'meddim': [0.1, 0.2, 0.3, 0.4],
                                 'highdim': [0.05, 0.1, 0.15, 0.2]}

    if args.test:
        data_type = 'highdim' #'lowdim' #'highdim'

        today = _get_date_str()
        p = dim_map[data_type]
        
        if data_type == 'lowdim':
            act_prob = 0.8
        elif data_type == 'meddim':
            act_prob = 0.2
        elif data_type == 'highdim':
            act_prob = 0.1
            
        E = 5
        n = 200
        dgp_seed = 20
        data_seed = 20
        
        if output_dir_name is None:
            output_dir_name = f"test-{today}"
        main(E, n, p, act_prob, 
             dgp_seed=dgp_seed, data_seed=data_seed, 
             data_type=data_type,
             output_dir_name=output_dir_name, 
             save_plot_results=args.save_plot_results,
             only_vi=args.only_vi,
             vi_wandb=not args.not_use_wandb)


    else:
        data_type_list = []
        if args.lowdim:
            data_type_list.append('lowdim')
        if args.meddim:
            data_type_list.append('meddim')
        if args.highdim:
            data_type_list.append('highdim')
            
        if len(data_type_list) == 0:
            raise ValueError("At least one of lowdim, meddim, highdim should be True")
            
        if output_dir_name is None:
            output_dir_name = f"sweep-{_get_date_str()}"
        
        n_list = args.n_list
        E_list = args.E_list
        dgp_seed_list = args.dgp_seed_list
        data_seed_list = args.data_seed_list
        if args.n_dgp_seed is not None:
            dgp_seed_list = np.arange(10, 10+args.n_dgp_seed*10, 10)
        if args.n_data_seed is not None:
            data_seed_list = np.arange(10, 10+args.n_data_seed*10, 10)
        int_frac_list = args.int_frac_list
        if int_frac_list is None:
            int_frac_list = [None] 
            

        for data_type in data_type_list:
            p = dim_map[data_type]
            
            if args.act_prob_list is None:
                act_prob_list = default_act_prob_list_map[data_type]
            else:
                act_prob_list = args.act_prob_list
            
            for act_prob in act_prob_list:
                for int_frac in int_frac_list:
                    for E in E_list:
                        for n in n_list:
                            for dgp_seed in dgp_seed_list:
                                for data_seed in data_seed_list:
                                    main(E, n, p, act_prob, int_frac, 
                                            dgp_seed=dgp_seed, data_seed=data_seed, 
                                            data_type=data_type,
                                            output_dir_name=output_dir_name,
                                            save_plot_results=args.save_plot_results,
                                            only_vi=args.only_vi)

