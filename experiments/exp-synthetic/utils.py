from sklearn.linear_model import LinearRegression, LassoCV
import numpy as np
import scipy
import pandas as pd
        

def lassocv_screen(screen_p_max, X_train, y_train, nfolds, alphas, random_state=42):
    assert isinstance(X_train, np.ndarray), type(X_train)
    assert isinstance(y_train, np.ndarray), type(y_train)
    assert screen_p_max <= X_train.shape[1], f"screen_p_max: {screen_p_max}, X_train.shape[1]: {X_train.shape[1]}"    
    
    lasso = LassoCV(cv=nfolds,alphas=alphas,random_state=random_state)
    lasso.fit(X_train, y_train)

    lasso_coef = lasso.coef_
    selected_idc = np.argsort(np.abs(lasso_coef))[::-1][:screen_p_max]
    #non_zero_idc = np.where(lasso_coef != 0)[0]
    
    #screen_p_max = min(screen_p_max, len(non_zero_idc))
    #non_zero_idc_sorted = np.argsort(np.abs(lasso_coef[non_zero_idc]))[::-1][:screen_p_max]
    #selected_idc = non_zero_idc[non_zero_idc_sorted]
    return selected_idc


def compute_coeff_coverage(true_coeff, est_conf_intervals, reduce='mean'):
    # true_coeff: p
    # est_conf_intervals: 2 x p
    if true_coeff.shape == ():
        assert est_conf_intervals.shape == (2,), f"true_coeff.shape: {true_coeff.shape}, est_conf_intervals.shape: {est_conf_intervals.shape}"
    else:
        assert true_coeff.shape[0] == est_conf_intervals.shape[-1], f"true_coeff.shape: {true_coeff.shape}, est_conf_intervals.shape: {est_conf_intervals.shape}"
    result =  np.logical_and(true_coeff >= est_conf_intervals[0], true_coeff <= est_conf_intervals[1])
    if reduce == 'mean':
        result = np.mean(result)
    elif reduce == 'sum':
        result = np.sum(result)
    elif reduce is None:
        result = np.all(result)
    else:
        raise NotImplementedError(f"reduce: {reduce}")
    return result


def compute_confidence_intervals(X, y, selected_idx, model, alpha=0.05):
    """
    Compute the (1-alpha) confidence intervals for the coefficients of a linear regression model.

    Parameters:
    X : array-like, shape (n_samples, n_features)
        Training data.
    y : array-like, shape (n_samples,)
        Target values.
    selected_idx: array-like, shape (n_selected_features,) and it must be non-empty
    model : sklearn.linear_model.LinearRegression
        Fitted linear regression model.
    alpha : float, optional (default=0.05)
        Significance level. The default alpha of 0.05 returns 95% confidence intervals.

    Returns:
    ci : array, shape (n_features + 1, 2)
        Confidence intervals for the coefficients and intercept. The first row corresponds to the intercept.
    """
    # Number of observations and features
    n, p = X.shape

    # Predictions and residuals
    y_pred = model.predict(X[:, selected_idx])
    residuals = y - y_pred

    # Residual sum of squares
    rss = np.sum(residuals**2)

    # Degrees of freedom
    dof = n - len(selected_idx) - 1
    if dof <= 0:
        raise ValueError(f"dof = {dof}, n ={n}, len(selected_idx) = {len(selected_idx)}")

    # Mean squared error
    mse = rss / dof

    # Covariance matrix
    assert len(selected_idx) > 0, f"len(selected_idx): {len(selected_idx)}"
    X_with_intercept = np.concatenate((X[:, selected_idx], np.ones((n, 1))), axis=1)
    cov_matrix = mse * np.linalg.inv(np.dot(X_with_intercept.T, X_with_intercept)+1e-4*np.eye(len(selected_idx)+1))

    # Standard errors of the coefficients
    se = np.sqrt(np.diag(cov_matrix))

    # Critical value from the t-distribution
    t_value = scipy.stats.t.ppf(1 - alpha / 2, dof)

    # Coefficients
    coefs = np.concatenate((model.coef_, [model.intercept_]))

    # Confidence intervals
    ci_lower = coefs - t_value * se
    ci_upper = coefs + t_value * se
    ci = np.vstack((ci_lower, ci_upper))
    
    coeff_ci = np.zeros((2, p+1))
    coeff_ci[:, selected_idx] = ci[:, :-1] 
    coeff_ci[:,-1] = ci[:,-1]

    return coeff_ci


def debiased_lasso_efficient(X, y, lasso, alpha=0.05):
    n, p = X.shape
    non_zero_indices = np.where(lasso.coef_ != 0)[0]
    X_non_zero = X[:, non_zero_indices]
    
    # Compute the inverse of the covariance matrix for non-zero coefficients
    Sigma_hat_inv_non_zero = np.linalg.inv(X_non_zero.T @ X_non_zero / n)
    
    # De-bias only the non-zero coefficients
    debiased_coefs_non_zero = lasso.coef_[non_zero_indices] + \
                              Sigma_hat_inv_non_zero @ X_non_zero.T @ (y - lasso.intercept_ - X @ lasso.coef_) / n
    std_err_non_zero = np.sqrt(np.diag(Sigma_hat_inv_non_zero) * np.var(y - lasso.intercept_ - X @ lasso.coef_))
    
    # Adjusted critical value for Bonferroni correction
    critical_value = scipy.stats.norm.ppf(1 - alpha / (2 * len(non_zero_indices)))
    
    lower_bounds_non_zero = debiased_coefs_non_zero - critical_value * std_err_non_zero
    upper_bounds_non_zero = debiased_coefs_non_zero + critical_value * std_err_non_zero
    
    # Intercept adjustment
    intercept_err = np.sqrt(np.mean((y - lasso.intercept_ - X @ lasso.coef_)**2) / n)
    intercept_lower = lasso.intercept_ - critical_value * intercept_err
    intercept_upper = lasso.intercept_ + critical_value * intercept_err
    
    return (lasso.intercept_, intercept_lower, intercept_upper, 
            non_zero_indices, debiased_coefs_non_zero, lower_bounds_non_zero, upper_bounds_non_zero)


def compute_confidence_intervals_constant(Y, constant, alpha=0.05):
    """
    Compute the (1-alpha) confidence intervals for the constant term in a linear regression model.

    Parameters:
    Y : array-like, shape (n_samples,)
        Target values.
    constant : float
        Constant term in the linear regression model.
    alpha : float, optional (default=0.05)
        Significance level. The default alpha of 0.05 returns 95% confidence intervals.

    Returns:
    ci : array, shape (2,)
        Confidence intervals for the constant term.
    """
    # Number of observations
    n = len(Y)

    # Residual sum of squares
    rss = np.sum((Y - constant)**2)

    # Degrees of freedom
    dof = n - 1

    # Mean squared error
    mse = rss / dof

    # Standard error
    se = np.sqrt(mse)

    # Critical value from the t-distribution
    t_value = scipy.stats.t.ppf(1 - alpha / 2, dof)

    # Confidence intervals
    ci_lower = constant - t_value * se
    ci_upper = constant + t_value * se
    ci = np.array([ci_lower, ci_upper])

    return ci


def compute_set_coverage(predicted_idc, invariant_idc):
    if predicted_idc is None:
        coverage = 0
        precision = np.nan
        recall = 0
        null_discovery = 1
        empty_discovery = 0
    else:
        assert isinstance(predicted_idc, np.ndarray), type(predicted_idc)
        assert isinstance(invariant_idc, np.ndarray), type(predicted_idc)
        assert len(invariant_idc) > 0, len(invariant_idc)

        if len(predicted_idc) == 0:
            coverage = 1
            precision = np.nan
            recall = 0
            null_discovery = 0
            empty_discovery = 1
        else:
            coverage_all = np.isin(predicted_idc, invariant_idc) # (n_predicted, n_invariant)
            coverage_sum = np.sum(coverage_all)
            
            coverage = int(np.all(coverage_all)) # 1 if all predicted are in invariant, else 0
            precision = coverage_sum / len(predicted_idc)
            recall = coverage_sum / len(invariant_idc)
            
            null_discovery = 0
            empty_discovery = 0
            
    exact_discovery = int(precision == 1 and recall == 1)
        
    return coverage, precision, recall, null_discovery, empty_discovery, exact_discovery


def compute_significant_idc(conf_intervals, consider_intercept=True):
    # return the idc whose confidence intervals do not contain 0 
    # cont_intervals: (2, p+1) first dimension is lower bound and second dimension is upper bound
    non_zero_cond = np.logical_or(conf_intervals[0] != 0, conf_intervals[1] != 0)
    away_from_zero_cond = np.logical_or(conf_intervals[0] >= 0, conf_intervals[1] <= 0)
    significant_idc = np.where(np.logical_and(non_zero_cond, away_from_zero_cond))[0]
    if consider_intercept:
        if len(significant_idc) == 0:
            significant_idc = None
        else:
            # excluding the intercept
            p = conf_intervals.shape[-1] - 1
            significant_idc = significant_idc[significant_idc != p]
    return significant_idc


def evaluate_predicted_idc(invariant_idc, full_coeff_true, predicted_idc, xs_pooled, ys_pooled, alpha, 
                           return_confident_predicted_idc=False):
    """Given the prdicted invariant set, evaluate the performance of the prediction.
    - Fit a linear model based on invariant_idc
    - Compte the RMSE between the true coefficients and the predicted coefficients
    - Compute the confidence intervals for the coefficients
    - Compute the coverage, precision, and recall of the predicted invariant set
    If use_confident_invariant_idc is True, then the set coverage is computed based on the confident invariant set.
    """
    p = xs_pooled.shape[-1]
    full_coeff = np.zeros(p+1)

    if len(predicted_idc) > 0:
        lm = LinearRegression().fit(xs_pooled[:, predicted_idc], ys_pooled)

        full_coeff[predicted_idc] = lm.coef_
        full_coeff[-1] = lm.intercept_
        conf_intervals = compute_confidence_intervals(xs_pooled, ys_pooled, predicted_idc, lm, alpha=alpha)

    else:
        # use mean prediction
        full_coeff[-1] = ys_pooled.mean()
        
        conf_intervals = compute_confidence_intervals_constant(ys_pooled, full_coeff[-1], alpha=alpha)
        conf_intervals = np.concatenate([np.zeros((2, p)), conf_intervals[:,None]], axis=1)
    
    rmse = np.linalg.norm(full_coeff - full_coeff_true) / np.sqrt(p+1)

    coeff_coverage = compute_coeff_coverage(full_coeff_true, conf_intervals)
    
    coverage, precision, recall, null_discovery, empty_discovery, exact_discovery = compute_set_coverage(predicted_idc, invariant_idc)

    return full_coeff, conf_intervals, predicted_idc, \
        rmse, coeff_coverage, coverage, precision, recall, null_discovery, empty_discovery, exact_discovery


def _sample_idc(sigma, M):
    return [np.where(np.random.binomial(1,sigma)!=0)[0] for _ in range(M)]


def evaluate_predicted_idces(predicted_idces, invariant_idc, full_coeff_true, xs_pooled, ys_pooled, alpha=0.05):
    # predicted_idces is an array of predicted_idces
    
    rmse_list = []
    coeff_coverage_list = []
    coverage_list = []
    precision_list = []
    recall_list = []
    null_discovery_list = []
    empty_discovery_list = []
    exact_discovery_list = []
    
    full_coeff_list = []
    conf_intervals_list = []

    # TODO: make sure confidence intervals are positive
    for predicted_idc in predicted_idces:
        full_coeff, conf_intervals, confident_predicted_idc, \
            rmse, coeff_coverage, coverage, precision, recall, \
                null_discovery, empty_discovery, exact_discovery \
                    = evaluate_predicted_idc(
                        invariant_idc, full_coeff_true, 
                        predicted_idc, xs_pooled, ys_pooled, alpha, 
                        return_confident_predicted_idc=True)
        rmse_list.append(rmse)
        coeff_coverage_list.append(coeff_coverage)
        coverage_list.append(coverage)
        precision_list.append(precision)
        recall_list.append(recall)
        
        full_coeff_list.append(full_coeff)
        conf_intervals_list.append(conf_intervals)
        
        null_discovery_list.append(null_discovery)
        empty_discovery_list.append(empty_discovery)
        exact_discovery_list.append(exact_discovery)
    
    rmse = np.mean(rmse_list)
    coeff_coverage = np.mean(coeff_coverage_list)
    coverage = np.mean(coverage_list)
    precision = np.nanmean(precision_list)
    recall = np.mean(recall_list)
    null_discovery = np.mean(null_discovery_list)
    empty_discovery = np.mean(empty_discovery_list)
    exact_discovery = np.mean(exact_discovery_list)

    full_coeff_list = np.array(full_coeff_list)
    conf_intervals_list = np.array(conf_intervals_list)
    return full_coeff_list, conf_intervals_list, \
        rmse, coeff_coverage, \
            coverage, precision, recall, \
                null_discovery, empty_discovery, exact_discovery


def screen(coeff, top_k):
    # not considering intercept
    if len(coeff) <= top_k:
        top_k = len(coeff)
    top_k_idc = np.argsort(np.abs(coeff))[::-1][:top_k]
    return top_k_idc.copy()


def bernoulli_log_prob(z, sigma):
        return np.log(np.where(z, sigma, 1-sigma)).sum()
    
    
def find_position_in_top_k_idc(true_z_idc, top_k_idc):
    if not isinstance(top_k_idc, np.ndarray):
        top_k_idc = np.array(top_k_idc)
    positions = []
    for item in true_z_idc:
        position = np.where(top_k_idc == item)[0]
        if position.size == 0:
            return None
        assert position.size == 1, f"position.size: {position.size}"
        positions.append(position[0])
    positions = sorted(positions)
    return positions
    
    
def find_sublist_index(sublists, query):
    # assume query is sorted, and each sublist is sorted
    for index, sublist in enumerate(sublists):
        if sublist == query:
            return index
    return -1


def eval_pred_rmse(coeff, xs, ys):
    # evaluate the prediction RMSE
    if coeff is None:
        return None
    
    if coeff.ndim == 1:
        # xs: (n, p), coeff: (p+1,)
        n, p = xs.shape
        p_plus1 = coeff.shape[0]
        assert p == p_plus1 - 1, f"p: {p}, p_plus1: {p_plus1}"
        pred = xs @ coeff[:-1] + coeff[-1]
        assert pred.shape == ys.shape, f"pred.shape: {pred.shape}, ys.shape: {ys.shape}"
        rmse = np.linalg.norm(pred - ys) / np.sqrt(n)
        return rmse
                
    assert coeff.ndim == 2, f"coeff.ndim: {coeff.ndim}"
    M, p_plus1 = coeff.shape
    n, p = xs.shape
    assert p == p_plus1 - 1, f"p: {p}, p_plus1: {p_plus1}"
    # xs: (n, p), coeff: (M, p+1)
    pred = xs @ coeff[:,:-1].T + coeff[:,-1] # (n, M)
    rmse = np.linalg.norm(pred - ys[:, None], axis=0) / np.sqrt(n) # (M,)

    coeff_mean = np.mean(coeff, axis=0)
    pred2 = xs @ coeff_mean[:-1] + coeff_mean[-1]
    rmse2 = np.linalg.norm(pred2 - ys) / np.sqrt(n) # a scalar

    return rmse, rmse2


def _combine_rmse(rmse_list):
    # rmse_list: (M,)
    return np.sqrt(np.mean(np.square(rmse_list)))


def log_method_pred_rmse(method_list, coeff_list, eval_data_dict, heldout_env=True, reduce=True):
    # if reduce, reduce over e
    # If heldout_env: eval_data_dict: {(int_frac, e): (xs, ys)}
    # Else: eval_data_dict: {e: (xs, ys)}
    
    _int_frac_list = []
    _e_list = []
    _method_list = []
    _pred_rmse_list = []
    for method, coeff in zip(method_list, coeff_list):
        for key, (xs, ys) in eval_data_dict.items():
            pred_rmse = eval_pred_rmse(coeff, xs, ys)
            if heldout_env:
                int_frac, e = key
            else:
                e = key
                int_frac = None

            if isinstance(pred_rmse, tuple):
                pred_rmse_samples, pred_rmse_mean = pred_rmse
                pred_rmse = _combine_rmse(pred_rmse_samples)
            else:
                assert pred_rmse is None or pred_rmse.ndim == 0, f"pred_rmse: {pred_rmse}"
                pred_rmse_mean = None
            
            _int_frac_list.append(int_frac)
            _e_list.append(e)
            _method_list.append(method)
            _pred_rmse_list.append(pred_rmse)
            
            if pred_rmse_mean is not None:
                _int_frac_list.append(int_frac)
                _e_list.append(e)
                _method_list.append(method+'2')
                _pred_rmse_list.append(pred_rmse_mean)

    if heldout_env:
        df = pd.DataFrame(dict(int_frac=_int_frac_list, e=_e_list, method=_method_list, pred_rmse=_pred_rmse_list))
        if reduce:
            df = df.groupby(['int_frac', 'method']).agg({'pred_rmse': _combine_rmse}).reset_index()
    else:
        df = pd.DataFrame(dict(e=_e_list, method=_method_list, pred_rmse=_pred_rmse_list))
        if reduce:
            df = df.groupby(['method']).agg({'pred_rmse': _combine_rmse}).reset_index()
        
    return df