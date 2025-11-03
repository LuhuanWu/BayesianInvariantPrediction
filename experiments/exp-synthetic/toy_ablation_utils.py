import numpy as np
import pandas as pd

from scipy.special import logsumexp
from bip.utils import uniform, uniform_with_random_sign_and_act, uniform_with_random_sign

from itertools import combinations


def get_zs(p):
    # generate all possible subsets of set(p)
    set_p = np.arange(p)
    zs = []

    # Loop over all possible lengths
    for r in range(p + 1):
        # Generate combinations of length r
        for _subset in combinations(set_p, r):
            zs.append(list(_subset))

    return zs

# find the index of the true z
def get_index_of_true_z(zs, order):
    p = len(order) - 1
    _invariant_idc = order[:np.where(order==p)[0][0]]
    for i, z in enumerate(zs):
        if set(_invariant_idc) == set(z):
            return i
        

def get_mse(xs, ys, return_beta_hat=False, epsilon=1e-4):
    xs_mean = np.mean(xs, axis=0)
    ys_mean = np.mean(ys)
    
    xs_centered = xs - xs_mean
    ys_centered = ys - ys_mean
    
    XtX = np.dot(xs_centered.T, xs_centered)
    Xty = np.dot(xs_centered.T, ys_centered)
    p = XtX.shape[-1]
    beta_hat = np.linalg.solve(XtX + epsilon*np.eye(p), Xty)
    mse = np.mean((ys_centered - np.dot(xs_centered, beta_hat))**2)
    if return_beta_hat:
        beta_0_hat = ys_mean - np.dot(xs_mean, beta_hat)
        return mse, beta_hat, beta_0_hat
    return mse

    
def get_log_likelihood_ratio(xz_list, y_list, return_extra=False):
    
    # pooled likelihood
    xz = np.concatenate(xz_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    
    pooled_mse = get_mse(xz, y)
    
    # local likelihood
    E = len(xz_list)
    Ns = np.array([len(y) for y in y_list])
    N_total = np.sum(Ns)
    local_mse = np.zeros(E)
    for e in range(E):
        local_mse[e] = get_mse(xz_list[e], y_list[e])
        
    lrt = -0.5 * (N_total * np.log(pooled_mse) - np.sum(Ns*np.log(local_mse)))
    if return_extra:
        log_local_likelihood = -0.5 * np.sum(Ns*(np.log(local_mse) + np.log(2*np.pi) + 1))
        log_pooled_likelihood = -0.5 * N_total * (np.log(pooled_mse) + np.log(2*np.pi) + 1)
        return lrt, log_pooled_likelihood, log_local_likelihood
    return lrt


def get_posterior_estimate(xs, ys):
    p = xs[0].shape[-1]
    if p > 10:
        raise ValueError(f"p={p} > 10 is not supported")
    # create z
    zs = get_zs(p)
    
    log_joint_unnormalized = np.zeros(len(zs))
    log_prior = np.log(1./len(zs))
    for i, z in enumerate(zs):
        xs_given_z = [_xs[:,z] for _xs in xs]
        
        log_likelihood_ratio = get_log_likelihood_ratio(xs_given_z, ys)
        log_joint_unnormalized[i] = log_prior + log_likelihood_ratio
        
    log_joint_unnormalized = np.array(log_joint_unnormalized)
    log_joint_unnormalized = log_joint_unnormalized - np.max(log_joint_unnormalized)
    log_posterior = log_joint_unnormalized- logsumexp(log_joint_unnormalized)
    posterior = np.exp(log_posterior)
    return zs, posterior, log_joint_unnormalized


def get_log_likelihood_ratio_true(joint_mean_list, joint_covar_list, xz_indices, y_index, xs_given_z, ys, return_extra=False):
    pooled_intercept, pooled_coeff, pooled_sigmasq, local_intercepts, local_coeffs, local_sigmasqs = get_pooled_and_local_conditionals(joint_mean_list, joint_covar_list, xz_indices, y_index)

    # compute pooled conditional model
    ys_pooled = np.concatenate(ys, axis=0)
    xs_pooled = np.concatenate(xs_given_z, axis=0)
    log_pooled_conditional = log_gaussian_density(ys_pooled, np.dot(xs_pooled, pooled_coeff) + pooled_intercept, pooled_sigmasq)
    log_pooled_conditional = log_pooled_conditional.sum()
    # compute local conditional model
    log_local_conditional = 0
    for e in range(len(xs_given_z)):
        ys_e = ys[e]
        xs_e = xs_given_z[e]
        log_local_conditional_e = log_gaussian_density(ys_e, np.dot(xs_e, local_coeffs[e]) + local_intercepts[e], local_sigmasqs[e])
        log_local_conditional += log_local_conditional_e.sum()
    
    log_likelihood_ratio = log_pooled_conditional - log_local_conditional
    if return_extra:
        return log_likelihood_ratio, log_pooled_conditional, log_local_conditional
    return log_likelihood_ratio


def get_posterior_from_model(joint_mean_list, joint_covar_list, xs, ys, zs=None):
    p = xs[0].shape[-1]
    
    if zs is None:
        zs = get_zs(p)
        
    log_joint_unnormalized = np.zeros(len(zs))
    log_prior = np.log(1./len(zs))
        
    for i, z in enumerate(zs):
        xs_given_z = [_xs[:,z] for _xs in xs]
        xz_indices = z
        y_index = p

        log_likelihood_ratio = get_log_likelihood_ratio_true(joint_mean_list, joint_covar_list, xz_indices, y_index, xs_given_z, ys)

        log_joint_unnormalized[i] = log_prior + log_likelihood_ratio
    
    log_joint_unnormalized = np.array(log_joint_unnormalized)
    log_joint_unnormalized = log_joint_unnormalized - np.max(log_joint_unnormalized)
    log_posterior = log_joint_unnormalized- logsumexp(log_joint_unnormalized)
    posterior = np.exp(log_posterior)
    return zs, posterior, log_joint_unnormalized


def estimate_coefficients(response, covariates, epsilon=1e-4):
    response_mean = np.mean(response)
    covariates_mean = np.mean(covariates, axis=0)
    response_centered = response - response_mean
    covariates_centered = covariates - covariates_mean

    covar_covariates = np.dot(covariates_centered.T, covariates_centered)
    covar_covariates_response = np.dot(covariates_centered.T, response_centered)

    p = covar_covariates.shape[-1]
    coeffs = np.linalg.solve(covar_covariates + epsilon*np.eye(p), covar_covariates_response)

    intercept = response_mean - np.dot(covariates_mean, coeffs)

    noise_level = np.sqrt(np.mean((response - intercept - np.dot(covariates, coeffs))**2))
    return intercept, coeffs, noise_level


def get_mvn_joint(intercept_list, coeffs_list, noise_level_list):
    p = len(intercept_list)
    joint_mean = np.zeros(p)
    joint_cov = np.zeros((p, p))
    
    for i in range(p):
        if i == 0:
            joint_mean[i] = intercept_list[i]
            joint_cov[i, i] = noise_level_list[i]**2
        else:
            # Calculate mean considering all previous variables
            joint_mean[i] = np.dot(joint_mean[:i], coeffs_list[i]) + intercept_list[i]
            
            # Update diagonal variance
            cross_product = joint_cov[:i, :i] @ coeffs_list[i]
            joint_cov[i, i] = noise_level_list[i]**2 + np.dot(coeffs_list[i], cross_product)
            
            # Update covariance terms
            joint_cov[:i, i] = cross_product
            joint_cov[i, :i] = cross_product
            
    return joint_mean, joint_cov


def get_conditional(variable_index, conditioning_index, mean_full, covar_full, epsilon=1e-4):
    # compute conditional from MVN 

    if conditioning_index is None or conditioning_index == []:
        return np.array([]*len(variable_index)), mean_full[variable_index], covar_full[variable_index,:][:,variable_index]
    else:
        assert isinstance(conditioning_index, list)
    variable_index_is_scalar = isinstance(variable_index, int)
    if variable_index_is_scalar:
        variable_index = [variable_index]
    assert isinstance(variable_index, list)

    XtX = covar_full[conditioning_index,:][:,conditioning_index]
    Xty = covar_full[conditioning_index,:][:,variable_index]
    p = XtX.shape[-1]
    _coeff  = np.linalg.solve(XtX + epsilon * np.eye(p), Xty) # (n_conditions, n_varibles)
    cond_covar = covar_full[variable_index,:][:,variable_index] - _coeff.T @ covar_full[conditioning_index,:][:, variable_index]

    cond_mean_coeff = _coeff # (n_conditions, n_variables)
    cond_mean_intercept = mean_full[variable_index] -  mean_full[conditioning_index] @_coeff # (n_variables, )
            
    #return cond_mean, cond_covar
    if variable_index_is_scalar:
        return cond_mean_intercept.squeeze(-1), cond_mean_coeff.squeeze(-1), cond_covar.squeeze(-1)
    return cond_mean_intercept, cond_mean_coeff, cond_covar


def get_pooled_and_local_conditionals(mean_e_list, covar_e_list, xz_indices, y_index, epsilon=1e-4):
    assert y_index not in xz_indices
    beta_es = []
    sigmasq_es = []
    
    expectation_xz_transpose_xz_all = 0
    expectation_xz_transpose_y_all = 0
    expectation_ysq_all = 0
    
    E = len(mean_e_list)
    for e_id in range(E):
        # compute E_{g_e} [x_z^t x_z]
        full_mean = mean_e_list[e_id]
        full_covar = covar_e_list[e_id]
        
        mean_xz = full_mean[xz_indices] # (n_xz,)
        covar_xz = full_covar[xz_indices,:][:,xz_indices]
        expectation_xz_transpose_xz =  covar_xz + np.outer(mean_xz, mean_xz)
        
        # add constant
        expectation_xz_transpose_xz_with_constant = np.zeros((len(xz_indices)+1, len(xz_indices)+1))
        expectation_xz_transpose_xz_with_constant[:-1,:-1] = expectation_xz_transpose_xz
        expectation_xz_transpose_xz_with_constant[:-1, -1] = mean_xz
        expectation_xz_transpose_xz_with_constant[-1, :-1] = mean_xz
        expectation_xz_transpose_xz_with_constant[-1, -1] = 1
        
        # compute E_{g_e}[x_z^t y]
        covar_xz_y = full_covar[xz_indices, y_index]
        mean_y = full_mean[y_index]
        expectation_xz_transpose_y = covar_xz_y + (mean_xz * mean_y)
        # add constant
        expectation_xz_transpose_y_with_constant = np.zeros(len(xz_indices)+1)
        expectation_xz_transpose_y_with_constant[:-1] = expectation_xz_transpose_y
        expectation_xz_transpose_y_with_constant[-1] = mean_y
        
        # compute E_{g_e}[y^2]
        expectation_ysq = full_covar[y_index, y_index] + mean_y**2
        
        # aggregate
        expectation_xz_transpose_xz_all += expectation_xz_transpose_xz_with_constant
        expectation_xz_transpose_y_all += expectation_xz_transpose_y_with_constant
        expectation_ysq_all += expectation_ysq
        
        # compute local Normal parameters
        p = expectation_xz_transpose_xz_with_constant.shape[-1]
        beta_e = np.linalg.solve(expectation_xz_transpose_xz_with_constant + epsilon*np.eye(p), expectation_xz_transpose_y_with_constant)
        sigmasq_e = expectation_ysq - 2 * np.sum(beta_e * expectation_xz_transpose_y_with_constant) + np.sum(beta_e * (expectation_xz_transpose_xz_with_constant @ beta_e))
        
        beta_es.append(beta_e)
        sigmasq_es.append(sigmasq_e)
        
    beta_es = np.stack(beta_es)
    local_coeffs = beta_es[:, :-1]
    local_intercepts = beta_es[:, -1]
    local_sigmasqs = np.stack(sigmasq_es)
    
    expectation_xz_transpose_xz_all /= E
    expectation_xz_transpose_y_all /= E
    expectation_ysq_all /= E
    p = expectation_xz_transpose_xz_all.shape[-1]
    beta = np.linalg.solve(expectation_xz_transpose_xz_all + epsilon*np.eye(p), expectation_xz_transpose_y_all)
    pooled_coeff = beta[:-1]
    pooled_intercept = beta[-1]    
    pooled_sigmasq = expectation_ysq_all - 2 * np.sum(beta * expectation_xz_transpose_y_all) + np.sum(beta * (expectation_xz_transpose_xz_all @ beta))
    return pooled_intercept, pooled_coeff, pooled_sigmasq, local_intercepts, local_coeffs, local_sigmasqs


def log_gaussian_density(val, mean, covar, epsilon=1e-4):
    """_summary_
    compute the log gaussian density of multivariate normal distribution
    Inputs:
        val: (..., p)
        mean: (..., p)
        covar: (p, p) or scalar
    Returns:
        log_density: (...,)
    """
    if isinstance(covar, np.ndarray) and covar.ndim == 2:
        assert val.shape[-1] == mean.shape[-1] == covar.shape[0] == covar.shape[1], f"val.shape={val.shape}, mean.shape={mean.shape}, covar.shape={covar.shape}"
        diff = val - mean # (..., p)
        # covar: (p, p)
        p = covar.shape[-1]
        linsolve = np.linalg.solve(covar+epsilon*np.eye(p), diff.T).T #(..., p)
        quad_term = np.sum(diff * linsolve, axis=-1) # (...)
        det_term = np.linalg.slogdet(covar)[1]
        return -0.5 * (det_term + quad_term + mean.shape[-1] * np.log(2*np.pi))
    
    if isinstance(covar, np.ndarray):
        covar = covar.squeeze()
        assert covar.ndim == 0, covar.shape
    else:
        assert isinstance(covar, float), covar
    # now covar is a scalar
    assert mean.shape[-1] == val.shape[-1], f"mean.shape={mean.shape}, val.shape={val.shape}"
    return -0.5 * (np.log(2*np.pi) + np.log(covar) + (val - mean)**2/covar)


class DGP:
    
    def __init__(self, cfg, seed):
        
        self.p = cfg.p
        self.cfg = cfg
        
        self.coeffs_list = []
        self.intercept_list = []
        self.noise_level_list = []
        
        self.seed = seed
        np.random.seed(seed)
        self.create()
    
    def create(self):
        # create a dgp based on another dgp
        raise NotImplementedError()

    @property
    def target_index(self):
        # return the index of target in the `order`` array
        return  np.where(self.order==self.p)[0].squeeze()
    
    @property
    def invariant_sets(self):
        "the set of covariates that the target distribution is  invariant to"
        return self.order[:self.target_index]
    
    @property
    def true_joint(self):
        "the mvn coefficients of the joint distribution where variables are ordered by the `order` array"
        _true_joint_mean, _true_joint_cov = get_mvn_joint(self.intercept_list, self.coeffs_list, self.noise_level_list)
        return _true_joint_mean, _true_joint_cov
    
    @property
    def true_joint_reverse_order(self):
        "the mvn coefficients of the joint distribution where variables are ordered by the reverse of the `order` array, i.e. x0,...,xp-1, y"
        _true_joint_mean, _true_joint_cov = self.true_joint
        return _true_joint_mean[self.reverse_order], _true_joint_cov[self.reverse_order,:][:,self.reverse_order]
    
    @property
    def reverse_order(self):
        return np.argsort(self.order)
    
    def draw(self, n):
        # draw n iid observations from this DGP

        order = self.order
        p = self.p
        ts = np.zeros((n, p+1))
        
        # draw the first feature
        ts[:,order[0]] = self.intercept_list[0] + np.random.randn(n) * self.noise_level_list[0]
        
        for i in range(1, p+1):
            ts[:,order[i]] =  + self.intercept_list[i] + np.dot(ts[:,order[:i]], self.coeffs_list[i]) + np.random.randn(n) * self.noise_level_list[i]
        
        xs = ts[:,:-1]
        ys = ts[:,-1]
        return xs, ys
    
    
    def estimate(self, xs, ys):
        # estimate the coefficients of the DGP with MLE
        
        ts = np.concatenate([xs, ys[:,None]], axis=-1)
        
        # placehodlers for estimated values
        intercept_list = []
        coeffs_list = []
        noise_level_list = []
        
        p = self.p
        # estimate the coefficient for the first variable
        
        var = ts[:,self.order[0]]
        intercept = var.mean()
        noise_level = np.sqrt(np.mean((var - intercept)**2))
        coeffs = None
        intercept_list.append(intercept)
        coeffs_list.append(coeffs)
        noise_level_list.append(noise_level)
        
        for i in range(1, p+1):
            response = ts[:,self.order[i]]
            covariates = ts[:,self.order[:i]]

            intercept, coeffs, noise_level = estimate_coefficients(response, covariates)
            
            coeffs_list.append(coeffs)
            intercept_list.append(intercept)
            noise_level_list.append(noise_level)
        
        return intercept_list, coeffs_list, noise_level_list


class ObsDGP(DGP):
    
    def __init__(self, cfg, seed):
        super().__init__(cfg, seed)
        
    
    def create(self):
        cfg = self.cfg
        p = self.p
        
        noise_level_min = cfg.noise_level_min
        noise_level_max = cfg.noise_level_max
        coeff_lb = cfg.coeff_lb
        coeff_ub = coeff_lb + cfg.coeff_diff
        act_prob = cfg.act_prob
        
        
        # create the topological order
        order = np.random.permutation(p+1)
        
        while (cfg.positive_n_invariant and order[0] == p) \
            or (cfg.max_invariant_features is not None and np.where(order==p)[0][0] > cfg.max_invariant_features):
            order = np.random.permutation(p+1)

        self.order = order 

        # create the parameters for the first variable
        intercept = np.random.normal(0, 1)
        coeffs = None
        noise_level = uniform(noise_level_min, noise_level_max)
        
        self.noise_level_list.append(noise_level)
        self.coeffs_list.append(coeffs)
        self.intercept_list.append(intercept)
        
        # create the parameters for the following variables
        for i in range(1, self.p+1):
            if i == self.target_index:
                coeffs = uniform_with_random_sign_and_act(coeff_lb, coeff_ub, 1, size=(i,))
            else:
                coeffs = uniform_with_random_sign_and_act(coeff_lb, coeff_ub, act_prob, size=(i,))

            intercept = np.random.normal(0, 1)
            noise_level = uniform(noise_level_min, noise_level_max)
            
            self.noise_level_list.append(noise_level)
            self.coeffs_list.append(coeffs)
            self.intercept_list.append(intercept)
     

class IntDGP(DGP):
    
    def __init__(self, cfg, seed, obs_dgp, e,  
                 intervene_node_idc=None):
        self.e = e

        self.obs_dgp = obs_dgp
        self.order = obs_dgp.order
        self.intervene_node_idc = intervene_node_idc
        
        self.act_prob = cfg.act_prob
        self.keep_obs_sparsity_structure = cfg.keep_obs_sparsity_structure

        # intervention parameters
        self.cfg_int = cfg[f'intervention_{e}']
        self.int_frac = self.cfg_int.int_frac
        
        
        super().__init__(cfg, seed)
    
    
    def _intervene_on_single_node(self, intercept, coeffs, noise_level):
        # sample noisesq_multiplication factor
        int_noise_mult_lb = self.cfg_int.int_noise_mult_lb
        int_noise_mult_diff = self.cfg_int.int_noise_mult_diff
        int_coeff_lb = self.cfg_int.int_coeff_lb
        int_coeff_ub = self.cfg_int.int_coeff_ub 
        int_coeff_change_prob = self.cfg_int.int_coeff_change_prob
        
        noisesq_mult = uniform(int_noise_mult_lb, int_noise_mult_lb + int_noise_mult_diff)
        noise_mult = np.sqrt(noisesq_mult)
        int_noise_level = noise_level * noise_mult
        if coeffs is None:
            int_coeffs = None
        else:
            _u = np.random.uniform(0,1, size=len(coeffs))
            use_new_coeff = (_u < int_coeff_change_prob).astype('float')
            
            if self.keep_obs_sparsity_structure:
                int_coeffs = uniform_with_random_sign(int_coeff_lb, int_coeff_ub, size=(len(coeffs),))
                coeffs_is_zero = np.isclose(coeffs, 0, atol=1e-6)
                use_new_coeff = use_new_coeff * (1-coeffs_is_zero)
            else:
                int_coeffs = uniform_with_random_sign_and_act(int_coeff_lb, int_coeff_ub, self.act_prob, size=(len(coeffs),))
            
            int_coeffs = int_coeffs * use_new_coeff + coeffs * (1-use_new_coeff)
        
        # NOTE: add this new intercept
        int_intercept = np.random.normal(self.cfg_int.int_intercept_mean, 1) * np.random.choice([-1,1])

        return int_intercept, int_coeffs, int_noise_level

    def _create_intervention(self):
        # create nodes to be intervened on
        if self.intervene_node_idc is not None:
            assert np.where(self.intervene_node_idc == self.p)[0].size == 0, self.intervene_node_idc
            return
        
        assert self.int_frac is not None
        int_num =  max(min(int(np.rint(self.p * self.int_frac)), self.p), 0)
        if int_num == 0:
            print("Caution: no intervention!")
        intervene_node_idc = np.random.permutation(self.p)[:int_num]
        self.intervene_node_idc = intervene_node_idc
        
    def create(self):
        
        order = self.order
        obs_dgp = self.obs_dgp
        p = self.p
        
        self._create_intervention()
    
        # create the parameters
        for i in range(0, p+1):
            noise_level = obs_dgp.noise_level_list[i]
            coeffs = obs_dgp.coeffs_list[i]
            intercept = obs_dgp.intercept_list[i]
            if order[i] in self.intervene_node_idc:
                assert order[i] != p, order[i]
                intercept, coeffs, noise_level = self._intervene_on_single_node(intercept, coeffs, noise_level)
            self.noise_level_list.append(noise_level)
            self.coeffs_list.append(coeffs)
            self.intercept_list.append(intercept)


def gather_results(_n_list, repeats, dgp_list, _e_list=None, verbose=False, index_of_true_z_list=None):
    posterior_at_true_list = []
    accuracy_list = []
    type_list = []
    n_list = []
    E_list = []
    E_max = len(dgp_list)
    
    obs_dgp = dgp_list[0]
    zs = get_zs(obs_dgp.p)
    if index_of_true_z_list is None:
        index_of_true_z = get_index_of_true_z(zs, obs_dgp.order)
        index_of_remaining_true_z_list = []
    else:
        index_of_true_z = index_of_true_z_list[0]
        index_of_remaining_true_z_list = index_of_true_z_list[1:]
    n_remaining_true_z = len(index_of_remaining_true_z_list)
    if n_remaining_true_z > 0:
        posterior_at_true_remaining_list = [[]] * n_remaining_true_z
    
    # get the model coefficients
    joint_mean_list = []
    joint_covar_list = []

    for dgp in dgp_list:
        joint_mean, joint_covar = dgp.true_joint_reverse_order
        joint_mean_list.append(joint_mean)
        joint_covar_list.append(joint_covar)
    
    if _e_list is None:
        _e_list = range(1, 1+E_max)
    
    for n in _n_list:
        if verbose:
            print("\nn=", n)
        for _ in range(repeats):
            xs = []
            ys = []
            for dgp in dgp_list:
                xs_e, ys_e = dgp.draw(n)
                xs.append(xs_e)
                ys.append(ys_e)
            
            for e in _e_list:
                if verbose:
                    print("e=", e)
                zs, posterior, log_joint_unnormalized = get_posterior_estimate(xs[:e], ys[:e])
                posterior_at_true = posterior[index_of_true_z]
                posterior_max = np.max(posterior) # there may be multiple maximum
                accuracy = (posterior[index_of_true_z]==posterior_max) / len(np.where(posterior==posterior_max)[0])
                
                if n_remaining_true_z > 0:
                    for i, index_of_remaining_true_z in enumerate(index_of_remaining_true_z_list):
                        posterior_at_true_remaining = posterior[index_of_remaining_true_z]
                        posterior_at_true_remaining_list[i].append(posterior_at_true_remaining)
    
                n_list.append(n)
                E_list.append(e)
                posterior_at_true_list.append(posterior_at_true)
                accuracy_list.append(accuracy)
                type_list.append("estimated")
                
                zs, posterior, log_joint_unnormalized = get_posterior_from_model(joint_mean_list[:e], joint_covar_list[:e], xs[:e], ys[:e], zs)
                posterior_at_true = posterior[index_of_true_z]
                posterior_max = np.max(posterior)
                accuracy = (posterior[index_of_true_z]==posterior_max) / len(np.where(posterior==posterior_max)[0])
                
                if n_remaining_true_z > 0:
                    for i, index_of_remaining_true_z in enumerate(index_of_remaining_true_z_list):
                        posterior_at_true_remaining = posterior[index_of_remaining_true_z]
                        posterior_at_true_remaining_list[i].append(posterior_at_true_remaining)
                
                n_list.append(n)
                E_list.append(e)
                posterior_at_true_list.append(posterior_at_true)
                accuracy_list.append(accuracy)
                type_list.append("true_model")
            
    result_df = pd.DataFrame({"n": n_list, "E": E_list, "posterior_at_true": posterior_at_true_list, "accuracy": accuracy_list, "type": type_list} | {f"posterior_at_true_{i}": posterior_at_true_remaining_list[i] for i in range(n_remaining_true_z)})
    result_df['logn'] = np.round(np.log(result_df['n']), 2)
    return result_df



# Useful for capturing the heterogeneity of the environments
def get_expected_kl(dgp_list, list_of_xz_indices, y_index):
    E = len(dgp_list)
    joint_mean_list = []
    joint_covar_list = []
    
    for dgp in dgp_list:
        joint_mean, joint_covar = dgp.true_joint_reverse_order
        joint_mean_list.append(joint_mean)
        joint_covar_list.append(joint_covar)
    
    kl_list = []
    for xz_indices in list_of_xz_indices:
        pooled_intercept, pooled_coeff, pooled_sigmasq, local_intercepts, local_coeffs, local_sigmasqs = get_pooled_and_local_conditionals(joint_mean_list, joint_covar_list, xz_indices, y_index)

        covar_xz_list = np.stack([joint_covar_list[e][xz_indices][:, xz_indices] for e in range(E)]) # (E, |z|, |z|)
        mean_xz_list = np.stack([joint_mean_list[e][xz_indices] for e in range(E)]) # (E, |z|)
        
        intercept_diff = local_intercepts - pooled_intercept #(E,)
        expected_mean_diff_sq = intercept_diff**2
        
        if len(xz_indices) > 0:
            coeff_diff = local_coeffs - pooled_coeff # (E, |z|)
            expected_xxt = covar_xz_list + mean_xz_list[:,:,None] @ mean_xz_list[:,None,:] # (E, |z|, |z|)
            expected_mean_diff_sq += np.sum(coeff_diff*(expected_xxt @ coeff_diff[:,:,None]).squeeze(-1), -1) # (E,)
            
            # add the cross term
            cross_term = np.sum(coeff_diff*mean_xz_list, axis=-1) # (E,)
            cross_term = 2* cross_term * intercept_diff # (E,)
            expected_mean_diff_sq += cross_term
            
            # should always be 1
            #middle_term = local_sigmasqs.squeeze(-1)/pooled_sigmasq + expected_mean_diff_sq/pooled_sigmasq    
        #print("local_sigmasqs", local_sigmasqs.shape)
        #local_sigmasqs = local_sigmasqs.squeeze(-1)
        kl = 0.5 * np.log(pooled_sigmasq) - 0.5 * np.log(local_sigmasqs) + 0.5 * (local_sigmasqs/pooled_sigmasq - 1) + 0.5 * expected_mean_diff_sq/pooled_sigmasq
        kl_list.append(kl)

    return np.stack(kl_list)


def get_heterogeneity(dgp_list, list_of_xz_indices, y_index, index_of_true_z):
    kl_list = get_expected_kl(dgp_list, list_of_xz_indices, y_index)
    kl = kl_list.sum(-1) # sum over E
        
    _heterogeneity_all = np.delete(kl, index_of_true_z) - kl[index_of_true_z]
    _heterogeneity = np.min(_heterogeneity_all)
        
    return _heterogeneity
