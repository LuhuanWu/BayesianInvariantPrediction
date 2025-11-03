# all the core utilities for running probabilistic invariance
import torch
from typing import Union, List
import time
import numpy as np

from bip.utils import get_ols_precompute, precompute, get_all_zs


@torch.jit.script
def ols_helper_with_list(indices:torch.Tensor,
                         xs:Union[torch.Tensor, List[torch.Tensor]],
                         ys:Union[torch.Tensor, List[torch.Tensor]],
                         xtxs: torch.Tensor,
                         xtys: torch.Tensor,
                         epsilon:float=1e-4):
    if isinstance(xs, List[torch.Tensor]) and isinstance(ys, List[torch.Tensor]):
        p_given_z = int(indices.sum())
        E = len(xs)

        # Step 1. Gather selected data according to indices
        xs_given_z = [x_e[:,indices] for x_e in xs]

        # xtx_e: (p, p) select -> (p_given_z, p_given_z)  stack -> (E, p_given_z, p_given_z)
        xtxs_given_z = torch.stack([xtx_e[indices,:][:,indices] for xtx_e in xtxs], dim=0)
        # xty_e: (p, ) select -> (p_given_z, ) stack -> (E, p_given_z)
        xtys_given_z = torch.stack([xty_e[indices] for xty_e in xtys], dim=0)
        
        # Step 2. Compute global and local OLS
        beta_hat_pooled = get_ols_precompute(XtX=xtxs_given_z.sum(0), 
                                             Xty=xtys_given_z.sum(0), 
                                             epsilon=torch.tensor(epsilon)) # (p_given_z, )
        assert beta_hat_pooled.shape == (p_given_z, ), \
            f"beta_hat_pooled.shape={beta_hat_pooled.shape}, p_given_z={p_given_z}"
        
        beta_hat_local = get_ols_precompute(XtX=xtxs_given_z, 
                                            Xty=xtys_given_z, 
                                            epsilon=torch.tensor(epsilon)) # (E, p_given_z)
        assert beta_hat_local.shape == (E, p_given_z), \
            f"beta_hat_local.shape={beta_hat_local.shape}, E={E}, p_given_z={p_given_z}"

        # Step 3. Compute global and local predictions and mses
        _xs = torch.cat(xs_given_z, dim=0)
        _ys = torch.cat(ys, dim=0)
        pred_pooled = _xs @ beta_hat_pooled
        mse_pooled = torch.mean((_ys - pred_pooled)**2)
        assert mse_pooled > 0

        pred_local = [xs_given_z[e] @ beta_hat_local[e] for e in range(E)]
        mse_local = torch.stack([torch.mean((y_e - pred_e)**2, dim=-1) for y_e, pred_e in zip(ys, pred_local)])
        assert mse_local.shape == (E,), mse_local.shape
        assert torch.all(mse_local > 0)
        
        return beta_hat_pooled, beta_hat_local, mse_pooled, mse_local
    raise NotImplementedError()
    

@torch.jit.script
def ols_helper_with_tensor(indices:torch.Tensor,
                           xs:Union[torch.Tensor, List[torch.Tensor]],
                           ys:Union[torch.Tensor, List[torch.Tensor]],
                           xtxs: torch.Tensor,
                           xtys: torch.Tensor,
                           epsilon:float=1e-4):
    if isinstance(xs, torch.Tensor) and isinstance(ys, torch.Tensor):
        p_given_z = int(indices.sum())

        xs_given_z = xs[:,:,indices]
        
        E, N, p = xs.shape
        
        # Step 1. Gather selected data according to indices
        
        # xtxs: (E, p, p), xtys: (E, p)
        xtxs_given_z = xtxs[:, indices,:][:, :,indices]
        xtys_given_z = xtys[:,indices]

        # Step 2. Compute global and local OLS
        beta_hat_pooled = get_ols_precompute(XtX=xtxs_given_z.sum(0), Xty=xtys_given_z.sum(0), epsilon=torch.tensor(epsilon)) # (p_given_z, )
        assert beta_hat_pooled.shape == (p_given_z, ), f"beta_hat_pooled.shape={beta_hat_pooled.shape}, p_given_z={p_given_z}"
        beta_hat_local = get_ols_precompute(XtX=xtxs_given_z, Xty=xtys_given_z, epsilon=torch.tensor(epsilon)) # (E, p_given_z)
        assert beta_hat_local.shape == (E, p_given_z), f"beta_hat_local.shape={beta_hat_local.shape}, E={E}, p_given_z={p_given_z}"

        # Step 3. Compute global and local predictions and mses
        pred_pooled = xs_given_z @ beta_hat_pooled # (E, N)
        assert pred_pooled.shape == ys.shape, pred_pooled.shape 
        mse_pooled = torch.mean((ys - pred_pooled)**2)
        
        # (E, N, p_given_z) @ (E, p_given_z, 1) -> (E, N, 1) -> (E, N)
        pred_local = (xs_given_z @ beta_hat_local.unsqueeze(-1)).squeeze(-1)
        assert pred_local.shape == ys.shape, pred_local.shape 

        mse_local = torch.mean((ys - pred_local)**2, dim=-1) # (E, )

        return beta_hat_pooled, beta_hat_local, mse_pooled, mse_local
    raise NotImplementedError()


@torch.jit.script
def batch_solve_ols(zs_indices:torch.Tensor, 
                    xs:Union[torch.Tensor, List[torch.Tensor]], 
                    ys:Union[torch.Tensor, List[torch.Tensor]],
                    xtxs: torch.Tensor,
                    xtys: torch.Tensor,
                    estimate_var_type:str='separate',
                    epsilon:float=1e-4):
    """
    Solve OLS for all z's in zs, where zs is a batch of binary tensors of shape (M, p)
    In addition, estimate the variances, and compute the loss for each z
    args:
        zs_indices (torch.Tensor): a boolean tensor of shape (M, p), where each row is a sample of z_indices that indicates which dimensions are selected
        xs: a tensor of shape (E, N, p), or a length-E list of tensors where each tensor is of shape (N_e, p)
        ys: a tensor of shape (E, N), or a length-E list of tensors where each tensor is of shape (N_e,) 
        
        estimate_var_type: choose 'separate' (separate mle for each environment),
                            or 'pool' (mle using all data), 
                            or 'constant' (constant value across environments, set to 1)
    """
    device = zs_indices.device
    M, p = zs_indices.shape
    if isinstance(xs, torch.Tensor):
        E = xs.shape[0]
    elif isinstance(xs, List[torch.Tensor]):
        E = len(xs)

    total_loss_arr = []
    global_loss_arr = [] 
    local_loss_arr = []
    
    global_coeff_arr = []
    local_coeffs_arr = []
    
    global_mse_arr = []
    local_mse_arr = []

    if xtxs is None and xtys is None:
        xtxs, xtys = precompute(xs, ys)
        
    use_list_expression = isinstance(xs, List[torch.Tensor]) and isinstance(ys, List[torch.Tensor])
    #use_list_expression = isinstance(xs, list) and isinstance(ys, list) # use it outside of torch.jit.sript

    for m in range(M):
        indices = zs_indices[m]
        
        if use_list_expression:
            beta_hat_pooled, beta_hat_local, mse_pooled, mse_local = ols_helper_with_list(indices, xs, ys, xtxs, xtys, epsilon=epsilon)
        else:
            beta_hat_pooled, beta_hat_local, mse_pooled, mse_local = ols_helper_with_tensor(indices, xs, ys, xtxs, xtys, epsilon=epsilon)
        
        if estimate_var_type == 'pool':
            # MLE of variance = MSE =  mean of residual errors
            loss_pooled = 0.5 * (1 +  torch.log(mse_pooled))
            loss_local = 0.5 * (mse_local / mse_pooled + torch.log(mse_pooled))
        elif estimate_var_type == 'separate':
            loss_pooled = 0.5 * (1 + torch.log(mse_pooled))
            loss_local = 0.5 * (1 + torch.log(mse_local))
        else:
            assert estimate_var_type == 'constant', estimate_var_type
            # assume the variance is 1    
            loss_pooled = 0.5 * (mse_pooled + torch.log(1))
            loss_local = 0.5 * (mse_local + torch.log(1))
        
        # weights = Ne/N
        if isinstance(xs, List[torch.Tensor]):
            Nes = [x.shape[0] for x in xs]
            Ne = torch.tensor(Nes, dtype=torch.float, device=xs[0].device)
            env_weights = Ne / Ne.sum()
        elif isinstance(xs, torch.Tensor):
            env_weights = torch.ones(E, dtype=torch.float, device=xs.device) / E

        total_loss = loss_pooled - torch.sum(loss_local*env_weights)
        
        total_loss_arr.append(total_loss)
        global_loss_arr.append(loss_pooled)
        local_loss_arr.append(loss_local)

        global_mse_arr.append(mse_pooled)
        local_mse_arr.append(mse_local)

        _beta_hat_pooled = torch.zeros(p, device=device)
        _beta_hat_pooled[indices] = beta_hat_pooled
        
        _beta_hat_local = torch.zeros((E, p), device=device)
        _beta_hat_local[:,indices] = beta_hat_local
        
        global_coeff_arr.append(_beta_hat_pooled)
        local_coeffs_arr.append(_beta_hat_local)
        #global_coeff_arr.append(beta_hat_pooled)
        #local_coeffs_arr.append(beta_hat_local)

    total_loss_arr = torch.stack(total_loss_arr, dim=0)
    global_loss_arr = torch.stack(global_loss_arr, dim=0)
    local_loss_arr = torch.stack(local_loss_arr, dim=0)
    
    global_mse_arr = torch.stack(global_mse_arr, dim=0)
    local_mse_arr = torch.stack(local_mse_arr, dim=0)
    
    global_coeff_arr = torch.stack(global_coeff_arr, dim=0)
    local_coeffs_arr = torch.stack(local_coeffs_arr, dim=0)
    
    return total_loss_arr, global_loss_arr, local_loss_arr,  global_mse_arr, local_mse_arr, global_coeff_arr, local_coeffs_arr           


def _pad_xs_and_ys(xs, ys):
    if isinstance(xs, torch.Tensor):
        E, Ne, p = xs.shape
        Nes = torch.tensor([Ne for _ in range(E)])
        return xs, ys, Nes

    assert isinstance(xs, list), f"type(xs)={type(xs)}"
    assert isinstance(ys, list), f"type(ys)={type(ys)}"
    
    Nes = torch.tensor([x.shape[0] for x in xs])
    Ne_padded = Nes.max()
    E = len(Nes)
    p = xs[0].shape[-1]
    
    xs_padded = torch.zeros(E, Ne_padded, p, dtype=xs[0].dtype, device=xs[0].device)
    ys_padded = torch.zeros(E, Ne_padded, dtype=ys[0].dtype, device=ys[0].device)
    
    for e in range(E):
        Ne = Nes[e]
        xs_padded[e, :Ne, :] = xs[e]
        ys_padded[e, :Ne] = ys[e]
    
    return xs_padded, ys_padded, Nes


def _pad_select(zs_indices, xtxs, xtys, xs=None):
    """
    Create a padded tensor of X^T @ X and X^T @ y given zs_indices

    Args:
        zs_indices: (M, p)
        xtxs: (E, p, p)
        xtys: (E, p)
        xs: (E, N, p) if xs is not None

    Returns:
        _type_: _description_
    """
    l0_arr = torch.sum(zs_indices, dim=-1).to(torch.int64)
    max_l0 = l0_arr.max()
    M = len(zs_indices)
    E = xtxs.shape[0]

    
    # the following is value given z
    xtxs_given_zs_indices = torch.eye(max_l0, max_l0, device=xtxs.device).repeat(M, E, 1, 1) # (M, E, max_l0, max_l0)
    xtys_given_zs_indices = torch.zeros(M, E, max_l0, device=xtys.device) # (M, E, max_l0)
    
    if xs is not None:
        assert xs.shape[0] == E, f"xs.shape={xs.shape}, E={E}"
        assert xs.shape[2] == zs_indices.shape[1], f"xs.shape={xs.shape}, zs_indices.shape={zs_indices.shape}"
        N = xs.shape[1]
        xs_given_zs_indices = torch.zeros(M, E, N, max_l0, device=xs.device) # (M, E, N, max_l0)
    else:
        xs_given_zs_indices = None
    
    # solve for pool result
    for m in range(M):
        indices = zs_indices[m]
        p_given_z = l0_arr[m]
        xtxs_given_zs_indices[m, :, :p_given_z, :p_given_z] = xtxs[:, indices,:][:, :,indices]
        xtys_given_zs_indices[m, :, :p_given_z] = xtys[:,indices]
    
        if xs is not None:
            xs_given_zs_indices[m, :, :, :p_given_z] = xs[:, :, indices]

    return xtxs_given_zs_indices, xtys_given_zs_indices, l0_arr, max_l0, xs_given_zs_indices    


def _np_pad_select_xs(zs_indices, xs):
    M, p = zs_indices.shape
    N, p = xs.shape

    l0_arr = np.sum(zs_indices, axis=-1)
    max_l0 = l0_arr.max()
    xs_given_zs_indices = np.zeros((M, N, max_l0), dtype=xs.dtype)
    for m in range(M):
        p_given_z = l0_arr[m]
        indices = zs_indices[m]
        xs_given_zs_indices[m, :, :p_given_z] = xs[:, indices]
    return xs_given_zs_indices


def _embed_beta(beta:torch.Tensor, zs_indices:torch.Tensor):
    """
    Embed beta in a zero tensor where the non-zero values are placed according to zs_indices
    Args:
        beta (torch.Tensor): (M, ..., p_small), with p_small <= p
        zs_indices (torch.Tensor):(M, p)

    Returns:
        embedded_beta: (M,..., p) 
    """
    M, p = zs_indices.shape
    M_beta = beta.shape[0]
    p_small = beta.shape[-1]
    
    assert M==M_beta, f"M={M}, beta.shape={beta.shape}"
    assert p_small <= p, f"p={p}, beta.shape={beta.shape}"
    
    embedded_beta = torch.zeros(*beta.shape[:-1],p, device=beta.device) # (M, ..., p)
    for m in range(M):
        p_given_z = torch.sum(zs_indices[m])
        embedded_beta[m,..., zs_indices[m]] = beta[m][...,:p_given_z]
    return embedded_beta


def patch_solve_ols(zs_indices:torch.Tensor, 
                    xs:torch.Tensor, 
                    ys:torch.Tensor,
                    xtxs: torch.Tensor,
                    xtys: torch.Tensor,
                    Nes_true: torch.Tensor,
                    estimate_var_type:str='separate',
                    epsilon:float=1e-4,
                    return_full_beta:bool=True):
    """_summary_
    Pad the data and solve OLS for all z_indices in zs_indices

    Args:
        zs_indices (torch.Tensor): a boolean tensor of shape (M, p), where each row is a sample of z_indices that indicates which dimensions are selected
        xs (torch.Tensor): a tensor of shape (E, Ne_padded, p)
        ys (torch.Tensor): a tensor of shape (E, Ne_padded)
        xtxs (torch.Tensor): a tensor of shape (E, p, p), precomputed value of X^T @ X for fast OLS computation
        xtys (torch.Tensor): a tensor of shape (E, p), precomputed value of X^T @ X for fast OLS computation
        Nes_true (torch.Tensor): a tensor of shape (E,) where each value is the true number of data points in each environment
        estimate_var_type (str, optional): choose in ['separate', 'pool', 'constant']. Defaults to 'separate'.
        epsilon (float, optional): jitter value added to X^T @ X in OLS computation. Defaults to 1e-4.

    Returns:
        _type_: total_loss for each z_indices in zs_indices and other summary statistics
    """
    
    # zs_indices: list of indices for z=1    
    E, Ne_padded, p = xs.shape
    M = zs_indices.shape[0]

    # select xtxs and xtys:
    if xtxs is None or xtys is None:
        # this also works when xs and ys padded with 0s
        xtxs, xtys = precompute(xs, ys)
    
    xtxs_given_zs_indices, xtys_given_zs_indices, l0_arr, max_l0, xs_given_zs_indices = _pad_select(zs_indices, xtxs, xtys, xs=xs)
    # xtxs_given_zs_indices: (M, E, max_l0, max_l0)
    # xtys_given_zs_indices: (M, E, max_l0)
    
    # solve for pooled verion
    beta_hat_pooled = get_ols_precompute(XtX=xtxs_given_zs_indices.sum(1), Xty=xtys_given_zs_indices.sum(1), epsilon=torch.tensor(epsilon)) # (M, max_l0)
    beta_hat_local = get_ols_precompute(XtX=xtxs_given_zs_indices, Xty=xtys_given_zs_indices, epsilon=torch.tensor(epsilon)) # (M, E, max_l0)
    
    if return_full_beta:
        _embedded_beta_hat_pooled = _embed_beta(beta_hat_pooled, zs_indices) # (M, p)
        _embedded_beta_hat_local = _embed_beta(beta_hat_local, zs_indices) # (M, E, p)
    else:
        _embedded_beta_hat_pooled = None
        _embedded_beta_hat_local = None
    # get prediction
    # (M, E*N_max, max_l0) @ (M, max_l0, 1) -> (M, E*N_max, 1)
    N_max_padded = Ne_padded * E
    pred_pooled = (xs_given_zs_indices.view(M, N_max_padded, max_l0) @ beta_hat_pooled.unsqueeze(-1)).squeeze(-1) # (M, E*N_max)
    assert pred_pooled.shape[1:] == ys.view(-1).shape, f"pred_pooled.shape={pred_pooled.shape}, ys.view(-1).shape={ys.view(-1).shape}"
    mse_pooled = torch.mean((ys.view(-1) - pred_pooled)**2, dim=1) # (M,)
    
    # (M, E, N_max, max_l0) @ (M, E, max_l0, 1) -> (M, E, N_max, 1) -> (M, E, N_max)
    pred_local = (xs_given_zs_indices @ beta_hat_local.unsqueeze(-1)).squeeze(-1)
    assert pred_local.shape[1:] == ys.shape, f"pred_local.shape={pred_local.shape}, ys.shape={ys.shape}"
    mse_local = torch.mean((ys - pred_local)**2, dim=2) # (M, E)
    
    # adjusting result to match the true number of data points
    Ntotal_true = Nes_true.sum()
    Ntotal_padded = E * Ne_padded
    mse_pooled = (mse_pooled * Ntotal_padded / Ntotal_true).cpu()
    # (M, E) * scalar / (E,) -> (M, E)
    mse_local = mse_local.cpu() * Ne_padded / Nes_true
    
    if estimate_var_type == 'pool':
        # MLE of variance = MSE =  mean of residual errors
        loss_pooled = 0.5 * (1 +  torch.log(mse_pooled))
        loss_local = 0.5 * (mse_local / mse_pooled + torch.log(mse_pooled))
    elif estimate_var_type == 'separate':
        loss_pooled = 0.5 * (1 + torch.log(mse_pooled))
        loss_local = 0.5 * (1 + torch.log(mse_local))
    else:
        assert estimate_var_type == 'constant', estimate_var_type
        # assume the variance is 1    
        loss_pooled = 0.5 * (mse_pooled + torch.log(1))
        loss_local = 0.5 * (mse_local + torch.log(1))
    
    # adjust for different number of data points in each environment
    env_weights = Nes_true / Ntotal_true
    # loss_local: (M, E)
    # env_weights: (E,)
    total_loss = loss_pooled - torch.sum(loss_local*env_weights, dim=-1)
    
    return total_loss, loss_pooled, loss_local,  mse_pooled, mse_local, \
        _embedded_beta_hat_pooled, _embedded_beta_hat_local



def single_solve_ols(zs_indices, xs, ys, **kwargs):
    """
    Solve OLS for a single z, where z is a binary tensor of shape (p,)
    xs: a tensor of shape (E, N, p), or a length-E list of tensors where each tensor is of shape (N_e, p)
    ys: a tensor of shape (E, N), or a length-E list of tensors where each tensor is of shape (N_e,) 
    """
    out = patch_solve_ols(zs_indices=zs_indices, xs=xs, ys=ys, **kwargs)
    return [item[0] for item in out]


def pi_analytical(zs, xs, ys, p_max=None, epsilon=1e-4, use_vectorize=True, include_intercept=True, keep_intercept=True):
    if zs is None:
        zs = get_all_zs(xs[0].shape[-1], p_max=p_max)
    zs = zs.to(torch.bool)
    
    if include_intercept:
        xs = [torch.cat([x, torch.ones(x.shape[0], 1, device=x.device)], dim=1) for x in xs]

        if keep_intercept:
            zs_new = torch.ones(zs.shape[0], zs.shape[1]+1, dtype=torch.bool, device=zs.device)
            zs_new[:,:-1] = zs
            zs = zs_new
        else:
            zs_new_1 = torch.ones(zs.shape[0], zs.shape[1]+1, dtype=torch.bool, device=zs.device)
            zs_new_1[:,:-1] = zs
            zs_new_2 = torch.zeros(zs.shape[0], zs.shape[1]+1, dtype=torch.bool, device=zs.device)
            zs_new_2[:,:-1] = zs
            zs = torch.cat([zs_new_1, zs_new_2], dim=0)
                
    xtxs, xtys = precompute(xs, ys)

    if use_vectorize:
        xs, ys ,Nes_true = _pad_xs_and_ys(xs, ys)
        ols_result = patch_solve_ols(zs_indices=zs, 
                                     xs=xs,
                                     ys=ys,
                                     xtxs=xtxs,
                                     xtys=xtys,
                                     Nes_true=Nes_true,
                                     estimate_var_type='separate',
                                     epsilon=epsilon)
        
    else:            
        ols_result \
            = batch_solve_ols(zs_indices=zs, 
                            xs=xs, ys=ys,
                            xtxs=xtxs, xtys=xtys,
                            epsilon=epsilon)
        
        Nes_true = [x.shape[0] for x in xs]
    
    N_all = sum(Nes_true)

    total_loss_arr = ols_result[0]
    log_posterior_unnormalized = -N_all * total_loss_arr
    log_posterior = log_posterior_unnormalized - torch.logsumexp(log_posterior_unnormalized, dim=0)
    posterior = torch.exp(log_posterior)

    return ols_result, log_posterior, posterior

