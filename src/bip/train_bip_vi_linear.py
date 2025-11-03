import numpy as np
import torch
from functools import partial
import time 
import os 
import wandb
from omegaconf import OmegaConf


from bip.utils import plot_sigma, precompute, logit, sigmoid, get_all_zs
from bip.core_utils import patch_solve_ols, _pad_xs_and_ys, batch_solve_ols, pi_analytical
from bip.variational_family import MeanFieldPosterior


def u2g_grad(f, q, N_all, 
             l0_reg=0, kl_reg=0, erm_reg=0,
             sample_size=10, 
             use_analytic_kl_prob=0.5,
             logger=None):
    """_summary_

    Args:
        f: objective function takes in the sampled zs_indices
        q: variational posterior
        N_all: number of data points summed across all environments
        l0_reg (int, optional): _description_. Defaults to 0.
        kl_reg (int, optional): _description_. Defaults to 0.
        sample_size (int, optional): _description_. Defaults to 10.
        use_analytic_kl_prob (float, optional): _description_. Defaults to 0.5.
        logger (_type_, optional): _description_. Defaults to None.

    Returns:
        _type_: _description_
    """
    p, sigma, phi = q.p, q.sigma, q.phi
    us = torch.rand(sample_size, p)    
    zs1 = (us > 1-sigma) # (sample_size, p)
    zs2 = (us < sigma)

    f1_result = f(zs1)
    f2_result = f(zs2)
    f1 = f1_result['total_loss']
    f2 = f2_result['total_loss']
    
    if erm_reg != 0:
        risk_zs1 = f1_result['global_mse']
        risk_zs2 = f2_result['global_mse']
        f1 += erm_reg * risk_zs1
        f2 += erm_reg * risk_zs2    
        
    zs1 = zs1.float()
    zs2 = zs2.float()
    grad = 0.5 * (f1 - f2)[:,None] * sigmoid(torch.abs(phi)) * (zs1 - zs2)

    # l0 regularization
    if l0_reg != 0:
        # grad_\phi sigmoid(phi)
        l0_grad = q.l0_grad_expected()
        grad += l0_reg * l0_grad
    l0 = q.l0_expected()
    
    # KL regularization
    use_analytic_kl = (np.random.rand() <= use_analytic_kl_prob)
    if use_analytic_kl:
        kl, kl_grad = q.analytical_kl_and_grad(return_grad=(kl_reg!=0))
    else:
        kl_z1 = q.logqoverp(zs1) # (sample_size,)
        kl_z2 = q.logqoverp(zs2) # (sample_size,)
        kl_grad_part1 = 0.5 * (kl_z1 - kl_z2)[:,None] * sigmoid(torch.abs(phi)) * (zs1 - zs2) # (sample_size, p)
        kl_grad_part2 = q.grad_logq(zs2) # (sample_size, p)
        kl_grad = kl_grad_part1 + kl_grad_part2
        kl = kl_z2

    if kl_reg != 0:
        kl_grad /= N_all
        grad += kl_reg * kl_grad.numpy()
    # scale KL
    kl /= N_all


    return grad, (zs2, f2_result, kl, l0)


def batch_f_pi(zs_indices, 
               xs, ys, 
               xtx, xty,
               Nes_true,
               null_loss=1, full_loss=1, set_null_loss=True, set_full_loss=False,
               max_p_loss=1.0, set_max_p_loss=False, max_p=10, estimate_var_type='separate',
               use_vectorize=True,
               keep_intercept=True,
               intercept_dim=None,
               return_full_beta=False,
               logger=None):
    assert isinstance(zs_indices, torch.Tensor), type(zs_indices)
    assert zs_indices.dtype == torch.bool, zs_indices.dtype
    M, p = zs_indices.shape
    
    if intercept_dim is not None and keep_intercept:
        zs_indices[:,intercept_dim] = 1
    
    if xtx is None or xty is None:
        xtx, xty = precompute(xs, ys)
    
    total_loss_arr = torch.ones(M)
    global_loss_arr = torch.ones(M)
    local_loss_mean_arr = torch.ones(M)
    global_mse_arr = torch.zeros(M)
    local_mse_mean_arr = torch.zeros(M)

    remaining_indices = torch.ones(M).to(torch.bool)
    l0_arr = zs_indices.sum(dim=-1)
    if set_null_loss:
        zs_null_indices = l0_arr==0
        total_loss_arr[zs_null_indices] = null_loss
        
        remaining_indices[zs_full_indices] = False
        _beta_hat_pooled = torch.zeros(p)
    
    if set_max_p_loss:
        zs_max_p_indices = l0_arr>max_p # a length-M tensor of True or False
        total_loss_arr[zs_max_p_indices] = max_p_loss * l0_arr[zs_max_p_indices] / max_p
        
        remaining_indices[zs_max_p_indices] = False
        _beta_hat_pooled = torch.zeros(p)

    if set_full_loss:
        zs_full_indices = l0_arr==p
        total_loss_arr[zs_full_indices] = full_loss
        
        remaining_indices[zs_full_indices] = False
        _beta_hat_pooled = torch.zeros(p)
    
    if remaining_indices.sum() > 0:
        if use_vectorize:
            out = patch_solve_ols(zs_indices[remaining_indices], xs, ys, xtxs=xtx, xtys=xty, 
                                Nes_true=Nes_true, 
                                estimate_var_type=estimate_var_type, 
                                return_full_beta=return_full_beta)
        else:
            out = batch_solve_ols(zs_indices[remaining_indices], xs, ys, xtxs=xtx, xtys=xty,
                                  estimate_var_type=estimate_var_type)
        total_loss, loss_pooled, loss_local,  mse_pooled, mse_local, _beta_hat_pooled, _beta_hat_local = out
        
        total_loss_arr[remaining_indices] = total_loss.cpu()
        global_loss_arr[remaining_indices] = loss_pooled.cpu()
        local_loss_mean_arr[remaining_indices] = loss_local.mean(-1).cpu()
        global_mse_arr[remaining_indices] = mse_pooled.cpu()
        local_mse_mean_arr[remaining_indices] = mse_local.mean(-1).cpu()

    return dict(total_loss=total_loss_arr,
                global_loss=global_loss_arr,
                local_loss_mean=local_loss_mean_arr,
                global_mse=global_mse_arr,
                local_mse_mean=local_mse_mean_arr, 
                beta_hat_pooled=_beta_hat_pooled)


def preprocess_data(xs, ys, cfg, device=torch.device('cpu')):
    # adding intercept if needed
    if cfg.pi.include_intercept:
        if isinstance(xs, torch.Tensor): # (E, n, p)
            E, n, p = xs.shape
            xs = torch.cat([xs, torch.ones(E,n,1)], dim=-1)
        else:
            xs = [torch.cat([xs[i], torch.ones(xs[i].shape[0], 1)], dim=1) for i in range(len(xs))]    
        keep_intercept = cfg.pi.keep_intercept
        intercept_dim = -1
    else:
        keep_intercept = False
        intercept_dim = None

    # vectorize if needed
    if cfg.opt.vectorize:
        xs, ys ,Nes_true = _pad_xs_and_ys(xs, ys)
    else:
        Nes_true = torch.tensor([x.shape[0] for x in xs])
    Ntotal_true = Nes_true.sum()
    
    if isinstance(xs, torch.Tensor):
        xs = xs.to(device)
        ys = ys.to(device)
    else:
        xs = [x.to(device) for x in xs]
        ys = [y.to(device) for y in ys]

    xtx, xty = precompute(xs, ys)
    return xs, ys, xtx, xty, Nes_true, Ntotal_true, keep_intercept, intercept_dim


def get_batch_f_pi_func(xs, ys, xtx, xty, Nes_true, keep_intercept, intercept_dim, cfg, return_full_beta=False):
    p = xs[0].shape[-1]
    Ne_max = Nes_true.max()
    if p > Ne_max:
        if cfg.loss.set_max_p_loss is False:
            raise RuntimeError(f"Must set max_p_loss=True when p={p} > Ne_max={Ne_max}")
        if cfg.loss.max_p is None or cfg.loss.max_p>=Ne_max:
            raise RuntimeError(f"Must set max_p >= p and max_p <Ne_max, when p={p} > Ne_max={Ne_max}, but got max_p={cfg.loss.max_p}")
    
    max_p = cfg.loss.max_p
    if keep_intercept:
        max_p += 1
    
    batch_f_pi_func = partial(batch_f_pi, 
                            xs=xs, 
                            ys=ys, 
                            xtx=xtx, 
                            xty=xty,
                            Nes_true=Nes_true,
                            use_vectorize=cfg.opt.vectorize,
                            null_loss=cfg.loss.null_loss, 
                            full_loss=cfg.loss.full_loss, 
                            set_null_loss=cfg.loss.set_null_loss, 
                            set_full_loss=cfg.loss.set_full_loss,
                            max_p_loss=cfg.loss.max_p_loss,
                            set_max_p_loss=cfg.loss.set_max_p_loss,
                            max_p=max_p, 
                            estimate_var_type=cfg.loss.estimate_var_type,
                            logger=None,
                            keep_intercept=keep_intercept,
                            intercept_dim=intercept_dim,
                            return_full_beta=return_full_beta)
    return batch_f_pi_func


def train(cfg, data, logger, true_coeff=None, init_sigma=None, return_batch_f_pi_func=False):
    
    device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
    
    # assume data does not come with an additional dummmy variable for intercept
    xs = data["xs"]
    ys = data["ys"]
    E = len(xs)
    
    seed = cfg.opt.seed

    M = cfg.opt.M
    niters = cfg.opt.niters
    grad_type = cfg.opt.grad_type
    
    erm_reg = cfg.loss.erm_reg
    l0_reg = cfg.loss.l0_reg
    kl_reg = cfg.loss.kl_reg

    if cfg.use_wandb:
        if cfg.wandb_project is None:
            cfg.wandb_project = cfg.save_dir.split('/')[-1]
        wandb_config = OmegaConf.to_container(cfg, resolve=True)
        wandb.init(project=cfg.wandb_project, 
                   config=wandb_config,
                   name=cfg.wandb_run_name)
        
        feature_dim_to_track = cfg.wandb_feature_dim_to_track

    save_dir = cfg.save_dir
    save_output = cfg.save_phi or cfg.save_phi_trace or cfg.plot_sigma
    if save_output:
        os.makedirs(save_dir, exist_ok=True)
        logger.write(f"\nSaving to directory: {save_dir}\n")
    if cfg.plot_sigma:
        fig_save_dir = os.path.join(save_dir, "figs")
        os.makedirs(fig_save_dir, exist_ok=True)

    #OmegaConf.save(cfg, os.path.join(save_dir, "conf.yaml"))
    
    if cfg.use_wandb:
        logger.write(f"\nwandb run url: {wandb.run.get_url()}\n") 
    logger.flush()

    
    # preprocess data
    xs, ys, xtx, xty, Nes_true, Ntotal_true, keep_intercept, intercept_dim \
        = preprocess_data(xs, ys, cfg, device=device)
    
    ########################
    # Optimization setting #
    ########################

    batch_f_pi_func \
        = get_batch_f_pi_func(xs, ys, xtx, xty, Nes_true, keep_intercept, intercept_dim, cfg, return_full_beta=true_coeff is not None)

    p = xs[0].shape[-1]
    if true_coeff is not None:
        assert true_coeff.shape == (p,), true_coeff.shape    
    
    if cfg.compute_analytical:                
        zs = get_all_zs(p, p_max=cfg.pi.analytical_p_max) # (num_zs, p_max)
        ols_result, log_posterior, posterior = pi_analytical(zs, xs, ys, use_vectorize=cfg.pi.vectorize, 
                                                             include_intercept=cfg.pi.include_intercept, keep_intercept=cfg.pi.keep_intercept)
        analytical_result = dict(ols_result=ols_result, log_posterior=log_posterior, posterior=posterior)
    else:
        analytical_result = None

    if not cfg.fit:
        return dict(analytical=analytical_result)

    
    # discrete variable gradient estimator
    if grad_type == 'u2g':
        grad_func = u2g_grad
    else:
        raise NotImplementedError()

    torch.manual_seed(seed)
    np.random.seed(seed)

    # initialization scheme
    if init_sigma is not None:
        phi = torch.ones(p) * logit(init_sigma, use_numpy=True)
    else:
        assert cfg.opt.init_sigma is not None, "init_sigma must be set in the config file or provided as an argument"
        phi = torch.ones(p) * logit(cfg.opt.init_sigma, use_numpy=True)
    
    q = MeanFieldPosterior(phi)
    sigma = q.sigma
    
    logger.write(f"\nphi init {phi.cpu().numpy()}\nsigma init {sigma.cpu().numpy()}\n")
    logger.flush()
    
    if cfg.save_phi_trace:
        phi_trace = []
        t_trace = []

    ################
    # Optimization #
    ################
    
    time_begin = time.time()
    time_prev = time_begin
    
    if cfg.opt.optimizer == 'sgd':
        optimizer = torch.optim.SGD([q.phi], lr=cfg.opt.lr)
    elif cfg.opt.optimizer == 'adam':
        optimizer = torch.optim.Adam([q.phi], lr=cfg.opt.lr)
    else:
        raise NotImplementedError(f"Optimizer {cfg.opt.optimizer} not implemented")
    
    if cfg.opt.lr_scheduler == 'cyclic':
        lr_scheduler = torch.optim.lr_scheduler.CyclicLR(optimizer, 
                                                        base_lr=cfg.opt.cyclic_config.base_lr,
                                                        max_lr=cfg.opt.cyclic_config.max_lr,
                                                        step_size_up=cfg.opt.cyclic_config.step_size,
                                                        gamma=cfg.opt.cyclic_config.gamma,
                                                        mode=cfg.opt.cyclic_config.type,
                                                        base_momentum=0,
                                                        max_momentum=0)
    elif cfg.opt.lr_scheduler == 'cosine':
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=niters)
    elif cfg.opt.lr_scheduler == 'cosine_restart':
        optimizer.param_groups[0]['lr'] = cfg.opt.cosine_restart_config.max_lr
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=cfg.opt.cosine_restart_config.T0, eta_min=cfg.opt.cosine_restart_config.min_lr)
    elif cfg.opt.lr_scheduler == 'constant':
        lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda epoch: 1)
    else:
        raise NotImplementedError(f"Scheduler {cfg.opt.scheduler} not implemented")
    
    best_phi = None
    best_elbo = -100
    best_loss = None
    best_iter = None
    for iter in range(1, niters+1):
        optimizer.zero_grad()
        
        lr = lr_scheduler.get_last_lr()[0]

        grads, (zs_indices, loss_dict, kl, l0) = grad_func(f=batch_f_pi_func, 
                                               q=q, 
                                               N_all=Ntotal_true, 
                                               l0_reg=l0_reg, kl_reg=kl_reg, erm_reg=erm_reg, 
                                               sample_size=M, 
                                               use_analytic_kl_prob=cfg.loss.use_analytic_kl_prob,
                                               logger=logger)
    
        total_loss_arr = loss_dict["total_loss"].numpy()
        coeff_arr = loss_dict.pop('beta_hat_pooled') # (M', p) where M' is the number of samples that is valid under the prior   
        # reduce the loss and other results to their average values over samples
        loss_dict = {key: val.mean().numpy() for key, val in loss_dict.items()}
        total_loss = loss_dict["total_loss"]
        kl = kl.mean().numpy()
        curr_elbo = -total_loss - kl
        loss_dict['elbo'] = curr_elbo
        l0 = l0.numpy()
        
        if iter == 1:
            if p<=100 and cfg.plot_sigma:
                plot_sigma(sigma, fig_save_dir, title="t=0", save_name=f'sigma_t0.png')
            if cfg.save_phi_trace:
                phi_trace.append(phi.numpy())
                t_trace.append(0)
            
        # Average grads: grads shape: (M, p) -> (p,)
        grad = grads.mean(axis=0)
        grad_std = grads.std(axis=0)
        
        q.set_grad(grad)
        optimizer.step()
        lr_scheduler.step()
        
        sigma = q.sigma
        
        # get top 3 features according to marginal posterior values (sigma)
        top_feature_dim = torch.argsort(sigma, descending=True)[:3].cpu().numpy()
        top_feature_prob = sigma[top_feature_dim].cpu().numpy()

        if curr_elbo >= best_elbo:
            best_elbo = curr_elbo
            best_loss = total_loss
            best_phi = phi
            best_iter = iter
        if curr_elbo > 0.2:
            logger.write(f"\nWARNING: Positive ELBO at t={iter}, curr_elbo={curr_elbo:.4f}")

        if cfg.use_wandb:
            additional_info_dict = {}
            if feature_dim_to_track is not None:
                for feature_dim in feature_dim_to_track:
                    additional_info_dict[f"feature{feature_dim}_prob"] = sigma[feature_dim].cpu().numpy()
            
            # calcualate its difference to the truth
            if true_coeff is not None:
                coeff_rmse = np.linalg.norm(coeff_arr.cpu().numpy() - true_coeff, axis=-1).mean()
                additional_info_dict['coeff_rmse'] = coeff_rmse
                
            wandb.log({'lr': lr, **loss_dict, 'kl':kl, 'l0': l0,
                       'top1_feature_dim': top_feature_dim[0], 'top1_feature_prob': top_feature_prob[0],
                       'top2_feature_dim': top_feature_dim[1], 'top2_feature_prob': top_feature_prob[1],
                        'top3_feature_dim': top_feature_dim[2], 'top3_feature_prob': top_feature_prob[2],
                       'grad_mean': grad.mean(), 'grad_std_mean': grad_std.mean(), 
                       'grad_abs_mean': np.abs(grad).mean(),
                       'best_iter': best_iter, 
                       'best_elbo': best_elbo,
                       'best_loss': best_loss,
                       'time': time.time()-time_begin,
                       **additional_info_dict
                       }, 
                      step=iter)
        
        if (iter % cfg.print_every == 0) or iter == niters:
            time_curr = time.time()
            
            logger.write(f"\n\nt={iter} lr={lr:.4f}")
            logger.write(f"\ntotal loss arr = {total_loss_arr}\n")
            for loss_name, loss_val in loss_dict.items():
                logger.write(f"{loss_name} = {loss_val:.4f}\t")
            logger.write(f"\nkl={kl:.4f} l0={l0:.4f}")
            for idc in range(3):
                logger.write(f"\ntop{idc+1}_feature_dim={top_feature_dim[idc]} top{idc+1}_feature_prob={top_feature_prob[idc]:.4f}")
            logger.write(f"\nTime elapsed: {time_curr - time_prev:.2f} s")        
            logger.flush()
            time_prev = time_curr

        if (iter == 0 or iter%cfg.save_every == 0 or iter == niters):
            if p<=100 and cfg.plot_sigma:
                plot_sigma(sigma, fig_save_dir, title=f"t={iter} total_loss={total_loss:.4f}", save_name=f'sigma_t{iter}.png')
            
            if cfg.save_phi_trace:
                phi_trace.append(phi.numpy())
                t_trace.append(iter)
            
            # update info
            best_sigma = sigmoid(best_phi).cpu().numpy()
            final_sigma = sigmoid(phi).cpu().numpy()
            if keep_intercept:
                best_sigma[intercept_dim] = 1
                final_sigma[intercept_dim] = 1
            optimization_result = dict(best_sigma=best_sigma,  
                                       best_elbo=best_elbo, 
                                       best_loss=best_loss,
                                       best_iter=best_iter,
                                       final_sigma=final_sigma,
                                       final_elbo=curr_elbo, 
                                       final_loss=total_loss, 
                                       final_iter=iter)
            
            if cfg.save_phi:
                np.savez_compressed(os.path.join(save_dir, "phi.npz"), 
                                    **optimization_result)

    logger.write("\n\nFinished Training")
    logger.write(f"\nFinal loss = {total_loss:.4f} at t={iter}")
    logger.write(f"\nFinal ELBO = {curr_elbo:.4f} at t={iter}")
    logger.write(f"\nBest ELBO = {best_elbo:.4f} at t={best_iter}")
    logger.write(f"\nTime elapsed: {time.time()-time_begin:.2f} s")
    logger.flush()

    if cfg.save_phi_trace:
        phi_trace = np.stack(phi_trace)
        t_trace = np.stack(t_trace)
        np.savez_compressed(os.path.join(save_dir, "phi_trace.npz"), phi=phi_trace, t=t_trace)
    
    if save_output:
        logger.write(f"\n\nSaving to directory: {save_dir}")
        logger.flush()
    
    if cfg.use_wandb:
        wandb.finish()
    
    if return_batch_f_pi_func:
        return dict(optimization=optimization_result, analytical=analytical_result, batch_f_pi_func=batch_f_pi_func)
    return dict(optimization=optimization_result, analytical=analytical_result)
    


# TODO: give an option to store sparse betahat or the dense betahat