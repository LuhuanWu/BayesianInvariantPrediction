import torch
import numpy as np


def data_gen(cfg, use_numpy=True):
    data_gen_type = cfg.data_gen_type

    if data_gen_type == 2:
        return data_gen2(cfg, use_numpy=use_numpy)
    elif data_gen_type == 'high_d':
        
        return data_gen_high_d(cfg, use_numpy=use_numpy)
    
    assert data_gen_type == 1, data_gen_type
 
    E = 2
    p = 2
    np.random.seed(42)
    
    N = cfg.N_e

    x1 = np.random.randn(E*N) * 10

    # generate bernoulli variable based on sigmoid(x1)
    beta = 0.5
    ys = np.random.binomial(1, 1/(1+np.exp(-beta*x1)))
    
    x2_e1 = ys[:N] + np.random.randn(N)
    x2_e2 = -5*ys[N:] + np.random.randn(N)
    x2 = np.concatenate([x2_e1, x2_e2])
    
    xs = np.stack([x1, x2], axis=1)
    xs = xs.reshape(E, N, p)
    ys = ys.reshape(E, N)
    
    if use_numpy:
        beta = np.array([beta, 0])
        return xs, ys, beta
    
    beta = torch.tensor([beta, 0])
    
    return torch.tensor(xs), torch.tensor(ys), beta




def data_gen2(cfg, use_numpy=True):
    N = cfg.N_e

    E = 2
    p = 4
    us = torch.randn(E, N, p+1)
    x1 = us[...,0]
    

    x2 = torch.sin(x1[0]) + us[...,1] 
    x3 = torch.cos(x1[1]) + us[...,2]
     
    beta = torch.tensor([3,2,-0.5]) 
    logits = beta[0]*x1 + beta[1] *x2  + beta[2] * x3
    
    #ys = 3*x1 + 2 *x2 - 0.5 * x3 + us[...,12]
        
    probs = torch.sigmoid(logits)
    ys = torch.bernoulli(probs)
    
    
    x4_e1 = us[0, :, 3]
    x4_e2 = us[1, :, 3]**2 - 1
    x4 = torch.stack([x4_e1, x4_e2], dim=0)
    
    
    x5_e1 = ys[0] + x4_e1 + x2[0] + np.random.randn(N)
    x5_e2 = -5*ys[1] + x4_e2 + x2[1] + np.random.randn(N)
    x5 = torch.stack([x5_e1, x5_e2], dim=0)
    
    remaining_x_dim = 6
    some_x_and_y = torch.stack([x1, x2, x3, x4, ys], dim=-1)
    As = torch.randn(E, some_x_and_y.shape[-1], remaining_x_dim) * 2
    
    remaining_xs = some_x_and_y @ As # (E, N, )

    xs = torch.stack([x1, x2, x3, x4, x5], dim=-1)
    xs = torch.cat([xs, remaining_xs], dim=-1)
    
    beta = torch.cat([beta, torch.zeros(xs.shape[-1] - len(beta))])
    
    if use_numpy:
        return xs.numpy(), ys.numpy(), beta.numpy()
   
    return xs, ys, beta



def data_gen_high_d(cfg, use_numpy=True):
    
    #N, E, p1, p2, use_numpy=True, add_noise_to_logits=False, option=1, return_As=False
    N = cfg.N_e
    E = cfg.E
    p1 = cfg.p1
    p2 = cfg.p2
    option = cfg.option 
    add_noise_to_logits = cfg.get("add_noise_to_logits", False)
    return_As = cfg.get("return_As", False)
    
    p = p1 + p2
    
    us = torch.randn(E, N, p+1)
    
    # generate random matrix
    A_causal = torch.randn(E, N, p1, p1)
    epsilon = torch.randn(E, N, p1, 1)
    x_causal = us[..., :p1] + (A_causal @ epsilon).squeeze(-1) # (E, N, p1)
    
    # fix the beta vlue random seed from others
    torch.manual_seed(0)
    beta_up = 1
    beta_low = 0.5
    beta = torch.rand(p1) * (beta_up - beta_low) + beta_low
    beta_sign = torch.bernoulli(0.5*torch.ones(p1)) * 2 -1
    beta = beta * beta_sign  # (p1,)
    
    logits = torch.sum(x_causal * beta, dim=-1) # (E, N)
    if add_noise_to_logits:
        logits += us[...,-1]
        
    probs = torch.sigmoid(logits)
    ys = torch.bernoulli(probs)

    x_causal_and_y = torch.cat([x_causal, ys.unsqueeze(-1)], dim=-1) # (E, N, p1+1)
    
    # option1: when E -> \infty, the all-covariate beta result seems to be up to a constant to beta
    if option == 1:
        As_remaining = torch.randn(E, p1+1, p2) * 5 + 5
    
    # option2: for some environment, As are mostly positive, and for sample environments, As are mostly negative
    # In this case, when E -> \infty, the loss is big. However the global model learns a coefficient close to beta, but still yields a high loss
    elif option == 2:
        As_remaining = torch.randn(E, p1+1, p2) * 5
        As_remaining[:int(E/4)] = torch.abs(As_remaining[:int(E/4)])
        As_remaining[int(E/4):] = -torch.abs(As_remaining[int(E/4):]) - 10
        
    elif option == 3:
         As_remaining = torch.randn(E, p1+1, p2)
    
    #As_remaining = torch.randn(E, p1+1, p2)
    #As_remaining = torch.randn(E, p1+1, p2) * 2 + 1
    #As_remaining = torch.rand(E, p1+1, p2) * 2 -1
    
    # (E, n, p1+1) * (E, p1+1, p2) -> (E, N, p2)
    x_remaining = x_causal_and_y @ As_remaining + us[...,p1:p]# (E, N, p2)

    xs = torch.cat([x_causal, x_remaining], dim=-1)
    
    beta = torch.cat([beta, torch.zeros(p2)])
   
    if use_numpy:
        if return_As:
            return xs.numpy(), ys.numpy(), beta.numpy(), As_remaining.numpy()
        return xs.numpy(), ys.numpy(), beta.numpy()
    if return_As:
        return xs, ys, beta, As_remaining
    return xs, ys, beta, As_remaining

