import torch
import torch.nn as nn
from optimizers.learned_lstm import LearnedLSTMOptimizer

def meta_train4(
    dim=5,
    inner_steps=10,
    tasks_per_meta=5,
    meta_steps=800,
    lr=1e-3,
):

    param_dim = dim * dim + dim

    opt_net = LearnedLSTMOptimizer(param_dim)
    meta_opt = torch.optim.Adam(opt_net.parameters(), lr=lr)

    for meta_step in range(meta_steps):

    
        opt_state = opt_net.init_state()

        task_losses = []

        for _ in range(tasks_per_meta):
      
            A = torch.randn(dim, dim)
            x = torch.randn(dim)
            y = A @ x

       
            theta = torch.randn(param_dim, requires_grad=True)

      
            for _ in range(inner_steps):
                W = theta[: dim * dim].view(dim, dim)
                b = theta[dim * dim :]

                y_hat = W @ x + b
                loss = (y_hat - y).pow(2).mean()
                task_losses.append(loss)

                grad = torch.autograd.grad(loss, theta, create_graph=True)[0]
                grad = grad / (grad.norm() + 1e-8)

                update, opt_state = opt_net(grad, opt_state)

             
                theta = (theta + update).detach().requires_grad_(True)

      
        meta_loss = torch.stack(task_losses).mean()
        meta_opt.zero_grad()
        meta_loss.backward()
        meta_opt.step()

        if meta_step % 100 == 0:
            print(f"[Meta {meta_step}] meta-loss = {meta_loss.item():.4f}")

    return opt_net
