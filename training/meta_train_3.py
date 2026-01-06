import torch
import torch.nn as nn
from optimizers.learned_lstm import LearnedLSTMOptimizer


def meta_train3(
    dim=5,
    inner_steps=10,
    meta_steps=1000,
    lr=1e-3,
):

    param_dim = dim * dim + dim

    opt_net = LearnedLSTMOptimizer(param_dim)
    meta_optimizer = torch.optim.Adam(opt_net.parameters(), lr=lr)

    for meta_step in range(meta_steps):
  
        A = torch.randn(dim, dim)
        x = torch.randn(dim)
        y = A @ x

     
        theta = torch.randn(param_dim, requires_grad=True)
        state = opt_net.init_state()

        losses = []

        for _ in range(inner_steps):
   
            W = theta[: dim * dim].view(dim, dim)
            b = theta[dim * dim :]

          
            y_hat = W @ x + b
            loss = torch.mean((y_hat - y) ** 2)
            losses.append(loss)

   
            grad = torch.autograd.grad(loss, theta, create_graph=True)[0]
            grad = grad / (grad.norm() + 1e-8)

         
            update, state = opt_net(grad, state)

       
            theta = (theta + update).detach().requires_grad_(True)

        meta_loss = torch.stack(losses).mean()

        meta_optimizer.zero_grad()
        meta_loss.backward()
        meta_optimizer.step()

        if meta_step % 100 == 0:
            print(f"[Meta step {meta_step}] meta-loss = {meta_loss.item():.4f}")

    return opt_net
