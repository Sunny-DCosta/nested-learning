import torch
import torch.nn as nn
from optimizers.learned_lstm import  LearnedLSTMOptimizer


def meta_train5(
    dim=5,
    episode_length=40,
    switch_step=20,
    tasks_per_meta=4,
    meta_steps=3000,
    lr=1e-3
):
    param_dim = dim * dim + dim
    opt_net = LearnedLSTMOptimizer(param_dim)
    meta_opt = torch.optim.Adam(opt_net.parameters(), lr=lr)

    for meta_step in range(meta_steps):

        episode_losses = []

        for _ in range(tasks_per_meta):


            opt_state = opt_net.init_state()


            theta = torch.randn(param_dim, requires_grad=True)


            A1 = torch.randn(dim, dim)
            A2 = torch.randn(dim, dim)

            for t in range(episode_length):

                A = A1 if t < switch_step else A2

                x = torch.randn(dim)
                y = A @ x

                W = theta[: dim * dim].view(dim, dim)
                b = theta[dim * dim :]

                y_hat = W @ x + b
                loss = (y_hat - y).pow(2).mean()
                episode_losses.append(loss)

                grad = torch.autograd.grad(loss, theta, create_graph=True)[0]
                grad = grad / (grad.norm() + 1e-8)

                update, opt_state = opt_net(grad, opt_state)
                theta = (theta + update).detach().requires_grad_(True)

        meta_loss = torch.stack(episode_losses).mean()

        meta_opt.zero_grad()
        meta_loss.backward()
        meta_opt.step()

        if meta_step % 200 == 0:
            print(f"[Meta {meta_step}] meta-loss = {meta_loss.item():.4f}")

    return opt_net

