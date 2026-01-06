import torch
from tasks.quadratic import QuadraticTask
from optimizers.learned_lstm import LearnedLSTMOptimizer

def meta_train_lstm(
    dim=5,
    steps=30,
    tasks_per_batch=32,
    meta_steps=1500,
    lr=1e-3,
):

    opt_net = LearnedLSTMOptimizer(dim)
    meta_optimizer = torch.optim.Adam(opt_net.parameters(), lr=lr)

    for meta_step in range(meta_steps):
        meta_loss = 0.0

        for _ in range(tasks_per_batch):
            task = QuadraticTask(dim)
            x = torch.randn(dim, requires_grad=True)
            state = opt_net.init_state()

            for _ in range(steps):
                loss = task.loss(x)
                grad = torch.autograd.grad(loss, x, create_graph=True)[0]
                update, state = opt_net(grad, state)
                x = x + update

            meta_loss += task.loss(x)

        meta_loss /= tasks_per_batch

        meta_optimizer.zero_grad()
        meta_loss.backward()
        meta_optimizer.step()

        if meta_step % 100 == 0:
            print(f"[Meta step {meta_step}] loss = {meta_loss.item():.4f}")

    return opt_net
