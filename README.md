Nested Learning: Learning-to-Learn with Neural Optimizers
Overview

This project is a from-scratch replication and exploration of Google’s Nested Learning idea.
Instead of focusing on benchmark performance, the goal here was to understand how learning rules themselves can be learned, when they matter, and when they don’t.

I implemented the framework progressively in phases, starting from simple learned optimizers and gradually moving toward multi-timescale learning under non-stationary tasks.
The emphasis throughout the project is on learning dynamics, failure modes, and conceptual correctness, not on outperforming standard optimizers.

This project was built as a learning exercise, and many of the results are intentionally small-scale and noisy — which turned out to be an important insight in itself.

Motivation

Most machine learning systems rely on hand-designed optimization rules such as SGD or Adam.
These rules work extremely well for stationary objectives but make strong assumptions:

The loss landscape is fixed

Learning dynamics do not need to adapt

The optimizer itself does not learn

The Nested Learning paper asks a deeper question:

Can we learn the learning process itself?

This project explores that question by gradually replacing fixed optimization rules with neural optimizers and studying when this extra complexity actually becomes meaningful.


Project Structure:

-------------------------------------------------------------------
optimizers/
  learned_mlp.py        # Stateless learned optimizer
  learned_lstm.py       # Stateful (memory-based) learned optimizer

tasks/
  quadratic.py          # Simple quadratic task

training/
  meta_train_phase1.py
  meta_train_phase2.py
  meta_train_phase3.py
  meta_train_phase4.py
  meta_train_phase5.py

notebooks/
  phase1.ipynb
  phase2.ipynb
  phase3.ipynb
  phase4.ipynb
  phase5.ipynb
  
-------------------------------------------------------------------

Each phase has:

a standalone meta-training script

a corresponding notebook used for experimentation and visualization

The notebooks are meant to be read sequentially.

Phases and What I Learned
Phase 1 — Learned Optimizers Exist

What I did

Replaced SGD with a small MLP that directly outputs parameter updates

Optimized a simple quadratic objective

Key takeaway

Learned optimizers can exist, but this alone does not make them better than SGD.

This phase is best understood as an existence proof, not a performance result.

Phase 2 — Memory Matters in Optimization

What I changed

Replaced the MLP optimizer with an LSTM-based optimizer

Allowed the optimizer to maintain hidden state across update steps

Key takeaway

Optimization is a temporal process, and memory allows optimizers to reason over trajectories rather than individual gradients.

This phase made it clear why stateless update rules are limited.

Phase 3 — Learning to Train a Model

Major conceptual shift

Moved from optimizing a parameter vector directly

Introduced a regression model whose parameters are trained by the learned optimizer

Why this matters
At this point, loss is no longer a direct function of parameters.
The optimizer must now train a model, not just move a point in parameter space.

Key takeaway

This is the first phase where “learning-to-learn” genuinely begins.

Phase 4 — Learning Across Tasks (Nested Learning)

What changed

The learner resets every task

The optimizer’s hidden state persists across tasks

This introduces multiple learning timescales:

fast learning (learner)

slower adaptation (optimizer)

Key takeaway

Learning rules themselves can adapt across tasks, but this makes training noisier and harder to evaluate.

At small scale, Phase-4 does not look impressive — which is expected.

Phase 5 — Non-Stationary Regime Switching

Final extension

Introduced tasks where the underlying data-generating process changes mid-episode

Trained the optimizer explicitly under these regime shifts

Important observation

Phase-4 and Phase-5 do not guarantee better performance at small scale.

Instead, they enable a capability:

the ability for learning rules to adapt under non-stationarity

This phase made it clear that Nested Learning is primarily a structural idea, not a shortcut to better metrics.

Key Observations

Learned optimizers do not consistently outperform SGD

Memory and nesting only become useful under specific conditions

Non-stationarity is the main motivation for nested learning

At small scale, results are noisy and often inconclusive — this is expected

The most valuable insight comes from understanding why results look underwhelming

Limitations

This project is intentionally small-scale.

No claims of state-of-the-art performance

High variance due to limited compute

Results are qualitative rather than benchmark-driven

These limitations are not accidental — they reflect the goal of understanding learning dynamics, not winning leaderboards.

Conclusion

This project helped me understand that Nested Learning is not about replacing SGD everywhere.
It is about when and why learning rules themselves should adapt.

At small scale, nested learning often looks unimpressive.
At larger scale or under non-stationary conditions, it becomes conceptually necessary.

The main takeaway is that learning systems should be evaluated by their behavior and adaptability, not just by loss curves.

How to Read This Repo

Start with phase1.ipynb and proceed sequentially

Treat plots as diagnostic tools, not benchmarks

Focus on why behavior changes across phases

Final Note

This project was built as a learning exercise rather than a polished product.
Many results raised more questions than answers — which is exactly what I was aiming for.