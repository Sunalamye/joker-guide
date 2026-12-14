"""Joint auxiliary data buffers shared by eager and CUDA-graph PPO updates."""

from __future__ import annotations

import math
import numpy as np
import torch

from joker_env.aux_targets import (
    BlindOutcomeBuffer,
    masked_bce_loss,
    masked_huber_loss,
    score_targets,
)


class JointAuxiliary:
    """Keep labels out of observations and delayed data out of the PPO objective."""

    def __init__(self, args, obs_dim, action_dim, event_fields, device):
        self.args, self.device = args, device
        self.fields = tuple(event_fields)
        self.events = np.zeros(
            (args.n_steps, args.n_envs, len(self.fields)), dtype=np.int64
        )
        size = args.n_steps * args.n_envs
        self.score_target = torch.zeros(size, device=device)
        self.score_valid = torch.zeros(size, device=device, dtype=torch.bool)
        self.last_losses = torch.zeros(2, device=device)
        self.blind_buffer = None
        if args.aux_blind_coef:
            self.blind_buffer = BlindOutcomeBuffer(
                obs_dim,
                action_dim,
                max_pending=args.aux_max_pending,
                max_ready=args.aux_max_ready,
                max_age=args.aux_max_age,
            )
        self.blind_obs = torch.zeros((args.aux_batch_size, obs_dim), device=device)
        self.blind_target = torch.zeros(args.aux_batch_size, device=device)
        self.blind_valid = torch.zeros(
            args.aux_batch_size, dtype=torch.bool, device=device
        )
        self.last_blind_valid = 0
        self.last_blind_age = 0.0
        self.loss_components = {}
        self.last_gradient_diagnostics = None

    def record(self, step, rows, events):
        # Called before another step can overwrite the native reusable buffer.
        self.events[step, rows] = events

    def prepare_rollout(self, observations, actions, policy_version):
        if self.args.aux_score_coef:
            target, valid = score_targets(
                self.events.reshape(-1, len(self.fields)), self.fields
            )
            self.score_target.copy_(torch.as_tensor(target, device=self.device))
            self.score_valid.copy_(torch.as_tensor(valid, device=self.device))
        if self.blind_buffer is not None:
            # One explicit transfer per rollout, not a per-environment GPU sync.
            obs_cpu = observations.detach().cpu().numpy()
            act_cpu = actions.detach().cpu().numpy()
            for step in range(len(self.events)):
                self.blind_buffer.observe(
                    obs_cpu[step],
                    act_cpu[step],
                    self.events[step],
                    self.fields,
                    policy_version=policy_version,
                )

    def prepare_minibatch(self, policy_version):
        if self.blind_buffer is None:
            return
        batch = self.blind_buffer.sample(
            self.args.aux_batch_size, policy_version=policy_version
        )
        self.blind_obs.copy_(torch.as_tensor(batch["obs"], device=self.device))
        self.blind_target.copy_(torch.as_tensor(batch["target"], device=self.device))
        self.blind_valid.copy_(torch.as_tensor(batch["valid"], device=self.device))
        self.last_blind_valid = int(np.asarray(batch["valid"]).sum())
        self.last_blind_age = (
            float(np.asarray(batch["age"])[batch["valid"]].mean())
            if self.last_blind_valid
            else 0.0
        )

    def loss(self, model, features, actions, indices):
        # Zero anchors maintain static graph paths even with no valid targets.
        score_loss = features.new_zeros(())
        blind_loss = features.new_zeros(())
        if self.args.aux_score_coef:
            score_loss = masked_huber_loss(
                model.score_prediction(features, actions),
                self.score_target[indices],
                self.score_valid[indices],
            )
        if self.args.aux_blind_coef:
            blind_loss = masked_bce_loss(
                model.blind_prediction(self.blind_obs),
                self.blind_target,
                self.blind_valid,
            )
        self.last_losses.copy_(torch.stack((score_loss.detach(), blind_loss.detach())))
        if getattr(self.args, "aux_diagnostics_interval", 0):
            self.loss_components = {}
            if self.args.aux_score_coef:
                self.loss_components["score"] = (score_loss, self.args.aux_score_coef)
            if self.args.aux_blind_coef:
                self.loss_components["blind"] = (blind_loss, self.args.aux_blind_coef)
        return (
            self.args.aux_score_coef * score_loss
            + self.args.aux_blind_coef * blind_loss
        )

    def stats(self):
        losses = self.last_losses.detach().cpu().tolist()
        finite = [math.isfinite(value) for value in losses]
        result = {
            "score_loss_last": losses[0] if finite[0] else None,
            "blind_loss_last": losses[1] if finite[1] else None,
            "last_losses_finite": {"score": finite[0], "blind": finite[1]},
            "score_valid": int(self.score_valid.sum().item()),
            "blind_valid_last": self.last_blind_valid,
            "blind_age_last": self.last_blind_age,
            "queue_resume_semantics": "queues_discarded_new_run_namespace",
            "gradient_diagnostics_last": self.last_gradient_diagnostics,
        }
        if self.blind_buffer is not None:
            result["blind_queue"] = self.blind_buffer.stats()
        return result
