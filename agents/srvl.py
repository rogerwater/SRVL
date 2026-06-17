import torch
import math
import numpy as np
import hydra
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, resnet34, resnet50, ResNet18_Weights
import torchvision
from torchvision import transforms
import sys

sys.path.append("..")
import utils


class ActionMasking(nn.Module):
    """Action Dimension Attention Mask
    
    This module is responsible for generating attention weights for different action dimensions,
    implementing "soft" action masking or focusing.
    It supports both dimension-level attention and group-level attention.
    """
    def __init__(self, feature_dim, action_dim, hidden_dim=128, use_groups=False, group_sizes=None):
        super(ActionMasking, self).__init__()
        self.use_groups = use_groups
        self.group_sizes = group_sizes
        
        # If using group-level attention, output dimension is the number of groups, otherwise it's the action dimension
        output_dim = len(group_sizes) if use_groups else action_dim
        
        # Attention mask generation network
        self.mask_net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, output_dim),
            nn.Sigmoid()  # Use Sigmoid to ensure output is in the range [0,1]
        )
        
    def forward(self, features, raw_action, temp=1.0):
        """
        Args:
            features: Input features with shape [batch_size, feature_dim]
            raw_action: Raw actions with shape [batch_size, action_dim]
            temp: Temperature parameter for attention smoothing
            
        Returns:
            masked_action: Actions modulated by the attention mask
            attention_weights: Attention weights
        """
        # Generate attention mask weights
        x = features
        for i, layer in enumerate(self.mask_net[:-1]):  # All layers except the last sigmoid
            x = layer(x)
        
        # Apply temperature before the final sigmoid
        attention_weights_raw = torch.sigmoid(x / temp)
        
        # If using group-level attention, expand group attention to corresponding action dimensions
        if self.use_groups and self.group_sizes is not None:
            expanded_weights = []
            for i, size in enumerate(self.group_sizes):
                group_weight = attention_weights_raw[:, i:i+1].expand(-1, size)
                expanded_weights.append(group_weight)
            attention_weights_expanded = torch.cat(expanded_weights, dim=1) # (bs, action_dim)
        else:
            attention_weights_expanded = attention_weights_raw
            
        # Apply attention mask to raw actions
        masked_action = raw_action * attention_weights_expanded
        
        return masked_action, attention_weights_raw


class RandomShiftsAug(nn.Module):
    def __init__(self, pad):
        super().__init__()
        self.pad = pad

    def forward(self, x):
        n, c, h, w = x.size()
        assert h == w
        padding = tuple([self.pad] * 4)
        x = F.pad(x, padding, 'replicate')
        eps = 1.0 / (h + 2 * self.pad)
        arange = torch.linspace(-1.0 + eps,
                                1.0 - eps,
                                h + 2 * self.pad,
                                device=x.device,
                                dtype=x.dtype)[:h]
        arange = arange.unsqueeze(0).repeat(h, 1).unsqueeze(2)
        base_grid = torch.cat([arange, arange.transpose(1, 0)], dim=2)
        base_grid = base_grid.unsqueeze(0).repeat(n, 1, 1, 1)

        shift = torch.randint(0,
                              2 * self.pad + 1,
                              size=(n, 1, 1, 2),
                              device=x.device,
                              dtype=x.dtype)
        shift *= 2.0 / (h + 2 * self.pad)

        grid = base_grid + shift
        return F.grid_sample(x,
                             grid,
                             padding_mode='zeros',
                             align_corners=False)


class Encoder(nn.Module):
    def __init__(self, obs_shape):
        super().__init__()

        assert len(obs_shape) == 3
        self.repr_dim = 32 * 35 * 35

        self.convnet = nn.Sequential(nn.Conv2d(obs_shape[0], 32, 3, stride=2),
                                     nn.ReLU(), nn.Conv2d(32, 32, 3, stride=1),
                                     nn.ReLU(), nn.Conv2d(32, 32, 3, stride=1),
                                     nn.ReLU(), nn.Conv2d(32, 32, 3, stride=1),
                                     nn.ReLU())

        self.apply(utils.weight_init)

    def forward(self, obs):
        obs = obs / 255.0 - 0.5
        h = self.convnet(obs)
        h = h.view(h.shape[0], -1)
        return h


class ResEncoder(nn.Module):
    def __init__(self):
        super(ResEncoder, self).__init__()
        self.model = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224)
        ])
        
        for param in self.model.parameters():
            param.requires_grad = False
        
        self.num_ftrs = self.model.fc.in_features
        self.model.fc = nn.Identity()
        self.repr_dim = 1024
        self.image_channel = 3
        x = torch.randn([32] + [9, 84, 84])
        with torch.no_grad():
            out_shape = self.forward_conv(x).shape
        
        self.out_dim = out_shape[1]
        self.fc = nn.Linear(self.out_dim, self.repr_dim)
        self.ln = nn.LayerNorm(self.repr_dim)
        
        # Initialization
        nn.init.orthogonal_(self.fc.weight.data)
        self.fc.bias.data.fill_(0.0)
    
    @torch.no_grad()
    def forward_conv(self, obs, flatten=True):
        obs = obs / 255.0 - 0.5
        time_step = obs.shape[1] // self.image_channel
        obs = obs.view(obs.shape[0], time_step, self.image_channel,
                       obs.shape[-2], obs.shape[-1])
        obs = obs.view(obs.shape[0] * time_step, self.image_channel,
                       obs.shape[-2], obs.shape[-1])
        
        for name, module in self.model._modules.items():
            obs = module(obs)
            if name == 'layer2':
                break
        
        conv = obs.view(obs.size(0) // time_step, time_step,
                        obs.size(1), obs.size(2), obs.size(3))
        conv_current = conv[:, 1:, :, :, :]
        conv_prev = conv_current - conv[:, :time_step - 1, :, :, :].detach()
        conv = torch.cat([conv_current, conv_prev], axis=1)
        conv = conv.view(conv.size(0), conv.size(1) * conv.size(2),
                         conv.size(3), conv.size(4))
        
        if flatten:
            conv = conv.view(conv.size(0), -1)
            
        return conv
    
    def forward(self, obs):
        conv = self.forward_conv(obs)
        out = self.fc(conv)
        out = self.ln(out)
        
        return out     


class Actor(nn.Module):
    def __init__(self, repr_dim, action_shape, feature_dim, hidden_dim,
                 use_action_mask=True, action_mask_group_sizes=None):
        super().__init__()

        self.trunk = nn.Sequential(nn.Linear(repr_dim, feature_dim),
                                   nn.LayerNorm(feature_dim), nn.Tanh())
        
        # MLP for policy network
        self.policy_mlp = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True)
        )
        
        # Output layer for actions
        self.action_out = nn.Linear(hidden_dim, action_shape[0])
        
        # Add action dimension attention mask
        self.use_action_mask = use_action_mask
        if use_action_mask:
            if action_mask_group_sizes is None:
                if action_shape[0] > 6:
                    # Default for the manipulator variant: thrust(3), torque(3), arm joints.
                    action_mask_group_sizes = [3, 3, action_shape[0] - 6]
                else:
                    action_mask_group_sizes = [1] * action_shape[0]
            self.action_groups = [int(size) for size in action_mask_group_sizes if int(size) > 0]
            if sum(self.action_groups) != action_shape[0]:
                raise ValueError(
                    f'action_mask_group_sizes must sum to action_dim={action_shape[0]}, '
                    f'got {self.action_groups}'
                )
            self.action_mask = ActionMasking(
                feature_dim=feature_dim, 
                action_dim=action_shape[0],
                hidden_dim=hidden_dim,
                use_groups=True,  # Use group-level attention
                group_sizes=self.action_groups
            )
        
        # Add attention temperature parameter
        self.attention_temp = 1.0

        self.apply(utils.weight_init)

    def forward(self, obs, std):
        h = self.trunk(obs)
        
        # Save original features for action mask generation
        h_features = h
        
        # Pass through policy network
        h_policy = self.policy_mlp(h)
        
        # Generate raw actions
        mu = self.action_out(h_policy)
        mu = torch.tanh(mu)
        
        attention_weights = None
        # Apply action dimension attention mask
        if self.use_action_mask:
            # Generate action mask based on visual features and apply it
            masked_mu, attention_weights = self.action_mask(h_features, mu, self.attention_temp)
            mu = masked_mu
        
        std = torch.ones_like(mu) * std
        dist = utils.TruncatedNormal(mu, std)
        
        if self.use_action_mask:
            
            # Return attention weights along with the distribution
            return dist, attention_weights
        return dist


class Critic(nn.Module):
    def __init__(self, repr_dim, action_shape, feature_dim, hidden_dim):
        super().__init__()

        self.trunk = nn.Sequential(nn.Linear(repr_dim, feature_dim),
                                   nn.LayerNorm(feature_dim), nn.Tanh())

        self.Q1 = nn.Sequential(
            nn.Linear(feature_dim + action_shape[0], hidden_dim),
            nn.ReLU(inplace=True), nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True), nn.Linear(hidden_dim, 1))

        self.Q2 = nn.Sequential(
            nn.Linear(feature_dim + action_shape[0], hidden_dim),
            nn.ReLU(inplace=True), nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True), nn.Linear(hidden_dim, 1))

        self.apply(utils.weight_init)

    def forward(self, obs, action):
        h = self.trunk(obs)
        h_action = torch.cat([h, action], dim=-1)
        q1 = self.Q1(h_action)
        q2 = self.Q2(h_action)

        return q1, q2


class VNetwork(nn.Module):
    def __init__(self, repr_dim, feature_dim, hidden_dim):
        super().__init__()

        self.trunk = nn.Sequential(nn.Linear(repr_dim, feature_dim),
                                   nn.LayerNorm(feature_dim), nn.Tanh())

        self.V = nn.Sequential(nn.Linear(feature_dim, hidden_dim),
                               nn.ReLU(inplace=True),
                               nn.Linear(hidden_dim, hidden_dim),
                               nn.ReLU(inplace=True), nn.Linear(hidden_dim, 1))

        self.apply(utils.weight_init)

    def forward(self, obs):
        h = self.trunk(obs)
        v = self.V(h)
        return v


class SRVLAgent:
    def __init__(self, obs_shape, action_shape, device, lr, feature_dim,
                 hidden_dim, critic_target_tau, dormant_threshold,
                 target_dormant_ratio, dormant_temp, target_lambda,
                 lambda_temp, dormant_perturb_interval, min_perturb_factor,
                 max_perturb_factor, perturb_rate, num_expl_steps, stddev_type,
                 stddev_schedule, stddev_clip, expectile, use_tb,
                 lambda_consistency, lambda_q_supervision, 
                 attention_temp=1.0, 
                 use_action_mask=True,
                 action_mask_group_sizes=None,
                 use_progressive_weights=True, warmup_steps=10000,
                 encoder_type='temporal_cnn'):
        self.device = device
        self.critic_target_tau = critic_target_tau
        self.use_tb = use_tb
        self.num_expl_steps = num_expl_steps
        self.stddev_type = stddev_type
        self.stddev_schedule = stddev_schedule
        self.stddev_clip = stddev_clip
        self.dormant_threshold = dormant_threshold
        self.target_dormant_ratio = target_dormant_ratio
        self.dormant_temp = dormant_temp
        self.target_lambda = target_lambda
        self.lambda_temp = lambda_temp
        self.dormant_ratio = 1
        self.dormant_perturb_interval = dormant_perturb_interval
        self.min_perturb_factor = min_perturb_factor
        self.max_perturb_factor = max_perturb_factor
        self.perturb_rate = perturb_rate
        self.expectile = expectile
        self.awaken_step = None
        
        # Hyperparameters for lambda consistency and Q supervision
        self.lambda_consistency = lambda_consistency
        self.lambda_q_supervision = lambda_q_supervision
        self.use_action_mask = use_action_mask
        self.action_mask_group_sizes = action_mask_group_sizes
        
        # New stability parameters
        self.attention_temp = attention_temp
        self.use_progressive_weights = use_progressive_weights
        self.warmup_steps = warmup_steps
        self.encoder_type = encoder_type

        # models
        if encoder_type == 'resnet':
            self.encoder = ResEncoder().to(device)
        elif encoder_type == 'basic_cnn':
            self.encoder = Encoder(obs_shape).to(device)
        else:
            raise ValueError(f"Unknown encoder_type: {encoder_type}. "
                           f"Supported types: ['resnet', 'basic_cnn']")
        self.actor = Actor(self.encoder.repr_dim, action_shape, feature_dim,
                           hidden_dim, use_action_mask=self.use_action_mask,
                           action_mask_group_sizes=self.action_mask_group_sizes).to(device)
        # Set attention temperature
        if hasattr(self.actor, 'attention_temp'):
            self.actor.attention_temp = self.attention_temp
        self.value_predictor = VNetwork(self.encoder.repr_dim, feature_dim,
                                        hidden_dim).to(device)
        self.critic = Critic(self.encoder.repr_dim, action_shape, feature_dim,
                             hidden_dim).to(device)
        
        # Initialize attribute to store the last attention weights
        self.last_attention_weights = None
        self.critic_target = Critic(self.encoder.repr_dim, action_shape,
                                    feature_dim, hidden_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        # optimizers
        self.encoder_opt = torch.optim.Adam(self.encoder.parameters(), lr=lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.predictor_opt = torch.optim.Adam(
            self.value_predictor.parameters(), lr=lr)

        # data augmentation
        self.aug = RandomShiftsAug(pad=4)
        self.aug.to(self.device)

        self.train()
        self.critic_target.train()

    @property
    def dormant_stddev(self):
        return 1 / (1 +
                    math.exp(-self.dormant_temp *
                             (self.dormant_ratio - self.target_dormant_ratio)))

    def stddev(self, step):
        if self.stddev_type == "max" or self.stddev_type == "linear":
            return max(utils.schedule(self.stddev_schedule, step), 0.1)
        elif self.stddev_type == "dormant":
            return self.dormant_stddev
        elif self.stddev_type == "awake":
            if self.awaken_step == None:
                return self.dormant_stddev
            else:
                return max(
                    self.dormant_stddev,
                    utils.schedule(self.stddev_schedule,
                                   step - self.awaken_step))
        else:
            raise NotImplementedError(self.stddev_type)

    def perturb_factor(self, step):
        return min(max(self.min_perturb_factor, 1 - self.perturb_rate * self.dormant_ratio), self.max_perturb_factor)

    @property
    def lambda_(self):
        return self.target_lambda / (
            1 + math.exp(self.lambda_temp *
                         (self.dormant_ratio - self.target_dormant_ratio)))

    def train(self, training=True):
        self.training = training
        self.encoder.train(training)
        self.actor.train(training)
        self.critic.train(training)
        self.value_predictor.train(training)

    def act(self, obs, step, eval_mode):
        obs = torch.as_tensor(obs, device=self.device)
        obs = self.encoder(obs.unsqueeze(0))
        
        # Handle output with or without attention weights
        actor_output = self.actor(obs, self.stddev(step))
        
        if isinstance(actor_output, tuple):
            dist, attention_weights = actor_output
            # Save attention weights for later analysis or visualization
            self.last_attention_weights = attention_weights.detach().cpu().numpy()[0]
        else:
            dist = actor_output
        
        if eval_mode:
            action = dist.mean
        else:
            action = dist.sample(clip=None)
            if step < self.num_expl_steps:
                action.uniform_(-1.0, 1.0)
        return action.detach().cpu().numpy()[0]

    def calculate_q_contribution_labels(self, obs_feat, action):
        with torch.enable_grad():
            action.requires_grad_(True)
            
            q1, q2 = self.critic(obs_feat, action)
            q_value = torch.min(q1, q2)
            
            # Calculate the gradients of Q with respect to the action
            grad_q_a, = torch.autograd.grad(
                outputs=q_value.sum(),
                inputs=action,
                create_graph=False,
                retain_graph=False
            )
        
        # Calculate the Q contribution labels
        abs_grad = torch.abs(grad_q_a).detach()
        
        # If use group attention, sum the contributions for each group
        if self.actor.use_action_mask and self.actor.action_mask.use_groups:
            group_sizes = self.actor.action_groups
            grouped_abs_grad = []
            start_idx = 0
            
            for size in group_sizes:
                end_idx = start_idx + size
                group_contribution = abs_grad[:, start_idx:end_idx].sum(dim=1, keepdim=True)
                grouped_abs_grad.append(group_contribution)
                start_idx = end_idx
            pseudo_labels = torch.cat(grouped_abs_grad, dim=1)
        else:
            pseudo_labels = abs_grad
        
        # Normalize the pseudo labels to [0, 1] to match the sigmoid output of the action mask
        batch_size = pseudo_labels.shape[0]
        min_vals = torch.min(pseudo_labels, dim=1, keepdim=True)[0].expand(batch_size, pseudo_labels.shape[1])
        max_vals = torch.max(pseudo_labels, dim=1, keepdim=True)[0].expand(batch_size, pseudo_labels.shape[1])
        
        range_vals = max_vals - min_vals
        range_vals[range_vals == 0] = 1.0  # Avoid division by zero
        
        normalized_labels = (pseudo_labels - min_vals) / range_vals
        
        return normalized_labels
    
    def update_predictor(self, obs, action):
        metrics = dict()

        Q1, Q2 = self.critic(obs, action)
        Q = torch.min(Q1, Q2)
        V = self.value_predictor(obs)
        vf_err = V - Q
        vf_sign = (vf_err > 0).float()
        vf_weight = (1 - vf_sign) * self.expectile + vf_sign * (1 -
                                                                self.expectile)
        predictor_loss = (vf_weight * (vf_err**2)).mean()

        if self.use_tb:
            metrics['predictor_loss'] = predictor_loss.item()

        self.predictor_opt.zero_grad(set_to_none=True)
        predictor_loss.backward()
        self.predictor_opt.step()

        return metrics

    def update_critic(self, obs, action, reward, discount, next_obs, step):
        metrics = dict()

        with torch.no_grad():
            actor_output = self.actor(next_obs, self.stddev(step))
            
            if isinstance(actor_output, tuple):
                dist, _ = actor_output
            else:
                dist = actor_output
                
            next_action = dist.sample(clip=self.stddev_clip)
            target_Q1, target_Q2 = self.critic_target(next_obs, next_action)
            target_V_explore = torch.min(target_Q1, target_Q2)
            target_V_exploit = self.value_predictor(next_obs)
            target_V = self.lambda_ * target_V_exploit + (
                1 - self.lambda_) * target_V_explore
            target_Q = reward + (discount * target_V)

        Q1, Q2 = self.critic(obs, action)
        critic_loss = F.mse_loss(Q1, target_Q) + F.mse_loss(Q2, target_Q)

        if self.use_tb:
            metrics['critic_target_q'] = target_Q.mean().item()
            metrics['critic_q1'] = Q1.mean().item()
            metrics['critic_q2'] = Q2.mean().item()
            metrics['critic_loss'] = critic_loss.item()

        # optimize encoder and critic
        self.encoder_opt.zero_grad(set_to_none=True)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        
        self.critic_opt.step()
        self.encoder_opt.step()

        return metrics

    def update_actor(self, obs_raw_feat, obs_aug_feat, buffer_action, step):
        metrics = dict()
        
        # Calculate progressive weights
        if hasattr(self, 'use_progressive_weights') and self.use_progressive_weights:
            if step < self.warmup_steps:
                lambda_consistency_actual = 0.0
                lambda_q_supervision_actual = 0.0
            else:
                progress = min(1.0, (step - self.warmup_steps) / (1000000 - self.warmup_steps))
                lambda_consistency_actual = self.lambda_consistency * progress
                lambda_q_supervision_actual = self.lambda_q_supervision * progress
        else:
            lambda_consistency_actual = self.lambda_consistency
            lambda_q_supervision_actual = self.lambda_q_supervision
        
        # Calculate actor losses
        # 1. Actor main loss
        std = self.stddev(step)
        actor_output = self.actor(obs_aug_feat, std)
        if isinstance(actor_output, tuple):
            dist, _ = actor_output
        else:
            dist = actor_output
            
        action = dist.sample(clip=self.stddev_clip)
        log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)
        Q1, Q2 = self.critic(obs_aug_feat, action)
        Q = torch.min(Q1, Q2)

        actor_loss = -Q.mean()
        
        # 2. Additional losses
        L_mask_consistency = torch.tensor(0.0, device=self.device)
        L_mask_q_supervision = torch.tensor(0.0, device=self.device)
        
        if self.actor.use_action_mask:
            _, attention_weights_raw = self.actor(obs_raw_feat, std)
            _, attention_weights_aug = self.actor(obs_aug_feat, std)
            
            L_mask_consistency = F.mse_loss(
                attention_weights_raw, attention_weights_aug.detach())
            
            pseudo_labels = self.calculate_q_contribution_labels(
                obs_raw_feat.detach(), buffer_action)
            
            L_mask_q_supervision = F.mse_loss(attention_weights_raw, pseudo_labels)
        
        total_actor_loss = (actor_loss + \
            lambda_consistency_actual * L_mask_consistency + \
            lambda_q_supervision_actual * L_mask_q_supervision)

        # optimize actor
        self.actor_opt.zero_grad(set_to_none=True)
        total_actor_loss.backward()
        
        self.actor_opt.step()

        if self.use_tb:
            metrics['actor_loss'] = actor_loss.item()
            metrics['L_mask_consistency'] = L_mask_consistency.item()
            metrics['L_mask_q_supervision'] = L_mask_q_supervision.item()
            metrics['total_actor_loss'] = total_actor_loss.item()
            metrics['lambda_consistency_actual'] = lambda_consistency_actual
            metrics['lambda_q_supervision_actual'] = lambda_q_supervision_actual
            
            metrics['actor_logprob'] = log_prob.mean().item()
            metrics['actor_ent'] = dist.entropy().sum(dim=-1).mean().item()

        return metrics

    def perturb(self, step):
        utils.perturb(self.actor, self.actor_opt, self.perturb_factor(step))
        utils.perturb(self.critic, self.critic_opt, self.perturb_factor(step))
        utils.perturb(self.critic_target, self.critic_opt,
                      self.perturb_factor(step))
        utils.perturb(self.encoder, self.encoder_opt,
                      self.perturb_factor(step))
        utils.perturb(self.value_predictor, self.predictor_opt,
                      self.perturb_factor(step))

    def update(self, replay_iter, step):
        metrics = dict()

        if step % self.dormant_perturb_interval == 0:
            self.perturb(step)

        # save raw observation features and augmented features
        batch = next(replay_iter)
        obs_raw, action, reward, discount, next_obs_raw = utils.to_torch(
            batch, self.device)

        # augment
        obs_aug = self.aug(obs_raw.float())
        next_obs_aug = self.aug(next_obs_raw.float())
        
        # encode
        obs_aug_feat = self.encoder(obs_aug)
        with torch.no_grad():
            obs_raw_feat = self.encoder(obs_raw.float())
            next_obs_aug_feat = self.encoder(next_obs_aug)

        # calculate dormant ratio
        self.dormant_ratio, metrics = utils.cal_dormant_ratio(
            self.actor, obs_aug_feat.detach(), 0, percentage=self.dormant_threshold, metrics=metrics)

        if self.awaken_step is None and step > self.num_expl_steps and self.dormant_ratio < self.target_dormant_ratio:
            self.awaken_step = step

        if self.use_tb:
            metrics['batch_reward'] = reward.mean().item()
        metrics['actor_dormant_ratio'] = self.dormant_ratio
        
        # Add additional monitoring metrics
        if self.use_tb:
            metrics['dormant_stddev'] = self.dormant_stddev
            metrics['lambda'] = self.lambda_
            metrics['perturb_factor'] = self.perturb_factor(step)

        # update predictor
        metrics.update(self.update_predictor(obs_aug_feat.detach(), action))

        # update critic
        metrics.update(
            self.update_critic(obs_aug_feat, action, reward, discount, next_obs_aug_feat, step))

        # update actor
        metrics.update(self.update_actor(obs_raw_feat.detach(), obs_aug_feat.detach(), action, step))

        # update critic target
        utils.soft_update_params(self.critic, self.critic_target,
                                 self.critic_target_tau)
        
        # Log attention weights for debugging (every 1000 steps)
        if self.use_tb and step % 1000 == 0 and hasattr(self, 'last_attention_weights') and self.last_attention_weights is not None:
            for i, weight in enumerate(self.last_attention_weights):
                metrics[f'attention_weight_{i}'] = weight

        return metrics
