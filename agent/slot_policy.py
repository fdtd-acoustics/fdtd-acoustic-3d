"""Policy that scores every foam slot with the same small network (Deep Sets).
"""
import numpy as np
import torch
from torch import nn
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy

from agent.foam_env import MAX_SLOTS, NUM_OF_FEATURES, F_EXISTS

HIDDEN = 64


class SlotNetwork(nn.Module):
    """Takes the flattened observation, returns slot scores (actor) and a room summary (critic)."""

    def __init__(self):
        super().__init__()
        self.latent_dim_pi = MAX_SLOTS  # one score per slot
        self.latent_dim_vf = HIDDEN  # size of the critic output, value_net turns it into V(s)

        # slot encoder, the same weights for every slot: features -> HIDDEN -> HIDDEN
        # ReLU makes it non-linear, without it the two layers would collapse into one linear layer
        # the second layer builds more complex features out of the first layer's outputs
        self.encoder = nn.Sequential(
            nn.Linear(NUM_OF_FEATURES, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
        )

        # slot scorer: [slot embedding, room summary] (2*HIDDEN) -> HIDDEN -> one score
        # the hidden layer lets the room change which slot is best; a single linear layer would only
        # add the same room term to every slot and could not change their order
        self.scorer = nn.Sequential(
            nn.Linear(2 * HIDDEN, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, 1),  # no ReLU: scores are logits and must be able to go negative
        )

        # critic sees only the room summary, not single slots; value_net (64 -> 1) is added in SlotPolicy._build
        self.critic = nn.Sequential(nn.Linear(HIDDEN, HIDDEN), nn.ReLU())

    def _encode(self, flat_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        slots = flat_obs.view(-1, MAX_SLOTS, NUM_OF_FEATURES)           # SB3 flattens obs -> back to (batch, slots, features)
        exists = slots[..., F_EXISTS:F_EXISTS + 1]                      # (batch, slots, 1): 1 real slot, 0 padding
        slot_emb = self.encoder(slots) * exists                         # every slot through the same encoder, padding - 0
        room = slot_emb.sum(dim=1) / exists.sum(dim=1).clamp(min=1.0)   # mean over real slots only
        return slot_emb, room

    def forward_actor(self, flat_obs: torch.Tensor) -> torch.Tensor:
        slot_emb, room = self._encode(flat_obs)
        room_per_slot = room.unsqueeze(1).expand_as(slot_emb) # create a table MAX_SLOTS x room summary
        return self.scorer(torch.cat([slot_emb, room_per_slot], dim=-1)).squeeze(-1) # glues together HIDDEN Layer of encoder and room summary it returns score

    def forward_critic(self, flat_obs: torch.Tensor) -> torch.Tensor:
        """
        calculate room summary and put it through a critic
        """
        _, room = self._encode(flat_obs)
        return self.critic(room)

    def forward(self, flat_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        returns scores and critic room summary
        """
        return self.forward_actor(flat_obs), self.forward_critic(flat_obs)


class SlotPolicy(MaskableActorCriticPolicy):
    # switch original Policy to SlotNetwork
    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = SlotNetwork()

    def _build(self, lr_schedule) -> None:
        self._build_mlp_extractor()

        self.action_net = nn.Identity() # scorer outputs are the logits (SB3's default Linear here would break permutation equivariance)
        self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, 1) # create critic prediction based on the room summary

        if self.ortho_init:
            self.mlp_extractor.apply(lambda m: self.init_weights(m, gain=np.sqrt(2)))
            self.init_weights(self.mlp_extractor.scorer[-1], gain=0.01)
            self.init_weights(self.value_net, gain=1.0)

        self.optimizer = self.optimizer_class(
            self.parameters(),
            lr=lr_schedule(1),
            **self.optimizer_kwargs,
        )
