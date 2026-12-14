"""Dual-mode NeuralBridge: soft-prompt projection OR structured telemetry conditioning."""

from __future__ import annotations

from typing import Any, Dict, Optional

try:
    import torch
    import torch.nn as nn

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


if TORCH_AVAILABLE:
    class BridgeVAE(nn.Module):
        """Lightweight adaptive VAE mapping SNN firing rates to LLM soft tokens."""

        def __init__(self, snn_dim: int, llm_dim: int, num_tokens: int = 2):
            super().__init__()
            latent_dim = 64 if snn_dim < 16000 else 128
            hidden_dim = min(512, max(128, snn_dim // 4))
            self.encoder = nn.Sequential(
                nn.Linear(snn_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, latent_dim * 2),
            )
            self.decoder = nn.Sequential(
                nn.Linear(latent_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, llm_dim * num_tokens),
            )

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            h = self.encoder(x)
            mu, logvar = h.chunk(2, dim=-1)
            std = torch.exp(0.5 * logvar)
            z = mu + std * torch.randn_like(std)
            return self.decoder(z), mu, logvar


class AdaptiveNeuralBridge:
    """Bridges sub-symbolic SNN + endocrine state into either soft prompts or text telemetry."""

    def __init__(self, snn_dim: int, llm_dim: Optional[int] = None, num_tokens: int = 2, device: str = "cpu"):
        self.snn_dim = snn_dim
        self.llm_dim = llm_dim
        self.num_tokens = num_tokens
        self.device = device
        self.vae = None
        if TORCH_AVAILABLE and llm_dim is not None:
            self.vae = BridgeVAE(snn_dim=snn_dim, llm_dim=llm_dim, num_tokens=num_tokens).to(device)

    def project_soft_prompt(self, snn_rates: Any) -> Optional[Any]:
        """Project SNN spike rates into [1, num_tokens, llm_dim] embeddings if VAE is active."""
        if self.vae is None or not TORCH_AVAILABLE:
            return None
        with torch.no_grad():
            x = torch.as_tensor(snn_rates, dtype=torch.float32, device=self.device)
            if x.dim() == 1:
                x = x.unsqueeze(0)
            out, _, _ = self.vae(x)
            return out.view(-1, self.num_tokens, self.llm_dim)

    @staticmethod
    def format_telemetry(
        snn_activity: float,
        hormones: Dict[str, float],
        atp: float,
        entropy: float,
        uncertainty: float,
        hijacked: bool,
    ) -> str:
        """Serialize physiological and SNN state for GGUF / API backends."""
        mode = "DEFENSIVE_HIJACK" if hijacked else "HOMEOSTATIC"
        return (
            f"[PHYSIOLOGICAL_TELEMETRY] "
            f"State={mode} | ATP={atp:.1f} | SNN_Activity={snn_activity:.3f} | "
            f"Entropy={entropy:.3f} | Uncertainty={uncertainty:.3f} | "
            f"DA={hormones.get('dopamine', 0.5):.2f} | "
            f"NE={hormones.get('norepinephrine', 0.5):.2f} | "
            f"5HT={hormones.get('serotonin', 0.5):.2f} | "
            f"Cortisol={hormones.get('cortisol', 0.2):.2f}"
        )
