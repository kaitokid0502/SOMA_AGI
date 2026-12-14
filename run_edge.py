"""CLI entrypoint for the Edge-Adaptive SOMA AGI prototype."""

from __future__ import annotations

from SOMA_edge.agent import EdgeSOMAAgent


def main() -> None:
    agent = EdgeSOMAAgent()
    hw = agent.profile
    print("=" * 64)
    print(
        f"Edge-SOMA Ready | Tier: {agent.config.tier.value} | Backend: {agent.backend.name} | "
        f"Arch: {hw.arch} | RAM: {hw.ram_gb}GB | GPU: {hw.gpu_name or 'CPU-only'} ({hw.vram_gb}GB)"
    )
    print(f"SNN_DIM={agent.config.snn_dim} | Embedder={agent.config.embedding_model} ({agent.embedder.target_dim}d)")
    print("Commands: 'sleep', 'feed', 'good', 'bad', 'status', 'quit'")
    print("=" * 64)

    try:
        while True:
            user_in = input("\nYou: ").strip()
            if not user_in:
                continue
            if user_in == "quit":
                break
            if user_in == "sleep":
                res = agent.night_phase()
                print(f"[Night Phase] Age={res['age']} | WM_Loss={res['wm_loss']} | Replayed={res['replayed']}")
                continue
            if user_in == "feed":
                atp = agent.feed()
                print(f"[Feed] ATP restored to {atp:.1f}")
                continue
            if user_in == "good":
                agent.record_feedback(1.0)
                print("[Feedback] Positive reward recorded.")
                continue
            if user_in == "bad":
                agent.record_feedback(-1.0)
                print("[Feedback] Negative reward recorded.")
                continue
            if user_in == "status":
                print(
                    f"[Status] ATP={agent.state['atp']:.1f} | Entropy={agent.state['entropy']:.3f} | "
                    f"Fear={agent.amygdala.fear_level:.2f} | SNN_Act={agent.cortex.global_activity():.3f}"
                )
                continue

            out = agent.perceive_and_act(user_in)
            print(f"\nSOMA [{out['action']} | EFE={out['efe']} | ATP={out['atp']}]: {out['response']}")
    except KeyboardInterrupt:
        pass
    finally:
        agent.close()
        print("State saved. Shutdown complete.")


if __name__ == "__main__":
    main()
