
from mujoco_playground.config import manipulation_params
ENV_NAME = "PandaPickCube"

def build_runner_cfg(obs_size):
    cfg = manipulation_params.rsl_rl_config(ENV_NAME).to_dict()
    cfg["policy"].update(
        class_name="ActorCritic",
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        init_noise_std=1.0,
    )
    cfg["obs_groups"] = {
        "policy": ["state"],
        "critic": ["privileged_state" if isinstance(obs_size, dict) else "state"],
    }
    cfg["algorithm"].setdefault("class_name", "PPO")
    return cfg
