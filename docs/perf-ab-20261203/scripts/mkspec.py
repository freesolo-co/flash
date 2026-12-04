"""mkspec.py name model algo gpu steps [extra-train-toml-lines...] -> specs/name.toml"""
import os, sys
name, model, algo, gpu, steps, *extra = sys.argv[1:]
SHA = "05f86893539d30068190133f0d4f6b289c428ca2"
env = f"github:DavidBShan/flash-ab-envs-20261203@{SHA}:{'sft' if algo == 'sft' else 'grpo'}/environment.py"
gpu_block = f'\n[gpu]\ntype = "{gpu}"\n' if gpu != "auto" else ""
toml = f'''project = "7363b0cc-3a22-4ecb-837d-49bba1967813"
model = "{model}"
algorithm = "{algo}"

[environment]
id = "{env}"
secrets = ["FLASH_AB_FLAGS"]

[train]
max_steps = {steps}
lora_rank = 32
{chr(10).join(extra)}
{gpu_block}'''
path = os.path.expandvars(f"$CLAUDE_JOB_DIR/tmp/ab/specs/{name}.toml")
open(path, "w").write(toml)
print(path)
