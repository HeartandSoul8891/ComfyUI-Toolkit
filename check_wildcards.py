from pathlib import Path

HERE = Path(__file__).resolve().parent


def comfy_root():
    for p in HERE.parents:
        if (p / "models").is_dir() and (p / "custom_nodes").is_dir():
            return p
    return HERE.parents[1]


wc = comfy_root() / "models" / "wildcards"
files = list(wc.rglob("*.txt")) if wc.is_dir() else []
print("Wildcards dir:", wc, "| exists:", wc.is_dir(), "| .txt files:", len(files))
for f in files[:10]:
    print("   ", f.relative_to(wc))

from dynamicprompts.generators import RandomPromptGenerator
from dynamicprompts.wildcards.wildcard_manager import WildcardManager

gen = RandomPromptGenerator(wildcard_manager=WildcardManager(wc), seed=1)
for probe in [
    "__02_Enviroments/location-realistic__",
    "__06_Photography/photo-settings__",
    "girl __06_Photography/photo-poses-complex__",   # with space
    "girl__06_Photography/photo-poses-complex__",    # glued, as in your prompt
]:
    print(f"\nIN : {probe}\nOUT: {gen.generate(probe, num_prompts=1)[0]}")