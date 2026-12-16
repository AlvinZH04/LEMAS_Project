import glob, json, os, sys
import numpy as np
root = sys.argv[1]
T975 = {10: 2.262, 9: 2.306, 8: 2.365, 5: 2.776, 3: 4.303}
steps_show = [0, 10, 30, 100, 300]
for target, key in (("1.0", "S_C@1.0"), ("0.7", "S_C@0.7")):
    print(f"\n{os.path.basename(root)} target λ={target}: validation {key} (self-play) after k adaptation steps x 64 games")
    print("| init | " + " | ".join(f"k={k}" for k in steps_show) + " |\n|---|" + "---|" * len(steps_show))
    for init in ("base", "comp", "mixed", "coop"):
        curves = []
        for f in sorted(glob.glob(f"{root}/{init}_to{target}/s*.json")):
            c = {d["step"]: d[key] for d in json.load(open(f))["curve"]}
            curves.append([c[k] for k in steps_show])
        x = np.array(curves)
        m, h = x.mean(0), T975.get(len(x), 2) * x.std(0, ddof=1) / np.sqrt(len(x))
        print(f"| {init} | " + " | ".join(f"{a:.3f}±{b:.3f}" for a, b in zip(m, h)) + " |")
