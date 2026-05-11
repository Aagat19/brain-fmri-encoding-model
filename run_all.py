import subprocess
import sys

scripts = [
    ("Extracting DINOv2 Features", "extract_features.py"),
    ("Running DINOv2 + Ridge Regression", "ridge_dinov2.py"),
    ("Generating Plots", "plot_figures.py")
]

for desc, script in scripts:
    print(f"\n{'='*50}")
    print(f"STEP: {desc}")
    print(f"{'='*50}")
    
    result = subprocess.run([sys.executable, script])
    if result.returncode != 0:
        print(f"\nERROR: Script {script} failed. Exiting.")
        sys.exit(1)

print("\nAll steps completed successfully!")
