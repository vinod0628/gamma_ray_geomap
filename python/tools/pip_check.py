"""`pip check` for the GammaRay Studio environment (exit code 0 = no broken requirements)."""
import subprocess
import sys

KNOWN = ()            # known harmless metadata conflicts (none at the moment)

out = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
lines = [l for l in (out.stdout + out.stderr).splitlines() if l.strip()]
problems = [l for l in lines if not l.startswith(KNOWN or ("\0",)) and "No broken requirements" not in l]
for l in lines:
    print("  " + l)
if problems:
    print("pip check: dependency problems found")
    sys.exit(1)
print("pip check: ok")
