import importlib.metadata as m
import subprocess

exe = r"C:\ProgramData\anaconda3\python.exe"
r = subprocess.run([exe, "-m", "pip", "install", "--quiet", "build", "twine"],
                   capture_output=True, text=True, timeout=600)
lines = [f"pip install build twine -> rc={r.returncode}",
         (r.stdout or "")[-2000:], (r.stderr or "")[-2000:]]
for p in ["build", "twine", "pygments", "rich", "keyring"]:
    try:
        lines.append(f"{p}=={m.version(p)}")
    except Exception:
        lines.append(f"{p}: NOT_INSTALLED")

with open(r"D:\Coding\dov-sig-eeg\_pip_check.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("done")

