# Build script round 2 for dov-sig-eeg
$ErrorActionPreference = 'Continue'
$root = 'D:\Coding\dov-sig-eeg'
$env:PATH = "C:\ProgramData\anaconda3;C:\ProgramData\anaconda3\Library\bin;C:\ProgramData\anaconda3\Scripts;$env:PATH"
Set-Location $root
$log = Join-Path $root '_build_steps2.txt'
$py = Join-Path $root '.venv\Scripts\python.exe'

"== STEP A: upgrade setuptools+wheel in venv ==" | Out-File $log -Encoding utf8
& $py -m pip install --no-input -U setuptools wheel 2>&1 | Out-File $log -Append -Encoding utf8

"== STEP B: python -m build --no-isolation ==" | Out-File $log -Append -Encoding utf8
& $py -m build --no-isolation 2>&1 | Out-File $log -Append -Encoding utf8

"== STEP C: twine check ==" | Out-File $log -Append -Encoding utf8
& $py -m twine check "dist\*" 2>&1 | Out-File $log -Append -Encoding utf8

"== STEP D: install wheel into venv ==" | Out-File $log -Append -Encoding utf8
$whl = (Get-Item "$root\dist\*.whl" | Select-Object -First 1).FullName
"wheel: $whl" | Out-File $log -Append -Encoding utf8
& $py -m pip install --no-input --no-deps --force-reinstall $whl 2>&1 | Out-File $log -Append -Encoding utf8

"== STEP E: torch-free smoke test ==" | Out-File $log -Append -Encoding utf8
& $py -c "import dov_sig_eeg as dse; print('version', dse.__version__); data = dse.make_synthetic_dataset(n_patients=1, windows_per_stage=16, ictal_windows=64, seed=3); e, c = dse.denoise_multimodal_signals(data.X_eeg[:8], data.X_ecg[:8], dse.EEG_BAND, dse.ECG_BAND, fs=data.fs, batch_size=4); s = dse.compute_three_stage_biomarkers(e, c, data.y[:8], data.ch_names, 'T3', fs=data.fs); ecg2, hrv = dse.build_ecg_features_and_2ch(c, fs=data.fs); spec = dse.extract_spectral_spatial_features(e, data.ch_names, fs=data.fs); print('spec shape', spec.shape); print('hrv shape', hrv.shape); assert spec.shape[1] == 154; sel, grp, n = dse.select_event_windows(data.y, data.patient_id); print('event blocks', n); print('SMOKE-OK')" 2>&1 | Out-File $log -Append -Encoding utf8

"== STEP F: CLI entry point check ==" | Out-File $log -Append -Encoding utf8
& "$root\.venv\Scripts\dov-sig-eeg.exe" --help 2>&1 | Out-File $log -Append -Encoding utf8

"== STEP G: try install CPU torch for full e2e test (may take long, allowed to fail) ==" | Out-File $log -Append -Encoding utf8
& $py -m pip install --no-input torch --index-url https://download.pytorch.org/whl/cpu 2>&1 | Out-File $log -Append -Encoding utf8

"== STEP H: pytest full suite ==" | Out-File $log -Append -Encoding utf8
Set-Location $root
& $py -m pytest tests -v 2>&1 | Out-File $log -Append -Encoding utf8

"ALL-DONE" | Out-File $log -Append -Encoding utf8
"ALL-DONE" | Out-File (Join-Path $root '_build_done2.flag') -Encoding utf8
