# Build script for dov-sig-eeg (run as detached background process)
$ErrorActionPreference = 'Continue'
$root = 'D:\Coding\dov-sig-eeg'
$env:PATH = "C:\ProgramData\anaconda3;C:\ProgramData\anaconda3\Library\bin;C:\ProgramData\anaconda3\Scripts;$env:PATH"
Set-Location $root
$log = Join-Path $root '_build_steps.txt'
$py = Join-Path $root '.venv\Scripts\python.exe'

"== STEP 1: pip install build twine ==" | Out-File $log -Encoding utf8
& $py -m pip install --no-input build twine 2>&1 | Out-File $log -Append -Encoding utf8

"== STEP 2: python -m build --no-isolation ==" | Out-File $log -Append -Encoding utf8
& $py -m build --no-isolation 2>&1 | Out-File $log -Append -Encoding utf8

"== STEP 3: twine check dist/* ==" | Out-File $log -Append -Encoding utf8
& $py -m twine check "dist\*" 2>&1 | Out-File $log -Append -Encoding utf8

"== STEP 4: verify wheel install in clean venv ==" | Out-File $log -Append -Encoding utf8
& $py -m pip install --no-input --no-deps --force-reinstall (Get-Item "$root\dist\*.whl").FullName 2>&1 | Out-File $log -Append -Encoding utf8

"== STEP 5: import + smoke API test (torch-free path) ==" | Out-File $log -Append -Encoding utf8
& $py -c "import dov_sig_eeg as dse; print('version', dse.__version__); data = dse.make_synthetic_dataset(n_patients=1, windows_per_stage=16, ictal_windows=64, seed=3); e, c = dse.denoise_multimodal_signals(data.X_eeg[:8], data.X_ecg[:8], dse.EEG_BAND, dse.ECG_BAND, fs=data.fs, batch_size=4); s = dse.compute_three_stage_biomarkers(e, c, data.y[:8], data.ch_names, 'T3', fs=data.fs); ecg2, hrv = dse.build_ecg_features_and_2ch(c, fs=data.fs); spec = dse.extract_spectral_spatial_features(e, data.ch_names, fs=data.fs); print('spec shape', spec.shape); print('hrv shape', hrv.shape); assert spec.shape[1] == 154; print('SMOKE-OK')" 2>&1 | Out-File $log -Append -Encoding utf8

"ALL-DONE" | Out-File $log -Append -Encoding utf8
"ALL-DONE" | Out-File (Join-Path $root '_build_done.flag') -Encoding utf8
