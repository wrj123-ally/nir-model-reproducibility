# Near-infrared reproducibility package

Run under Python 3.12. The script downloads the original data if absent and writes all results to results/.

    python -m pip install -r requirements.txt
    python analysis.py

Corn data are from Eigenvector Research, https://eigenvector.com/resources/data-sets/#corn-sec. The script uses m5spec, mp5spec and propvals in the original corn.mat archive. Sample IDs refer to the original 1-based row order. Each analyte and spectral representation has one source calibration model. The independent test set is fixed across all conditions. Transfer batches are nested by rank in corn_split.csv. A transfer sample is a pair of spectra from the same physical sample. RMSECV and RMSEP are reported separately. RMSEP and bias are in percentage points. Positive bias means prediction minus reference. The full PDS grid is descriptive.

Glehniae Radix raw spectra are from Jiao (2026), version 1, https://doi.org/10.17632/vf3njn9tdd.1 (CC BY 4.0). Identifiers denote the sheet group and original Excel row. Class 1 is Glehniae Radix and class 0 is Chuanminshen violaceum. The plotted hold-out set is internal to this workbook.

The files ending in _split.csv contain the test IDs and development CV folds. The files ending in _predictions.csv contain held-out predictions. corn_metrics.csv has both baseline conditions and all PDS settings. run_metadata.json records the internal hold-out result and source file SHA-256 hashes. The two PNGs reproduce the new manuscript figures.
