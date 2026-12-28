# AI-Based Network Intrusion Detection System

**College project | CSE-CIC-IDS2018 | Python + Streamlit + Random Forest**

## What it does
Upload labeled CIC-IDS2018 **flow CSV** data, inspect class distribution, preprocess numeric flow features, train a binary **BENIGN vs ATTACK** Random Forest, inspect accuracy/precision/recall/confusion matrix, and predict another CSV. A **clearly labeled synthetic demo** works without downloading the dataset.

**Limitations:** This is an offline CSV classifier, not live packet capture. The synthetic data is only for UI demonstration and must not be presented as real benchmark results. A random flow-level split may overestimate generalization due to related flows across train/test; use capture-day or scenario-held-out evaluation for research claims.

## Run locally
Requires Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL displayed by Streamlit (typically http://localhost:8501).

## Run on GitHub Codespaces
1. Create a **new GitHub repository** and upload the extracted project files (not just the ZIP).
2. Select **Code > Codespaces > Create codespace on main**.
3. In the Codespaces terminal run:
   ```bash
   pip install -r requirements.txt
   streamlit run app.py --server.address 0.0.0.0
   ```
4. In the **Ports** tab, open forwarded port **8501**.

GitHub stores the code; **Codespaces** runs it. You can also deploy the repository through Streamlit Community Cloud (select `app.py` as the entrypoint), subject to its resource and upload limits.

## Official dataset
https://www.unb.ca/cic/datasets/ids-2018.html

Download **processed network-flow CSV files** containing a `Label` column. Do not upload raw PCAP files to this app. Start with one CSV; full dataset processing can exceed laptop or cloud memory. Upload limit is 200 MB per file by default. The app samples up to the configured maximum rows after loading, so very large CSVs may still exhaust memory.

## Presentation/demo script
1. Explain BENIGN versus malicious flows.
2. Select **Demo data (synthetic)** and show the preview and distribution.
3. Click **Train model**; explain confusion matrix and attack recall.
4. For authentic results, switch to **Upload CIC-IDS2018 CSV** and train on a real labeled file.
5. Discuss false positives, false negatives, class imbalance, and limitations of random splitting.

## Tests
```bash
pytest -q
```

## Repository structure
- `app.py`: interactive dashboard
- `core.py`: CSV loading, cleaning, train/test split, model and predictions
- `tests/test_core.py`: smoke tests
- `requirements.txt`: Python dependencies
- `.streamlit/config.toml`: upload settings

## Academic integrity
Cite the official dataset and disclose whether screenshots and scores use real or synthetic data. Do not claim real-time attack prevention or guaranteed detection rates.
