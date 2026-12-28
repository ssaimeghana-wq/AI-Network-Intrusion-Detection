"""Streamlit working demonstration for a college IDS project."""
import io
import numpy as np
import pandas as pd
import streamlit as st
from core import read_csv, prepare, train, predict_csv

st.set_page_config(page_title='AI Network Intrusion Detection', page_icon='🛡️', layout='wide')
st.title('🛡️ AI Network Intrusion Detection System')
st.caption('CSE-CIC-IDS2018 | CSV-based offline demonstration | Random Forest')
st.info('This is a research/college demonstration, not a live network monitor or production security product.')

with st.expander('How to use this app', expanded=True):
    st.markdown("""1. Download a **flow CSV** from the [official CIC-IDS2018 dataset](https://www.unb.ca/cic/datasets/ids-2018.html).
2. Upload a labeled CSV containing a **Label** column (BENIGN and attack labels).
3. Click **Train model** to view accuracy, precision, recall and confusion matrix.
4. Optionally upload another flow CSV for predictions. It must have the same feature columns.

For a quick interface demonstration, choose **Demo data**. It is **synthetic**, not the official dataset; its metrics are not valid research results.""")

source = st.radio('Data source', ['Upload CIC-IDS2018 CSV', 'Demo data (synthetic)'], horizontal=True)
max_rows = st.slider('Maximum rows to train on (memory safeguard)', 1000, 100000, 20000, step=1000)
trees = st.slider('Number of Random Forest trees', 20, 200, 100, step=20)

if source == 'Upload CIC-IDS2018 CSV':
    upload = st.file_uploader('Upload a labeled CIC-IDS2018 CSV (up to 200 MB)', type=['csv'], key='train')
    if upload is None:
        st.stop()
    try:
        df = read_csv(upload)
    except Exception as exc:
        st.error(f'Unable to read CSV: {exc}')
        st.stop()
else:
    rng = np.random.default_rng(42)
    n = 2000
    label = rng.choice(['BENIGN', 'DoS attacks-Hulk', 'SSH-Bruteforce'], n, p=[.6,.25,.15])
    attack = label != 'BENIGN'
    df = pd.DataFrame({
        'Dst Port': rng.choice([22,80,443], n),
        'Flow Duration': rng.exponential(1500, n) + attack * 800,
        'Tot Fwd Pkts': rng.poisson(6, n) + attack * 35,
        'Tot Bwd Pkts': rng.poisson(5, n),
        'Flow Byts/s': rng.exponential(1000, n) + attack * 5000,
        'Label': label
    })
    st.warning('Synthetic demonstration data. Do not report its scores as CIC-IDS2018 results.')

st.subheader('1. Explore data')
st.write(f'Loaded **{len(df):,}** rows and **{len(df.columns)}** columns.')
st.dataframe(df.head(10), use_container_width=True)
st.bar_chart(df['Label'].astype(str).value_counts())

if st.button('Train model', type='primary'):
    try:
        X, y, labels = prepare(df, max_rows=max_rows)
        with st.spinner('Training Random Forest...'):
            model, metrics = train(X, y, trees=trees)
        st.session_state['model'] = model
        st.session_state['features'] = metrics['features']
        st.session_state['metrics'] = metrics
        st.session_state['source'] = source
    except Exception as exc:
        st.error(f'Training failed: {exc}')

if 'model' in st.session_state:
    metrics = st.session_state['metrics']
    st.subheader('2. Model evaluation')
    a,b,c = st.columns(3)
    a.metric('Test accuracy', f"{metrics['accuracy']:.1%}")
    b.metric('Attack recall', f"{metrics['report']['ATTACK']['recall']:.1%}")
    c.metric('Attack precision', f"{metrics['report']['ATTACK']['precision']:.1%}")
    st.caption(f"Training rows: {metrics['train_rows']:,} | Test rows: {metrics['test_rows']:,} | Features: {len(metrics['features'])}")
    st.write('Confusion matrix (rows = actual, columns = predicted)')
    st.dataframe(pd.DataFrame(metrics['matrix'], index=['Actual BENIGN','Actual ATTACK'],
                              columns=['Predicted BENIGN','Predicted ATTACK']))
    st.dataframe(pd.DataFrame(metrics['report']).T)
    if st.session_state['source'] == 'Demo data (synthetic)':
        st.warning('These results are from synthetic data and are NOT a real IDS benchmark.')
    st.subheader('3. Predict new traffic')
    test_upload = st.file_uploader('Upload a new flow CSV with matching feature columns', type=['csv'], key='predict')
    if test_upload is not None and st.button('Predict uploaded traffic'):
        try:
            output = predict_csv(st.session_state['model'], test_upload,
                                 st.session_state['features'])
            st.write(output['Prediction'].value_counts())
            st.dataframe(output.head(100), use_container_width=True)
            st.download_button('Download predictions CSV',
                               data=output.to_csv(index=False).encode('utf-8'),
                               file_name='ids_predictions.csv', mime='text/csv')
        except Exception as exc:
            st.error(f'Prediction failed: {exc}')
