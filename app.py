from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

st.set_page_config(page_title='Job Role Predictor', layout='wide')
st.markdown('''<style>
.block-container {max-width: 1200px; padding-top: 2.5rem;}
[data-testid="stMetric"] {border: 1px solid #d5dce5; border-radius: 8px; padding: 18px;}
.stButton button, .stFormSubmitButton button {border-radius: 6px; font-weight: 600;}
</style>''', unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).parent / 'job_role_model.pkl')

st.title('Job Role Prediction')
st.caption('CAREER ANALYTICS  /  MACHINE LEARNING')
st.write('Explore potential job roles based on skills, experience, compensation and company characteristics.')
try:
    model = load_model()
except Exception as exc:
    st.error(f'Model could not be loaded. Check the model filename and install scikit-learn 1.6.1. Details: {exc}')
    st.stop()
pre = model.named_steps['preprocess']
classifier = model.named_steps['model']
cat_cols = next(cols for name, _, cols in pre.transformers_ if name == 'category')
encoder = pre.named_transformers_['category'].named_steps['encode']
categories = dict(zip(cat_cols, encoder.categories_))

def choose(col):
    return st.selectbox(col, [str(v) for v in categories[col]])

with st.sidebar:
    st.header('Model overview')
    st.write('Decision Tree Classifier')
    st.metric('Test accuracy', '10%')
    st.metric('Macro F1 score', '0.0984')
    st.metric('Job role categories', len(model.classes_))
    st.caption('Notebook evaluation: 400 training records and 100 test records.')
    st.write('Educational demonstration only. The model has low predictive accuracy and should not be used for hiring or career decisions.')

st.header('Candidate and company profile')
with st.form('profile'):
    left, right = st.columns(2)
    with left:
        st.subheader('Job preferences')
        location = choose('Company Location')
        skills = choose('Required Skills')
        experience = choose('Experience Level')
        employment = choose('Employment Type')
        wfh = choose('Work From Home Opportunity')
        salary = st.number_input('Expected annual salary (LPA)', min_value=0.0, value=6.0, step=0.5)
    with right:
        st.subheader('Company information')
        benefits = choose('Allowances & Benefits')
        employees = st.number_input('Current employees', min_value=0, value=500, step=1)
        left_count = st.number_input('Employees who left', min_value=0, value=50, step=1)
        branches = st.number_input('Number of branches', min_value=0, value=4, step=1)
        rating = st.slider('Company rating', 1.0, 5.0, 4.2, 0.1)
    submitted = st.form_submit_button('Predict job role', type='primary', use_container_width=True)

if submitted:
    row = {'Salary Package': salary * 100000, 'No. of Current Employees': employees,
           'Employee Left Count': left_count, 'No. of Branches': branches,
           'Skill Count': len(skills.split(',')),
           'Benefit Count': 0 if benefits == 'no additional allowances' else len(benefits.split(';')),
           'Company Rating': rating, 'Company Location': location, 'Required Skills': skills,
           'Allowances & Benefits': benefits, 'Work From Home Opportunity': wfh,
           'Experience Level': experience, 'Employment Type': employment}
    data = pd.DataFrame([row])[list(model.feature_names_in_)]
    try:
        prediction = model.predict(data)[0]
        probabilities = model.predict_proba(data)[0]
        st.session_state['result'] = (row, prediction, probabilities)
    except Exception as exc:
        st.error(f'Prediction failed: {exc}')

if 'result' in st.session_state:
    row, prediction, probabilities = st.session_state['result']
    st.divider()
    st.header('Prediction results')
    a,b,c = st.columns([2,1,1])
    a.metric('Predicted job role', str(prediction).title())
    b.metric('Expected salary', f"{row['Salary Package']/100000:.2f} LPA")
    c.metric('Skill count', row['Skill Count'])
    st.caption('Results reflect the last submitted profile. Model probabilities are not calibrated confidence estimates.')
    probs = pd.DataFrame({'Job role': [str(x).title() for x in model.classes_], 'Probability': probabilities})
    # Aggregate one-hot encoded importances back to original input columns.
    numeric_cols = next(cols for name, _, cols in pre.transformers_ if name == 'numeric')
    numeric_names = pre.named_transformers_['numeric'].get_feature_names_out(numeric_cols)
    names = list(numeric_names)
    for col, values in zip(cat_cols, encoder.categories_):
        names.extend([col] * len(values))
    importance = pd.DataFrame({'Feature': names, 'Importance': classifier.feature_importances_}).groupby('Feature', as_index=False)['Importance'].sum()
    left_chart, right_chart = st.columns(2)
    with left_chart:
        st.subheader('Job role probabilities')
        chart = alt.Chart(probs).mark_bar(color='#24577A').encode(y=alt.Y('Job role:N', sort='-x', title=None), x=alt.X('Probability:Q', axis=alt.Axis(format='%'), scale=alt.Scale(domain=[0,1])), tooltip=['Job role', alt.Tooltip('Probability:Q', format='.1%')]).properties(height=390)
        st.altair_chart(chart, use_container_width=True)
        st.caption('Decision trees may assign 100% to one class even when predictions are unreliable.')
    with right_chart:
        st.subheader('Model feature importance')
        chart = alt.Chart(importance).mark_bar(color='#168477').encode(y=alt.Y('Feature:N', sort='-x', title=None), x=alt.X('Importance:Q', axis=alt.Axis(format='%')), tooltip=['Feature', alt.Tooltip('Importance:Q', format='.1%')]).properties(height=390)
        st.altair_chart(chart, use_container_width=True)
        st.caption('Global tree importance, aggregated by original feature; not an explanation of this individual prediction.')
    report = pd.DataFrame([{**row, 'Predicted Job Role': prediction}])
    st.download_button('Download prediction report', report.to_csv(index=False), 'job_role_prediction.csv', 'text/csv')
else:
    st.info('Complete the profile and select Predict job role to view the results and charts.')
