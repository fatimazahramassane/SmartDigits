import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

st.set_page_config(page_title='Smart Digits', layout='wide')
st.title('Smart Digits')
st.caption('Reconnaissance des chiffres manuscrits | Machine Learning')
@st.cache_resource
def train():
    d = load_digits()
    Xtr, Xte, ytr, yte = train_test_split(d.data, d.target, test_size=.25, random_state=42, stratify=d.target)
    models = {'KNN': make_pipeline(StandardScaler(), KNeighborsClassifier(5)), 'SVM': make_pipeline(StandardScaler(), SVC(probability=True, random_state=42)), 'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)}
    for m in models.values(): m.fit(Xtr,ytr)
    return d, models, Xte, yte

d, models, Xte, yte = train()
page = st.sidebar.radio('Navigation', ['Exploration', 'Comparaison', 'Prédiction'])
if page == 'Exploration':
    a,b,c=st.columns(3)
    a.metric('Images',len(d.data)); b.metric('Pixels par image',64); c.metric('Classes',10)
    st.subheader('Exemples du dataset')
    cols=st.columns(10)
    for i,col in enumerate(cols):
        idx=np.where(d.target==i)[0][0]
        col.image(Image.fromarray((d.images[idx]*255/16).astype('uint8')).resize((96,96)),caption=str(i))
    st.bar_chart(pd.Series(d.target).value_counts().sort_index())
elif page == 'Comparaison':
    scores={name:accuracy_score(yte,m.predict(Xte)) for name,m in models.items()}
    for col,(name,score) in zip(st.columns(3),scores.items()): col.metric(name,f'{score:.2%}')
    st.bar_chart(pd.Series(scores))
    name=st.selectbox('Matrice de confusion',list(models))
    st.dataframe(pd.DataFrame(confusion_matrix(yte,models[name].predict(Xte)),index=range(10),columns=range(10)))
    st.caption('Lignes : chiffres réels. Colonnes : chiffres prédits.')
else:
    name=st.selectbox('Algorithme',list(models))
    mode=st.radio('Source', ['Dessiner sur une grille', 'Image de test'])
    if mode=='Dessiner sur une grille':
        st.write('Cochez les cases pour dessiner un chiffre sur la grille 8 x 8.')
        with st.form('drawing'):
            pixels=[]
            for r in range(8):
                cols=st.columns(8)
                for c,col in enumerate(cols): pixels.append(16*int(col.checkbox(f'Pixel {r},{c}',key=f'p{r}_{c}',label_visibility='collapsed')))
            submit=st.form_submit_button('Prédire')
        x=np.array(pixels)
        if not submit: st.stop()
        if not x.any(): st.warning('Dessinez un chiffre avant de prédire.'); st.stop()
    else:
        idx=st.slider('Image de test',0,len(Xte)-1,0)
        x=Xte[idx]; st.write('Chiffre réel :',int(yte[idx]))
    st.image(Image.fromarray((x.reshape(8,8)*255/16).astype('uint8')).resize((160,160)),caption='Image analysée')
    model=models[name]
    st.metric('Chiffre prédit',int(model.predict(x.reshape(1,-1))[0]))
    st.bar_chart(pd.Series(model.predict_proba(x.reshape(1,-1))[0],index=model.classes_))
    st.caption('Les dessins binaires peuvent différer des images du dataset et être moins bien reconnus.')
