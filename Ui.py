# Importer les bibliotiuqes necessaire
import streamlit as st
import pickle
import numpy as np

# configuration de la page streamlit
st.set_page_config(
    page_title="Prédiction du diabète",
    page_icon="🩺",
    layout="centered"
)
# importer les modeles que j'ai deja entrainer
model = pickle.load(open("diabet_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# Cree les elements de la page :
st.markdown("""
<style>
body {
    background-color: #0E1117;
    color: white;
}
h3{
    text-align:center;
    color:#008000;
}
.carte {
    background-color: #0E1117;
    padding: 10px;
    border-radius: 15px;
    box-shadow: 0 0 12px rgba(0,0,0,0.4);
}
.titre {
    text-align: center;
    font-size: 34px;
    font-weight: bold;
}
.sous-titre {
    text-align: center;
    color: #9CA3AF;
    margin-bottom: 30px;
}
.stButton>button {
    background-color: #2563EB;
    color: white;
    height: 3em;
    border-radius: 10px;
    font-size: 18px;
    width: 100%;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="titre">🩺 Prédiction du diabète</div>', unsafe_allow_html=True)
st.markdown('<div class="sous-titre">Assistant médical basé sur le Machine Learning</div>', unsafe_allow_html=True)

with st.container():
    st.markdown('<div class="carte"><h3>Veuillez remplir les informations suivantes</h3>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:
        Pregnancies = st.number_input("Nombre de grossesses", 0, 20, 0)
        Glucose = st.number_input("Taux de glucose", 0, 300, 120)
        BloodPressure = st.number_input("Pression artérielle", 0, 200, 70)
        SkinThickness = st.number_input("Épaisseur du pli cutané", 0, 100, 20)

    with col2:
        Insulin = st.number_input("Taux d’insuline", 0, 900, 80)
        BMI = st.number_input("Indice de masse corporelle (IMC)", 0.0, 70.0, 25.0)
        DiabetesPedigreeFunction = st.number_input(
            "Fonction héréditaire du diabète", 0.0, 3.0, 0.5
        )
        Age = st.number_input("Âge du patient", 1, 120, 30)

    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

if st.button("🔍 Lancer la prédiction"):
    X = np.array([[ 
        Pregnancies,
        Glucose,
        BloodPressure,
        SkinThickness,
        Insulin,
        BMI,
        DiabetesPedigreeFunction,
        Age
    ]])
    # Strandariser les inputs pour une meilleurs prediction
    X_scaled = scaler.transform(X)
    prediction = model.predict(X_scaled)

    if prediction[0] == 1:
        st.error("⚠️ Résultat : Risque élevé de diabète")
    else:
        st.success("✅ Résultat : Risque faible de diabète")
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown(
    "<center>© 2026 – Application de prédiction du diabète | SADIK MOHAMMED</center>",
    unsafe_allow_html=True
)
