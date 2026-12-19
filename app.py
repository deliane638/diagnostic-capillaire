import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Diagnostic Capillaire IA", page_icon="💇‍♀️", layout="centered"
)

st.title("💇‍♀️ Diagnostic Capillaire & Routine de Soins")
st.write("Répondez aux 6 questions ci-dessous pour obtenir votre diagnostic.")


@st.cache_resource
def charger_modele():
  modele = joblib.load("modele_capillaire.pkl")
  encodeur = joblib.load("encodeur_diagnostic.pkl")
  colonnes = joblib.load("colonnes_modele.pkl")
  return modele, encodeur, colonnes


try:
  rf, le, colonnes_modele = charger_modele()
except Exception as e:
  st.error(f"Erreur lors du chargement des fichiers .pkl : {e}")
  st.stop()

# Dictionnaires reliant les libellés lisibles aux valeurs exactes du dataset
options_nature = {
    "Crépus naturels (4A, 4B, 4C sans produit chimique)": "Crepus_Naturels",
    "Frisés / Bouclés (3B, 3C)": "Frises_Boucles",
    "Défrisés / Texlax (traités chimiquement)": "Defrises_Texlax",
    "Locks / Tresses permanentes": "Locks_Tresses_Permanentes",
}

options_cuir = {
    "Normal (équilibré, sans gêne)": "Normal",
    "Sec / Pellicules (démangeaisons, pellicules sèches)": "Sec_Pellicules",
    "Gras": "Gras",
    "Sensible / Irrité (douleurs ou boutons après les tresses)": (
        "Sensible_Irrite"
    ),
}

options_porosite = {
    "Faible (l'eau reste en gouttes, met du temps à mouiller et sécher)": (
        "Faible"
    ),
    "Moyenne (absorbe l'eau normalement)": "Moyenne",
    "Forte (absorbe l'eau vite mais sèche en quelques minutes)": "Forte",
}

options_coiffures = {
    "Rarement ou presque jamais": "Rarement_Jamais",
    "Modérément (avec des pauses entre les coiffures)": "Moderement",
    "Très souvent (presque toute l'année sans pause)": "Tres_Souvent",
}

options_chaleur = {
    "Jamais": "Jamais",
    "1 à 2 fois par mois": "1_a_2_fois_par_mois",
    "Chaque semaine": "Chaque_semaine",
}

options_hydratation = {
    "Tous les jours": "Tous_les_jours",
    "2 à 3 fois par semaine": "2_a_3_fois_par_semaine",
    "Seulement au lavage": "Seulement_au_lavage",
}

routines = {
    "Alopecie_Chute_Tempes": (
        "🌱 **Routine Anti-Chute :** Massage quotidien des tempes à l'huile de"
        " ricin ou de romarin, sérum fortifiant et arrêt des coiffures trop"
        " serrées."
    ),
    "Casse_Manque_Proteines": (
        "🥚 **Routine Protéinée :** Masque réparateur à la kératine ou aux"
        " protéines (œuf, soie) toutes les 2 semaines, soin sans rinçage"
        " fortifiant et réduction de la chaleur."
    ),
    "Cheveux_Sains": (
        "✨ **Routine Entretien :** Shampoing doux sans sulfate, masque"
        " hydratant léger hebdomadaire et scellage de l'hydratation avec une"
        " huile végétale légère."
    ),
    "Pellicules_Demangeaisons": (
        "🌿 **Routine Apaisante :** Shampoing purifiant (arbre à thé ou zinc),"
        " gommage doux du cuir chevelu avant le shampoing et rinçage à l'eau"
        " tiède."
    ),
    "Secheresse_Manque_Hydratation": (
        "💧 **Routine Hydratation Intense :** Bain d'huiles (avocat, coco)"
        " avant lavage, masque hydratant à l'aloe vera et application régulière"
        " de la méthode LOC (Liquide, Huile, Crème)."
    ),
}

# Formulaire avec les 6 questions de votre enquête
with st.form("formulaire_capillaire"):
  q1 = st.selectbox(
      "1. Quelle est la nature actuelle de vos cheveux ?",
      list(options_nature.keys()),
  )
  q2 = st.selectbox(
      "2. Comment est votre cuir chevelu en général ?", list(options_cuir.keys())
  )
  q3 = st.selectbox(
      "3. Comment vos cheveux réagissent-ils à l'eau (Porosité) ?",
      list(options_porosite.keys()),
  )
  q4 = st.selectbox(
      "4. Portez-vous souvent des coiffures protectrices serrées ?",
      list(options_coiffures.keys()),
  )
  q5 = st.selectbox(
      "5. À quelle fréquence utilisez-vous de la chaleur ?",
      list(options_chaleur.keys()),
  )
  q6 = st.selectbox(
      "6. À quelle fréquence hydratez-vous vos cheveux ?",
      list(options_hydratation.keys()),
  )

  soumettre = st.form_submit_button("🔍 Obtenir mon diagnostic")

if soumettre:
  # 1. Récupération des valeurs brutes
  donnees_brutes = pd.DataFrame([{
      "Nature_Cheveux": options_nature[q1],
      "Cuir_Chevelu": options_cuir[q2],
      "Porosite": options_porosite[q3],
      "Coiffures_Protectrices": options_coiffures[q4],
      "Frequence_Chaleur": options_chaleur[q5],
      "Frequence_Hydratation": options_hydratation[q6],
  }])

  # 2. Encodage One-Hot et alignement strict sur les colonnes du modèle
  donnees_encodees = pd.get_dummies(donnees_brutes)
  donnees_finales = donnees_encodees.reindex(
      columns=colonnes_modele, fill_value=0
  )

  # 3. Prédiction
  prediction_num = rf.predict(donnees_finales)
  diagnostic = le.inverse_transform(prediction_num)[0]

  st.success(f"### Diagnostic : **{diagnostic.replace('_', ' ')}**")
  st.info(routines.get(diagnostic, "Routine personnalisée recommandée."))
