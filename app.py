import json
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nettoyage.nettoyage import nettoyer_donnees


st.set_page_config(
    page_title="Classification Gamme de Prix — Projet 2",
    page_icon="💻",
    layout="wide",
)


@st.cache_resource
def charger_artefacts():
    model = joblib.load("modeles/meilleur_modele.joblib")
    with open("modeles/metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


@st.cache_data
def charger_donnees_propres():
    if os.path.exists("donnees/dataset_clean.csv"):
        return pd.read_csv("donnees/dataset_clean.csv")
    return None


def extraire_importances_groupees(pipeline, features_cat: list[str]) -> pd.DataFrame:
    """Agrège les importances (ou coefficients) par variable d'origine pour une lecture claire."""
    prep = pipeline.named_steps["prep"]
    clf = pipeline.named_steps["clf"]
    noms_colonnes = prep.get_feature_names_out()

    if hasattr(clf, "feature_importances_"):
        valeurs = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        valeurs = np.mean(np.abs(clf.coef_), axis=0)
    else:
        return pd.DataFrame(columns=["Variable", "Importance (%)"])

    groupes = {}
    for nom, val in zip(noms_colonnes, valeurs):
        if nom.startswith("num__"):
            var_origine = nom.replace("num__", "", 1)
        elif nom.startswith("cat__"):
            reste = nom.replace("cat__", "", 1)
            var_origine = reste
            for c in features_cat:
                if reste.startswith(c + "_"):
                    var_origine = c
                    break
        else:
            var_origine = nom
        groupes[var_origine] = groupes.get(var_origine, 0.0) + float(val)

    libelles = {
        "ram_go": "Mémoire RAM (Go)",
        "stockage_go": "Stockage (Go)",
        "ecran_pouces": "Taille écran (pouces)",
        "famille_cpu": "Processeur (CPU)",
        "marque": "Marque",
        "type_stockage": "Type de stockage",
        "categorie": "Catégorie",
        "note_etoiles": "Note étoiles",
        "nb_avis": "Nombre d'avis",
        "longueur_description": "Longueur description",
    }

    total = sum(groupes.values()) or 1.0
    rows = [
        {"Variable": libelles.get(k, k), "Importance (%)": round((v / total) * 100, 1)}
        for k, v in groupes.items()
    ]
    return pd.DataFrame(rows).sort_values("Importance (%)", ascending=False)


def trouver_produits_similaires(df: pd.DataFrame, entree: dict, gamme_predite: str, top_n: int = 5) -> pd.DataFrame:
    """Recherche les produits réels du catalogue les plus proches de la configuration saisie."""
    if df is None or df.empty:
        return pd.DataFrame()

    sous = df[df["categorie"] == entree["categorie"]].copy()
    if sous.empty:
        sous = df.copy()

    score = pd.Series(0.0, index=sous.index)
    score += (sous["gamme_prix"] == gamme_predite).astype(float) * 3.0
    score += (sous["famille_cpu"] == entree["famille_cpu"]).astype(float) * 2.0
    score += (sous["marque"] == entree["marque"]).astype(float) * 1.5
    score += (sous["type_stockage"] == entree["type_stockage"]).astype(float) * 1.0

    if pd.notna(entree["ram_go"]):
        diff_ram = (sous["ram_go"].fillna(entree["ram_go"]) - entree["ram_go"]).abs()
        score -= diff_ram / 16.0
    if pd.notna(entree["stockage_go"]):
        diff_sto = (sous["stockage_go"].fillna(entree["stockage_go"]) - entree["stockage_go"]).abs()
        score -= diff_sto / 512.0

    sous["score_similarite"] = score
    return sous.sort_values(by=["score_similarite", "nb_avis"], ascending=[False, False]).head(top_n)


if not os.path.exists("modeles/meilleur_modele.joblib") or not os.path.exists("modeles/metadata.json"):
    st.error("Le modèle entraîné ou metadata.json est introuvable. Exécutez d'abord le notebook de modélisation.")
    st.stop()

model, meta = charger_artefacts()
df_clean = charger_donnees_propres()

s1 = meta["seuils"]["s1"]
s2 = meta["seuils"]["s2"]
ordre_gammes = meta["gammes"]
effectifs = meta["effectifs_bruts_par_categorie"]

# ==================== BARRE LATÉRALE ====================
with st.sidebar:
    st.header("📌 Projet 2 — Web Scraping & ML")
    st.write(f"**Modèle actif :** {meta['meilleur_modele']}")
    for row in meta.get("scores_test", []):
        if row["Modèle"] == meta["meilleur_modele"]:
            st.metric("Précision (Test)", f"{row['Test Accuracy']*100:.1f} %")
            st.metric("F1-macro (Test)", f"{row['Test F1-macro']:.2f}")

    st.divider()
    st.subheader("Seuils des gammes (Train)")
    st.write(f"• **Entrée :** < {s1} $")
    st.write(f"• **Milieu :** {s1} $ à {s2} $")
    st.write(f"• **Haut :** ≥ {s2} $")

    st.divider()
    st.subheader("Taille des échantillons")
    for cat, n in effectifs.items():
        badge = "✅" if n >= 30 else "⚠️ Insuffisant"
        st.write(f"• **{cat}** : {n} ({badge})")

    st.caption("Le prix n'est jamais utilisé comme variable d'entrée lors de la prédiction.")

# ==================== EN-TÊTE ====================
st.title("💻 Classification & Analyse des Produits Électroniques")
st.caption(
    "Catalogue dynamique collecté par Selenium sur webscraper.io | "
    "Séparation stricte Train/Test avant nettoyage | Prédiction sans le prix"
)

onglet_pred, onglet_tendances, onglet_audit = st.tabs([
    "🔮 Simulateur & Comparateur",
    "📈 Tendances du catalogue",
    "🧪 Audit ML & Méthodologie",
])

# ==================== ONGLET 1 : SIMULATEUR & COMPARATEUR ====================
with onglet_pred:
    mode_saisie = st.radio(
        "Choisissez le mode de saisie :",
        [
            "📝 Formulaire guidé des caractéristiques",
            "📋 Coller une description brute (test en direct de nettoyer_donnees)",
        ],
        horizontal=True,
    )

    X_nouveau = None
    lancer_prediction = False
    categorie_choisie = "Laptops"

    if mode_saisie.startswith("📝"):
        with st.form("formulaire_produit"):
            col1, col2, col3 = st.columns(3)

            with col1:
                categorie_choisie = st.selectbox("Catégorie", options=meta["categories_disponibles"])
                marques = sorted(set(meta["marques_disponibles"] + ["Autre"]))
                marque = st.selectbox("Marque", options=marques)
                famille_cpu = st.selectbox("Processeur (famille CPU)", options=meta["cpus_disponibles"])

            with col2:
                type_stockage = st.selectbox("Type de stockage", options=meta["stockages_disponibles"])
                ram_go = st.number_input("Mémoire RAM (Go)", min_value=1.0, max_value=128.0, value=8.0, step=1.0)
                stockage_go = st.number_input("Capacité de stockage (Go)", min_value=8.0, max_value=4096.0, value=256.0, step=16.0)

            with col3:
                ecran_pouces = st.number_input("Taille d'écran (pouces)", min_value=3.5, max_value=18.5, value=15.6, step=0.1)
                note_etoiles = st.slider("Note client (étoiles)", min_value=1, max_value=5, value=3)
                nb_avis = st.number_input("Nombre d'avis", min_value=0, max_value=100, value=5, step=1)

            description_exemple = st.text_input(
                "Description courte (optionnelle — sert uniquement à calculer sa longueur)",
                value="15.6 inch FHD, Core i5, 8GB RAM, 256GB SSD",
            )
            lancer_prediction = st.form_submit_button("🎯 Prédire la gamme et comparer au marché")

        if lancer_prediction:
            X_nouveau = pd.DataFrame([{
                "ram_go": float(ram_go),
                "stockage_go": float(stockage_go),
                "ecran_pouces": float(ecran_pouces),
                "nb_avis": float(nb_avis),
                "note_etoiles": float(note_etoiles),
                "longueur_description": len(description_exemple.strip()) if description_exemple.strip() else 65,
                "categorie": categorie_choisie,
                "marque": marque,
                "famille_cpu": famille_cpu,
                "type_stockage": type_stockage,
            }])

    else:
        st.info(
            "Collez une fiche produit brute (comme sur le site e-commerce). "
            "L'application appelle **la même fonction `nettoyer_donnees()`** que le pipeline d'entraînement/test."
        )
        with st.form("formulaire_brut"):
            c1, c2 = st.columns([1, 2])
            with c1:
                categorie_choisie = st.selectbox("Catégorie du produit", options=meta["categories_disponibles"])
                titre_brut = st.text_input("Titre brut", value="Lenovo ThinkPad L570")
                note_brute = st.slider("Note (étoiles)", min_value=1, max_value=5, value=4)
                avis_brut = st.text_input("Texte avis brut", value="7 reviews")
            with c2:
                desc_brute = st.text_area(
                    "Description brute",
                    value='Lenovo ThinkPad L570, 15.6" FHD, Core i7-7500U, 8GB, 256GB SSD, Windows 10 Pro',
                    height=130,
                )
            lancer_prediction = st.form_submit_button("⚙️ Nettoyer en direct et prédire la gamme")

        if lancer_prediction:
            df_brut_saisi = pd.DataFrame([{
                "categorie": categorie_choisie,
                "titre_brut": titre_brut,
                "description_brute": desc_brute,
                "nb_avis_brut": avis_brut,
                "note_etoiles_brute": str(note_brute),
            }])
            df_nettoye_live = nettoyer_donnees(df_brut_saisi)
            st.markdown("##### Caractéristiques extraites automatiquement par `nettoyer_donnees()` :")
            st.dataframe(
                df_nettoye_live[["categorie", "marque", "famille_cpu", "ram_go", "stockage_go", "type_stockage", "ecran_pouces", "note_etoiles", "nb_avis"]],
                hide_index=True,
            )
            X_nouveau = df_nettoye_live[meta["features"]].copy()

    # Vérification systématique de la taille d'échantillon
    n_cat = effectifs.get(categorie_choisie, 0)
    if n_cat < 30:
        st.warning(
            f"⚠️ **Attention — Échantillon insuffisant pour '{categorie_choisie}' :** "
            f"seulement **{n_cat} produits** disponibles dans le catalogue scrapé (< 30). "
            f"Les résultats doivent être interprétés avec prudence."
        )

    if lancer_prediction and X_nouveau is not None:
        gamme_predite = model.predict(X_nouveau)[0]
        probas_brutes = model.predict_proba(X_nouveau)[0]
        proba_par_classe = dict(zip(model.classes_, probas_brutes))

        plages = {
            "Entrée de gamme": f"< {s1} $",
            "Milieu de gamme": f"entre {s1} $ et {s2} $",
            "Haut de gamme": f"≥ {s2} $",
        }

        st.success(f"### 🎯 Gamme prédite : **{gamme_predite}** ({plages.get(gamme_predite, '')})")

        # Ligne 1 : Probabilités + Positionnement marché
        col_proba, col_pos = st.columns([1, 1.2])

        df_probas = pd.DataFrame([
            {
                "Gamme": g,
                "Plage": plages[g],
                "Probabilité (%)": round(proba_par_classe.get(g, 0.0) * 100, 2),
            }
            for g in ordre_gammes
        ])

        with col_proba:
            st.markdown("#### Probabilités par classe")
            for _, row in df_probas.iterrows():
                st.write(f"**{row['Gamme']}** ({row['Plage']}) : **{row['Probabilité (%)']} %**")
                st.progress(min(max(float(row["Probabilité (%)"]) / 100.0, 0.0), 1.0))

            if df_clean is not None:
                sous_gamme = df_clean[(df_clean["categorie"] == categorie_choisie) & (df_clean["gamme_prix"] == gamme_predite)]
                if sous_gamme.empty:
                    sous_gamme = df_clean[df_clean["gamme_prix"] == gamme_predite]
                if not sous_gamme.empty:
                    st.info(
                        f"💡 **Repère réel du marché ({categorie_choisie} — {gamme_predite}) :**\n\n"
                        f"Prix médian observé : **{sous_gamme['prix'].median():.2f} $** "
                        f"(fourchette de {sous_gamme['prix'].min():.2f} $ à {sous_gamme['prix'].max():.2f} $ "
                        f"sur {len(sous_gamme)} produits)."
                    )

        with col_pos:
            st.markdown(f"#### Positionnement sur le marché ({categorie_choisie})")
            if df_clean is not None:
                sous_cat = df_clean[df_clean["categorie"] == categorie_choisie]
                fig_pos, ax_pos = plt.subplots(figsize=(6.5, 3.6))
                ax_pos.hist(sous_cat["prix"], bins=15, color="#B0C4DE", edgecolor="white", label="Produits du catalogue")

                prix_max = max(float(sous_cat["prix"].max()), s2 * 1.15)
                if gamme_predite == "Entrée de gamme":
                    ax_pos.axvspan(0, s1, color="#4C78A8", alpha=0.22, label="Zone prédite (Entrée)")
                elif gamme_predite == "Milieu de gamme":
                    ax_pos.axvspan(s1, s2, color="#F58518", alpha=0.22, label="Zone prédite (Milieu)")
                else:
                    ax_pos.axvspan(s2, prix_max, color="#54A24B", alpha=0.22, label="Zone prédite (Haut)")

                ax_pos.axvline(s1, color="darkorange", linestyle="--", linewidth=1.8, label=f"S1 = {s1}$")
                ax_pos.axvline(s2, color="crimson", linestyle="--", linewidth=1.8, label=f"S2 = {s2}$")
                ax_pos.set_xlabel("Prix ($)")
                ax_pos.set_ylabel("Nombre de produits")
                ax_pos.legend(fontsize=8)
                plt.tight_layout()
                st.pyplot(fig_pos)
                plt.close(fig_pos)

        # Ligne 2 : Produits similaires + Interprétabilité
        st.divider()
        col_sim, col_imp = st.columns([1.3, 1])

        with col_sim:
            st.markdown("#### 🔍 Produits réels les plus similaires dans le catalogue")
            entree_dict = X_nouveau.iloc[0].to_dict()
            df_sim = trouver_produits_similaires(df_clean, entree_dict, gamme_predite, top_n=5)
            if not df_sim.empty:
                st.dataframe(
                    df_sim[["titre", "marque", "prix", "gamme_prix", "ram_go", "stockage_go", "note_etoiles", "nb_avis", "url_produit"]],
                    hide_index=True,
                    column_config={
                        "prix": st.column_config.NumberColumn("Prix ($)", format="%.2f $"),
                        "url_produit": st.column_config.LinkColumn("Fiche web", display_text="Voir produit"),
                    },
                )

        with col_imp:
            st.markdown("#### 🧠 Critères les plus influents du modèle")
            df_imp = extraire_importances_groupees(model, ["categorie", "marque", "famille_cpu", "type_stockage"]).head(7)
            fig_imp, ax_imp = plt.subplots(figsize=(5.5, 3.4))
            ax_imp.barh(df_imp["Variable"], df_imp["Importance (%)"], color="#4C78A8")
            ax_imp.invert_yaxis()
            ax_imp.set_xlabel("Poids relatif (%)")
            for i, v in enumerate(df_imp["Importance (%)"]):
                ax_imp.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=8)
            ax_imp.set_xlim(0, max(df_imp["Importance (%)"].max() * 1.18, 10))
            plt.tight_layout()
            st.pyplot(fig_imp)
            plt.close(fig_imp)

# ==================== ONGLET 2 : TENDANCES DU CATALOGUE ====================
with onglet_tendances:
    if df_clean is None or df_clean.empty:
        st.warning("Le fichier donnees/dataset_clean.csv est introuvable.")
    else:
        st.subheader("Exploration & Tendances réelles du catalogue collecté")
        st.caption(
            "Toutes les tendances ci-dessous proviennent uniquement des données collectées "
            "(prix, caractéristiques techniques, nombre d'avis et notes). Aucune donnée d'achat non disponible n'est simulée."
        )

        f1, f2, f3 = st.columns(3)
        with f1:
            cats_filtre = st.multiselect("Filtrer par Catégorie", options=sorted(df_clean["categorie"].unique()), default=sorted(df_clean["categorie"].unique()))
        with f2:
            gammes_filtre = st.multiselect("Filtrer par Gamme", options=ordre_gammes, default=ordre_gammes)
        with f3:
            marques_dispo = sorted(df_clean["marque"].unique())
            marques_filtre = st.multiselect("Filtrer par Marque (toutes par défaut)", options=marques_dispo, default=[])

        df_filtre = df_clean[df_clean["categorie"].isin(cats_filtre) & df_clean["gamme_prix"].isin(gammes_filtre)]
        if marques_filtre:
            df_filtre = df_filtre[df_filtre["marque"].isin(marques_filtre)]

        # KPI Cards
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Produits affichés", f"{len(df_filtre)}")
        k2.metric("Prix médian", f"{df_filtre['prix'].median():.2f} $" if len(df_filtre) else "—")
        k3.metric("Note moyenne", f"{df_filtre['note_etoiles'].mean():.2f} / 5" if len(df_filtre) else "—")
        k4.metric("Total avis clients", f"{int(df_filtre['nb_avis'].fillna(0).sum())}" if len(df_filtre) else "0")

        if not df_filtre.empty:
            g1, g2 = st.columns(2)

            with g1:
                st.markdown("##### Tendance du prix moyen selon la RAM (Go)")
                df_ram = df_filtre.dropna(subset=["ram_go"]).groupby("ram_go")["prix"].agg(["mean", "median", "count"]).reset_index()
                if not df_ram.empty:
                    fig_r, ax_r = plt.subplots(figsize=(6, 3.8))
                    ax_r.plot(df_ram["ram_go"], df_ram["mean"], marker="o", linewidth=2, label="Prix moyen ($)")
                    ax_r.plot(df_ram["ram_go"], df_ram["median"], marker="s", linestyle="--", linewidth=1.8, label="Prix médian ($)")
                    ax_r.set_xlabel("Mémoire RAM (Go)")
                    ax_r.set_ylabel("Prix ($)")
                    ax_r.legend()
                    ax_r.grid(True, alpha=0.3)
                    plt.tight_layout()
                    st.pyplot(fig_r)
                    plt.close(fig_r)
                else:
                    st.info("Pas assez de données RAM pour la sélection.")

            with g2:
                st.markdown("##### Engouement (avis) et prix moyen par Marque (Top 8)")
                df_mq = (
                    df_filtre.groupby("marque")
                    .agg(total_avis=("nb_avis", "sum"), prix_moyen=("prix", "mean"), nb_produits=("titre", "count"))
                    .sort_values("nb_produits", ascending=False)
                    .head(8)
                    .reset_index()
                )
                if not df_mq.empty:
                    fig_m, ax_m = plt.subplots(figsize=(6, 3.8))
                    ax_m.barh(df_mq["marque"], df_mq["total_avis"], color="#54A24B")
                    ax_m.invert_yaxis()
                    ax_m.set_xlabel("Nombre total d'avis clients (proxy de popularité)")
                    plt.tight_layout()
                    st.pyplot(fig_m)
                    plt.close(fig_m)

            st.markdown("##### Catalogue détaillé filtré")
            st.dataframe(
                df_filtre[["categorie", "titre", "marque", "prix", "gamme_prix", "ram_go", "stockage_go", "famille_cpu", "note_etoiles", "nb_avis", "url_produit"]],
                hide_index=True,
                column_config={
                    "prix": st.column_config.NumberColumn("Prix ($)", format="%.2f $"),
                    "url_produit": st.column_config.LinkColumn("Fiche web", display_text="Ouvrir"),
                },
            )

            csv_bytes = df_filtre.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Télécharger la sélection en CSV",
                data=csv_bytes,
                file_name="produits_filtres.csv",
                mime="text/csv",
            )

# ==================== ONGLET 3 : AUDIT ML & MÉTHODOLOGIE ====================
with onglet_audit:
    st.subheader("Vérification de la taille des catégories et limites du jeu de données")

    df_eff = pd.DataFrame([
        {
            "Catégorie": cat,
            "Effectif collecté": n,
            "Statut échantillon (seuil ≥ 30)": "Suffisant" if n >= 30 else "⚠️ Insuffisant",
        }
        for cat, n in effectifs.items()
    ])
    st.dataframe(df_eff, hide_index=True)

    insuffisantes = [f"{cat} ({n})" for cat, n in effectifs.items() if n < 30]
    if insuffisantes:
        st.warning(
            "Échantillons insuffisants détectés sur : **" + ", ".join(insuffisantes) + "**. "
            "Le modèle est donc majoritairement représentatif des ordinateurs portables (Laptops)."
        )

    st.subheader("Définition documentée des 3 gammes (calculée uniquement sur Train)")
    st.latex(r"\text{Gamme} = \begin{cases} \text{Entrée de gamme} & \text{si } \text{prix} < S_1 \\ \text{Milieu de gamme} & \text{si } S_1 \le \text{prix} < S_2 \\ \text{Haut de gamme} & \text{si } \text{prix} \ge S_2 \end{cases}")
    st.info(f"**S₁ = {s1} $** (33ᵉ percentile sur Train) | **S₂ = {s2} $** (66ᵉ percentile sur Train)")

    st.subheader("Performances comparées sur le jeu de Test (gelé avant nettoyage)")
    st.dataframe(pd.DataFrame(meta["scores_test"]), hide_index=True)

    st.subheader("Importance globale des variables (Modèle sélectionné)")
    st.dataframe(extraire_importances_groupees(model, ["categorie", "marque", "famille_cpu", "type_stockage"]), hide_index=True)
