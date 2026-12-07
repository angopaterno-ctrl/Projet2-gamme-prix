import re
import numpy as np
import pandas as pd


MARQUES_CONNUES = [
    "Apple", "Asus", "Acer", "Dell", "HP", "Hewlett", "Lenovo", "MSI",
    "Toshiba", "Samsung", "Sony", "LG", "Prestigio", "Huawei", "Xiaomi",
    "Microsoft", "Google", "Motorola", "Nokia", "HTC", "Alcatel", "BlackBerry"
]


def _extraire_prix(val) -> float:
    if pd.isna(val):
        return np.nan
    s = str(val).replace(",", "").strip()
    m = re.search(r"(\d+(?:\.\d+)?)", s)
    return float(m.group(1)) if m else np.nan


def _extraire_entier(val) -> float:
    if pd.isna(val):
        return np.nan
    m = re.search(r"(\d+)", str(val))
    return float(m.group(1)) if m else np.nan


def _extraire_marque(titre: str, desc: str) -> str:
    texte = f"{titre or ''} {desc or ''}"
    for marque in MARQUES_CONNUES:
        if re.search(rf"\b{re.escape(marque)}\b", texte, flags=re.IGNORECASE):
            if marque.lower() == "hewlett":
                return "HP"
            if marque.lower() == "hp":
                return "HP"
            if marque.lower() == "msi":
                return "MSI"
            if marque.lower() == "lg":
                return "LG"
            if marque.lower() == "htc":
                return "HTC"
            return marque.capitalize()
    # Si aucune marque connue trouvée, prendre le 1er mot du titre s'il est alphabétique
    if titre:
        premier_mot = re.split(r"[\s\-]+", str(titre).strip())[0]
        if premier_mot.isalpha() and len(premier_mot) >= 2:
            return premier_mot.capitalize()
    return "Autre"


def _extraire_ecran_pouces(texte: str) -> float:
    if not texte:
        return np.nan
    m = re.search(r'(\d{1,2}(?:\.\d{1,2})?)\s*(?:"|\'\'|inch|inches)', texte, flags=re.IGNORECASE)
    if m:
        val = float(m.group(1))
        if 3.0 <= val <= 20.0:
            return val
    return np.nan


def _extraire_cpu(texte: str) -> str:
    t = (texte or "").lower()
    if re.search(r"\bi7\b|core\s*i7", t):
        return "Core i7"
    if re.search(r"\bi5\b|core\s*i5", t):
        return "Core i5"
    if re.search(r"\bi3\b|core\s*i3", t):
        return "Core i3"
    if re.search(r"celeron|pentium|atom", t):
        return "Celeron/Pentium/Atom"
    if re.search(r"\bamd\b|ryzen|a\d-\d+|e\d-\d+", t):
        return "AMD"
    if re.search(r"quad-core|octa-core|snapdragon|exynos|mediatek|cortex|a\d{1,2}\b", t):
        return "Processeur Mobile"
    return "Non spécifié"


def _extraire_type_stockage(texte: str) -> str:
    t = (texte or "").lower()
    if "ssd" in t:
        return "SSD"
    if "hdd" in t or re.search(r"\d+\s*tb\b", t):
        return "HDD"
    if "emmc" in t or "flash" in t:
        return "eMMC/Flash"
    return "Non spécifié"


def _extraire_ram_et_stockage(texte: str, categorie: str) -> tuple[float, float]:
    """
    Extrait (ram_go, stockage_go) de manière déterministe à partir de la description.
    """
    t = (texte or "")
    ram_go = np.nan
    stockage_go = np.nan

    # Recherche explicite de stockage en TB
    tb_matches = re.findall(r"(\d+(?:\.\d+)?)\s*tb\b", t, flags=re.IGNORECASE)
    if tb_matches:
        stockage_go = max(float(x) * 1024 for x in tb_matches)

    # Recherche de toutes les mentions en GB
    gb_matches = re.findall(r"(\d+)\s*gb\b", t, flags=re.IGNORECASE)
    gb_vals = sorted(set(int(x) for x in gb_matches))

    # Cas explicitement annoté RAM
    ram_explicit = re.search(r"(\d+)\s*gb\s*(?:ram|ddr\d|lpddr\d)", t, flags=re.IGNORECASE)
    if ram_explicit:
        ram_go = float(ram_explicit.group(1))

    # Cas explicitement annoté SSD/HDD/eMMC
    sto_explicit = re.search(r"(\d+)\s*gb\s*(?:ssd|hdd|emmc|flash)", t, flags=re.IGNORECASE)
    if sto_explicit and pd.isna(stockage_go):
        stockage_go = float(sto_explicit.group(1))

    if gb_vals:
        if len(gb_vals) >= 2:
            if pd.isna(ram_go) and gb_vals[0] <= 32:
                ram_go = float(gb_vals[0])
            if pd.isna(stockage_go):
                stockage_go = float(gb_vals[-1])
        elif len(gb_vals) == 1:
            val = gb_vals[0]
            if str(categorie).lower() in ["tablets", "phones"]:
                # Sur tablettes/téléphones, un seul chiffre GB >= 16 désigne généralement le stockage
                if val >= 16 and pd.isna(stockage_go):
                    stockage_go = float(val)
                elif val < 16 and pd.isna(ram_go):
                    ram_go = float(val)
            else:
                # Sur laptops : <= 16GB sans TB ni mention SSD est souvent la RAM ; >= 128GB est souvent le stockage
                if val <= 16 and pd.isna(ram_go):
                    ram_go = float(val)
                elif val >= 32 and pd.isna(stockage_go):
                    stockage_go = float(val)

    return ram_go, stockage_go


def nettoyer_donnees(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Fonction unique de nettoyage déterministe (ligne par ligne).
    Peut être appelée indépendamment sur train_raw, test_raw ou un produit Streamlit.
    """
    df = df_raw.copy()

    # Suppression des doublons exacts internes à la base fournie
    if "url_produit" in df.columns:
        df = df.drop_duplicates(subset=["url_produit", "categorie"], keep="first").reset_index(drop=True)
    else:
        df = df.drop_duplicates().reset_index(drop=True)

    # Nettoyage des colonnes numériques de base
    df["prix"] = df["prix_brut"].apply(_extraire_prix) if "prix_brut" in df.columns else np.nan
    df["nb_avis"] = df["nb_avis_brut"].apply(_extraire_entier) if "nb_avis_brut" in df.columns else np.nan
    df["note_etoiles"] = pd.to_numeric(df["note_etoiles_brute"], errors="coerce") if "note_etoiles_brute" in df.columns else np.nan

    # Nettoyage texte
    titre = df["titre_brut"].fillna("").astype(str).str.strip() if "titre_brut" in df.columns else pd.Series("", index=df.index)
    desc = df["description_brute"].fillna("").astype(str).str.strip() if "description_brute" in df.columns else pd.Series("", index=df.index)
    cat = df["categorie"].fillna("Autre").astype(str).str.strip() if "categorie" in df.columns else pd.Series("Autre", index=df.index)

    df["titre"] = titre
    df["description"] = desc
    df["categorie"] = cat

    # Extraction des caractéristiques techniques
    df["marque"] = [_extraire_marque(t, d) for t, d in zip(titre, desc)]
    df["ecran_pouces"] = desc.apply(_extraire_ecran_pouces)
    df["famille_cpu"] = desc.apply(_extraire_cpu)
    df["type_stockage"] = desc.apply(_extraire_type_stockage)

    ram_list, sto_list = [], []
    for d, c in zip(desc, cat):
        r, s = _extraire_ram_et_stockage(d, c)
        ram_list.append(r)
        sto_list.append(s)

    df["ram_go"] = ram_list
    df["stockage_go"] = sto_list
    df["longueur_description"] = desc.str.len()

    # Garde uniquement les lignes dont le prix cible est valide (si colonne prix présente et non vide)
    if "prix_brut" in df.columns:
        df = df.dropna(subset=["prix"]).reset_index(drop=True)

    return df


def calculer_seuils_terciles(df_train_clean: pd.DataFrame) -> tuple[float, float]:
    """Calcule S1 (33%) et S2 (66%) UNIQUEMENT sur le jeu d'entraînement nettoyé."""
    s1 = float(df_train_clean["prix"].quantile(1 / 3))
    s2 = float(df_train_clean["prix"].quantile(2 / 3))
    return round(s1, 2), round(s2, 2)


def assigner_gamme(prix: float, s1: float, s2: float) -> str:
    """Attribue une des 3 gammes de prix à partir des seuils documentés S1 et S2."""
    if prix < s1:
        return "Entrée de gamme"
    elif prix < s2:
        return "Milieu de gamme"
    else:
        return "Haut de gamme"