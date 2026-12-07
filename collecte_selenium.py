import os
import time
from datetime import datetime
import pandas as pd

from selenium import webdriver
from selenium.webdriver.edge.options import Options as EdgeOptions
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, ElementClickInterceptedException


BASE_URL = "https://webscraper.io/test-sites/e-commerce/scroll/computers/laptops"


def init_driver(headless: bool = False) -> webdriver.Edge:
    """Initialise Microsoft Edge maximisé (headless=False pour voir la démo Selenium)."""
    options = EdgeOptions()
    options.add_argument("--start-maximized")
    options.add_argument("--window-size=1920,1080")
    if headless:
        options.add_argument("--headless=new")
    return webdriver.Edge(options=options)


def get_cards(driver: webdriver.Edge):
    """Retourne les cartes produits sans doublon de sélecteur."""
    cards = driver.find_elements(By.CSS_SELECTOR, "div.product-wrapper")
    if not cards:
        cards = driver.find_elements(By.CSS_SELECTOR, "div.thumbnail")
    return cards


def safe_click(driver: webdriver.Edge, element) -> None:
    """Centre l'élément à l'écran avant de cliquer pour éviter qu'une barre fixe ne bloque le clic."""
    driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", element)
    time.sleep(0.3)
    try:
        element.click()
    except ElementClickInterceptedException:
        driver.execute_script("arguments[0].click();", element)


def scroll_until_end(driver: webdriver.Edge, pause: float = 1.5, max_retries: int = 3) -> None:
    """Défile vers le bas jusqu'à ce qu'aucun nouveau produit ne se charge."""
    wait = WebDriverWait(driver, 10)
    wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "div.product-wrapper, div.thumbnail")))

    last_count = 0
    retries = 0

    while retries < max_retries:
        cards = get_cards(driver)
        if cards:
            driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", cards[-1])
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(pause)

        new_cards = get_cards(driver)
        if len(new_cards) > last_count:
            last_count = len(new_cards)
            retries = 0
        else:
            retries += 1


def extract_products_from_current_page(driver: webdriver.Edge, categorie: str) -> list[dict]:
    """Extrait les données brutes des cartes produits affichées sur la page courante."""
    scroll_until_end(driver)
    cards = get_cards(driver)
    url_categorie = driver.current_url
    date_collecte = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    rows = []
    for card in cards:
        try:
            title_el = card.find_element(By.CSS_SELECTOR, "a.title")
            titre = title_el.get_attribute("title") or title_el.text
            url_produit = title_el.get_attribute("href")
        except Exception:
            titre, url_produit = None, None

        try:
            prix_brut = card.find_element(By.CSS_SELECTOR, "h4.price, .price").text
        except Exception:
            prix_brut = None

        try:
            description_brute = card.find_element(By.CSS_SELECTOR, "p.description").text
        except Exception:
            description_brute = None

        nb_avis_brut = None
        review_els = card.find_elements(By.CSS_SELECTOR, "div.ratings p.review-count")
        if review_els:
            nb_avis_brut = review_els[0].text

        note_brut = None
        rating_els = card.find_elements(By.CSS_SELECTOR, "div.ratings p[data-rating]")
        if rating_els:
            note_brut = rating_els[0].get_attribute("data-rating")
        else:
            stars = card.find_elements(By.CSS_SELECTOR, "div.ratings span.ws-icon-star, div.ratings span.glyphicon-star")
            if stars:
                note_brut = str(len(stars))

        rows.append({
            "categorie": categorie,
            "titre_brut": titre,
            "description_brute": description_brute,
            "prix_brut": prix_brut,
            "nb_avis_brut": nb_avis_brut,
            "note_etoiles_brute": note_brut,
            "url_produit": url_produit,
            "url_categorie": url_categorie,
            "date_collecte": date_collecte,
        })

    print(f"[INFO] Catégorie '{categorie}' ({url_categorie}) : {len(rows)} produits collectés.")
    return rows


def scrape_all_categories(output_path: str = "donnees/donnees_brutes.csv", headless: bool = False) -> pd.DataFrame:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    driver = init_driver(headless=headless)
    wait = WebDriverWait(driver, 10)
    all_rows = []

    try:
        # 1. Laptops
        driver.get(BASE_URL)
        all_rows.extend(extract_products_from_current_page(driver, "Laptops"))

        # Remonte en haut avant d'utiliser le menu latéral
        driver.execute_script("window.scrollTo(0, 0);")
        time.sleep(0.5)

        # 2. Tablets
        try:
            tablets_link = wait.until(
                EC.presence_of_element_located((By.XPATH, "//ul[@id='side-menu']//a[contains(@href, '/computers/tablets')]"))
            )
            safe_click(driver, tablets_link)
            wait.until(EC.url_contains("/computers/tablets"))
            all_rows.extend(extract_products_from_current_page(driver, "Tablets"))
        except TimeoutException:
            print("[WARN] Sous-catégorie Tablets introuvable via la navigation.")

        # Remonte en haut avant d'ouvrir Phones
        driver.execute_script("window.scrollTo(0, 0);")
        time.sleep(0.5)

        # 3. Phones
        try:
            phones_menu = wait.until(
                EC.presence_of_element_located((By.XPATH, "//ul[@id='side-menu']//a[contains(@href, '/phones') and contains(@class, 'category-link')]"))
            )
            safe_click(driver, phones_menu)
            time.sleep(1.0)

            sub_links = driver.find_elements(By.XPATH, "//ul[@id='side-menu']//a[contains(@href, '/phones/')]")
            sub_hrefs = [el.get_attribute("href") for el in sub_links if el.get_attribute("href")]

            if sub_hrefs:
                for href in sub_hrefs:
                    rel = href.replace("https://webscraper.io", "")
                    sub_el = wait.until(
                        EC.presence_of_element_located((By.XPATH, f"//ul[@id='side-menu']//a[@href='{rel}' or @href='{href}']"))
                    )
                    safe_click(driver, sub_el)
                    time.sleep(1.0)
                    all_rows.extend(extract_products_from_current_page(driver, "Phones"))
                    driver.execute_script("window.scrollTo(0, 0);")
                    time.sleep(0.5)
            else:
                all_rows.extend(extract_products_from_current_page(driver, "Phones"))
        except TimeoutException:
            print("[WARN] Catégorie Phones introuvable via la navigation.")

    finally:
        driver.quit()

    df_raw = pd.DataFrame(all_rows)
    df_raw.to_csv(output_path, index=False, encoding="utf-8")
    print(f"\n[OK] Base brute sauvegardée dans '{output_path}' ({len(df_raw)} lignes).")
    return df_raw


if __name__ == "__main__":
    scrape_all_categories(output_path="donnees/donnees_brutes.csv", headless=False)