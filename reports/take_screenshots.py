"""Screenshots of the VoxTel app for the README (headless Chrome, app on localhost:8502)."""
import time
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys

OUT = Path(__file__).parent / "figures"
opts = webdriver.ChromeOptions()
opts.add_argument("--headless=new")
opts.add_argument("--window-size=1080,1500")
opts.add_argument("--hide-scrollbars")
d = webdriver.Chrome(options=opts)
d.get("http://localhost:8502")
time.sleep(25)


def analyse(text, name, height=1500):
    d.set_window_size(1080, height)
    area = d.find_element(By.CSS_SELECTOR, "textarea")
    area.send_keys(Keys.CONTROL, "a")
    area.send_keys(Keys.DELETE)
    area.send_keys(text)
    area.send_keys(Keys.CONTROL, Keys.ENTER)
    time.sleep(1)
    d.find_element(By.XPATH, "//button[.//p[contains(., 'Analyser l')]]").click()
    time.sleep(5)
    d.save_screenshot(str(OUT / name))


analyse("Application nulle, impossible de recharger depuis la mise à jour", "app_1_avis.png")
analyse("Application correcte mais le réseau est instable", "app_1b_mitige.png")
d.find_element(By.XPATH, "//*[contains(text(), 'Analyser un fichier')]").click()
time.sleep(14)
d.set_window_size(1080, 2600)
time.sleep(4)
d.save_screenshot(str(OUT / "app_2_fichier.png"))
d.find_element(By.XPATH, "//*[contains(text(), 'Performance du')]").click()
time.sleep(14)
d.set_window_size(1080, 2250)
time.sleep(4)
d.save_screenshot(str(OUT / "app_3_performance.png"))
d.quit()
print("ok")
