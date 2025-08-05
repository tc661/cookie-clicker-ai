from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import time
import numpy as np
import gym
from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import DummyVecEnv

# Open Chrome and go to Cookie Clicker
driver = webdriver.Chrome()
driver.get("https://orteil.dashnet.org/cookieclicker/")
time.sleep(2.5)  # Wait for the game to load
print("Loaded Cookie Clicker!")

# Handle pop-ups
def handle_popups():
    for xpath, desc in [("//a[contains(text(), 'Got it!')]", "Got it!"),
                         ("//button[contains(., 'Consent')]", "Cookie Consent"),
                         ("//div[@id='langSelect-EN']", "Language Selection")]:
        try:
            btn = WebDriverWait(driver, 5).until(EC.element_to_be_clickable((By.XPATH, xpath)))
            btn.click()
            time.sleep(1)
            print(f"Clicked {desc}!")
        except:
            print(f"No {desc} found!")

handle_popups()

cookie = WebDriverWait(driver, 5).until(EC.element_to_be_clickable((By.ID, "bigCookie")))

# Retrieve product prices
def get_product_prices():
    products = driver.find_elements(By.CSS_SELECTOR, ".product.unlocked")
    prices = {}
    for i, product in enumerate(products):
        try:
            cost_text = product.find_element(By.CLASS_NAME, "price").text.replace(",", "")
            prices[i] = float(cost_text)
        except:
            prices[i] = float("inf")
    return prices

# Compare prices before and after upgrades
def compare_product_prices_with_upgrade():
    original_prices = get_product_prices()
    upgrades = driver.find_elements(By.CSS_SELECTOR, ".upgrade.enabled")
    if upgrades:
        upgrades[-1].click()
        print("💎 Bought an upgrade!")
        time.sleep(1)
        new_prices = get_product_prices()
        return {i: new_prices[i] - original_prices[i] for i in original_prices}
    return None

# Click functions
def click_cookie():
    print("Clicking the cookie!")
    cookie.click()

def click_golden_cookie():
    try:
        golden_cookie = driver.find_element(By.CSS_SELECTOR, ".shimmer")
        golden_cookie.click()
        print("Clicked a golden cookie!")
    except:
        print("No golden cookie available!")

# Purchase functions
def buy_upgrade():
    upgrades = driver.find_elements(By.CSS_SELECTOR, ".upgrade.enabled")
    if upgrades and get_game_state(driver)[0] >= float(upgrades[-1].find_element(By.CLASS_NAME, "price").text.replace(",", "")):
        upgrades[-1].click()
        print("Bought an upgrade!")
    else:
        print("Can't afford an upgrade!")

def buy_product():
    products = driver.find_elements(By.CSS_SELECTOR, ".product.unlocked.enabled")
    if products and get_game_state(driver)[0] >= float(products[-1].find_element(By.CLASS_NAME, "price").text.replace(",", "")):
        products[-1].click()
        print("Bought a product!")
    else:
        print("Can't afford a product!")

# Get game state
def get_game_state(driver):
    try:
        cookies_total = float(driver.find_element(By.ID, "cookies").text.split(" ")[0].replace(",", ""))
        cps_total = float(driver.find_element(By.ID, "cookiesPerSecond").text.split(": ")[1].replace(",", ""))
        golden_cookie_count = len(driver.find_elements(By.CSS_SELECTOR, ".shimmer"))
        return [cookies_total, cps_total, golden_cookie_count]
    except:
        return [0, 0, 0]

# Define environment class
class CookieClickerEnv(gym.Env):
    def __init__(self):
        super(CookieClickerEnv, self).__init__()
        self.action_space = gym.spaces.Discrete(4)
        self.observation_space = gym.spaces.Box(low=0, high=np.inf, shape=(3,), dtype=np.float32)
        print("Clicking 100 cookies manually to start!")
        for _ in range(100):
            click_cookie()
        time.sleep(0.5)

    def step(self, action):
        actions = ["Clicking cookie", "💎 Buying upgrade", "🏭 Buying product", "✨ Clicking golden cookie"]
        print(f"Performing action: {actions[action]}")
        if action == 0:
            click_cookie()
        elif action == 1:
            buy_upgrade()
        elif action == 2:
            buy_product()
        elif action == 3:
            click_golden_cookie()
        
        time.sleep(0.1)
        new_state = get_game_state(driver)
        reward = new_state[1]
        print(f"New state: {new_state}, Reward: {reward}")
        return np.array(new_state), reward, False, {}

    def reset(self):
        print("Game reset. Fetching initial state...")
        return np.array(get_game_state(driver))

# Create and train the model
env = DummyVecEnv([lambda: CookieClickerEnv()])
model = DQN("MlpPolicy", env, verbose=1)
print("Training the model for 20000 timesteps!")
model.learn(total_timesteps=20000)

driver.quit()
print("Training complete! Browser closed.")
