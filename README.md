# Cookie Clicker AI Bot

This project trains an AI agent to play [Cookie Clicker](https://orteil.dashnet.org/cookieclicker/) using **reinforcement learning** and **browser automation**. The bot interacts with the game in real time via **Selenium**, learns which actions lead to higher cookie production, and optimizes strategies like saving vs spending and when to buy upgrades or products.

---

## How It Works

- **Game Interaction**: Uses Selenium to click the cookie, buy products, collect golden cookies, and handle popups.
- **State Representation**: The agent observes `[cookies, cookies per second, golden cookie availability]`.
- **Actions**: The agent can:
  1. Click the main cookie
  2. Buy upgrades
  3. Buy products
  4. Click golden cookies (if any)
- **Learning**: Trains a `DQN` agent using Stable-Baselines3 in a custom OpenAI Gym environment.

---

## 📦 Requirements

Install Python dependencies with:

```bash
pip install -r requirements.txt
