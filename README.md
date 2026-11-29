# horse_betfair_bot

A Betfair Exchange betting bot for **GB and Irish horse racing**, controlled entirely from Telegram.

A model built from a year of race results ranks every runner. In the last few minutes before each race the bot reads the live Betfair market, applies a set of filters, and backs the model's top two horses with equal stakes. It starts in **paper mode**: it logs what it would have bet and doesn't place real bets until you switch to live from Telegram.

---

## Contents

- [How it works](#how-it-works)
- [What you need](#what-you-need)
- [Setup](#setup)
  - [1. Racing API account](#1-racing-api-account)
  - [2. Betfair account, app key and certificate](#2-betfair-account-app-key-and-certificate)
  - [3. Telegram bot](#3-telegram-bot)
  - [4. Fill in .env](#4-fill-in-env)
- [Running it](#running-it)
  - [Locally (Mac / Linux / Windows)](#locally-mac--linux--windows)
  - [On a Raspberry Pi or Linux server (deploy script)](#on-a-raspberry-pi-or-linux-server-deploy-script)
  - [On a server without the deploy script (systemd)](#on-a-server-without-the-deploy-script-systemd)
- [Using it from Telegram](#using-it-from-telegram)
- [Project layout](#project-layout)
- [Configuration](#configuration)

---

## How it works

**Each morning (09:00)** it downloads the day's GB/IRE racecards, updates the results history, rebuilds the model's predictions and matches every race to its Betfair market. You get a morning message in Telegram.

**For each race:**

| When | What happens |
|---|---|
| T-15 min | Re-runs the model (non-runners change things) and starts watching the Betfair market |
| T-10 min | Records every runner's Betfair price as the baseline for drift checks |
| T-3.5 → T-1.5 min | Decides and places the bets (waits if the market is suspended) |
| T-1 min | Anything still unmatched moves to Betfair SP (minimum 2.02) |
| After the race | Settles from Betfair's result and sends you the P/L |

**Which horses:** normally the model's #1 and #2, with equal stakes.
- #1 at evens or shorter → back **#2 alone**
- Novice / maiden / beginners' race with #1 at 3.0 or shorter → back **#2 + #3**
- Daytime all-weather races aren't bet. The evening all-weather session is, unless you switch it off for the night.

**Filters:** the race is skipped if under £5,000 has been matched. A horse is dropped if it's at evens or shorter, over 8.0, has drifted more than 15% since T-10, or has a back/lay gap over 3 ticks.

**Stakes:** a ladder based on your Betfair balance (£5 per horse to start, then £10 at £500, £20 at £1,000, £40, £80 and £100). Each step has a gap below it, so one losing race doesn't drop you straight back down. The stake is also capped at what Betfair has available at the price. There's an optional daily stop when live: no more bets once you're down half the day's starting balance.

---

## What you need

- **Python 3.11+**
- A **[Racing API](https://www.theracingapi.com)** account. The **Standard** plan or higher is needed for racecards and results.
- A **Betfair Exchange** account (UK/IE) with an **application key** and a **client certificate** for non-interactive login
- A **Telegram** account
- For running 24/7: a Raspberry Pi (4 or 5 recommended) or any small Linux server

---

## Setup

```bash
git clone https://github.com/AlexAnderson220994/horse_betfair_bot.git
cd horse_betfair_bot
cp .env.example .env        # you'll fill this in below
```

### 1. Racing API account

Sign up at [theracingapi.com](https://www.theracingapi.com) and pick the Standard plan (or higher). Put your API username and password in `.env`:

```
RACING_API_USERNAME=...
RACING_API_PASSWORD=...
```

### 2. Betfair account, app key and certificate

The bot logs in to Betfair without a browser, which needs an **app key** and a **self-signed client certificate**.

**App key**
1. Log in to Betfair, then open the [Accounts API visualiser](https://apps.betfair.com/visualisers/api-ng-account-operations/).
2. Your session token is filled in automatically. Choose `createDeveloperAppKeys`, enter an app name and execute.
3. Copy the **live** app key (not the delayed one) into `BETFAIR_APP_KEY`.

**Certificate**

Create the certificate inside the `certs/` folder:

```bash
cd certs
openssl genrsa -out client-2048.key 2048
openssl req -new -key client-2048.key -out client-2048.csr      # press Enter through the questions
openssl x509 -req -days 3650 -in client-2048.csr -signkey client-2048.key -out client-2048.crt
cd ..
```

Then upload `client-2048.crt` to Betfair: **My Account → Security Settings → Automated Betting Program Access → Edit**, choose the file, and upload.

In `.env`:

```
BETFAIR_USERNAME=...
BETFAIR_PASSWORD=...
BETFAIR_APP_KEY=...
BETFAIR_CERTS_DIR=certs
```

`certs/` is in `.gitignore`. Never commit the `.key` or `.crt`.

### 3. Telegram bot

1. In Telegram, message **[@BotFather](https://t.me/BotFather)** → `/newbot` → follow the prompts. It gives you a **token**.
2. Send your new bot any message (e.g. "hi").
3. Get your **chat ID** by opening this in a browser (with your token in place):
   `https://api.telegram.org/bot<YOUR_TOKEN>/getUpdates`
   and copying the number at `"chat":{"id": ...}`.

```
TELEGRAM_BOT_TOKEN=...
TELEGRAM_CHAT_ID=...
```

The bot only responds to that chat ID.

**Optional:** create a second bot the same way and put its token in `TF_TELEGRAM_BOT_TOKEN` to get the 🎯 top-finish suggestions there (manual "both horses to finish top N" bets). Leave it blank to turn that off.

### 4. Fill in .env

Your finished `.env` should have every value filled in (see [.env.example](.env.example)). It's in `.gitignore`, so it is never committed.

---

## Running it

> Only run **one copy** of the bot at a time. Two copies would both place bets.

### Locally (Mac / Linux / Windows)

```bash
python3 -m venv venv
source venv/bin/activate              # Windows: venv\Scripts\activate
pip install -r requirements.txt

# first time only: download a year of results and build the model (10-30 minutes)
python -c "from racing import pipeline; pipeline.update_results(log=print); pipeline.rebuild()"

python bot.py
```

Leave it running. It sends a message to Telegram when it starts. The computer has to stay on and awake during racing hours, so for real use a Pi or server is better.

### On a Raspberry Pi or Linux server (deploy script)

`deploy.sh` runs on your own computer and sets everything up on the server over SSH. It copies the code, `.env` and certs, creates a venv, builds the model data, and runs the bot in `tmux` with automatic restarts and start-on-boot.

**Server preparation** (once, on the Pi/server):

```bash
sudo apt update && sudo apt install -y python3 python3-venv python3-pip tmux rsync
```

Make sure you can `ssh user@host` from your computer without a password (`ssh-copy-id user@host`).

**Tell the script where to deploy.** Create `deploy.conf` next to `deploy.sh` (it's git-ignored):

```bash
DEPLOY_HOST=pi@raspberrypi.local
DEPLOY_DIR=/home/pi/horse_betfair_bot
```

**Deploy:**

```bash
./deploy.sh start      # first time: copies everything, builds data, starts the bot
./deploy.sh status     # is it running? last log lines
./deploy.sh logs       # follow the log
./deploy.sh update     # after changing code: copy + restart (keeps data and bot state)
./deploy.sh restart
./deploy.sh stop
./deploy.sh session    # attach to tmux (Ctrl+B then D to detach)
```

### On a server without the deploy script (systemd)

```bash
git clone https://github.com/AlexAnderson220994/horse_betfair_bot.git
cd horse_betfair_bot
cp .env.example .env && nano .env          # fill in
# copy client-2048.crt and client-2048.key into certs/
python3 -m venv venv && venv/bin/pip install -r requirements.txt
venv/bin/python -c "from racing import pipeline; pipeline.update_results(log=print); pipeline.rebuild()"
```

Create `/etc/systemd/system/horse-bot.service` (change `User` and the paths):

```ini
[Unit]
Description=horse_betfair_bot
After=network-online.target
Wants=network-online.target

[Service]
User=pi
WorkingDirectory=/home/pi/horse_betfair_bot
ExecStart=/home/pi/horse_betfair_bot/venv/bin/python bot.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now horse-bot
journalctl -u horse-bot -f        # logs
```

---

## Using it from Telegram

The menu buttons:

| Button | What it does |
|---|---|
| 💰 P/L | Today's and all-time profit/loss, balance, recent races |
| 🏇 Races | Today's races and what the bot decided on each |
| 🎯 Stake | Current stake band, the ladder, and an optional stake cap |
| ⚙️ Strategy | The rules in use, paper/live switch, daily stop, all-weather setting |
| ⏯ Start / pause | Pause or resume betting |

For every race you get a decision message at T-3.5 (what it bet or why it skipped) and a result message after the race. There's a summary at the end of the day.

**Going live:** ⚙️ Strategy → *Switch to live* → confirm. The bot then places real bets with your Betfair balance. Switch back to paper the same way.

---

## Project layout

```
bot.py               the bot: race timeline, betting rules, stakes, Telegram menus
horses.py            builds the model's view of each race from a racecard
racing/
  api.py             Racing API client (reads .env)
  betfair.py         Betfair login + prices
  bf_trade.py        Betfair markets, order books, placing bets, results
  live.py            today's racecards and results
  features.py        turns results history into model features
  model.py           the ranking model (walk-forward predictions)
  pipeline.py        download results → build features → predictions
  telegram.py        minimal Telegram client
  top_finish.py      optional 🎯 top-finish suggestions
  display.py         text formatting helpers
deploy.sh            deploy/run on a Pi or Linux server over SSH
.env.example         template for your credentials
certs/               your Betfair certificate goes here (git-ignored)
data/                created when the bot runs: results, cards, predictions, bot state, logs (git-ignored)
```

---

## Configuration

The betting rules are constants at the top of [bot.py](bot.py), for example:

| Setting | Default | Meaning |
|---|---|---|
| `LADDER` | £5 → £100 | stake per horse by balance |
| `MIN_PRICE`, `MAX_PRICE` | 2.0, 8.0 | allowed price range |
| `MAX_DRIFT` | 0.15 | drop a horse that drifted more than 15% since T-10 |
| `MIN_MATCHED` | 5000 | skip races with less than this matched |
| `MAX_SPREAD` | 3 | maximum back/lay gap in ticks |
| `T_BET`, `T_BET_END` | 3.5, 1.5 | betting window (minutes before the off) |
| `DAY_STOP` | 0.5 | live daily stop at half the day's starting balance |
| `START_BANK` | 50 | paper-mode starting balance |

`BOT_COMMISSION` in `.env` sets your Betfair commission rate (default 5%).

---

Use at your own risk. Betting involves losing money, and nothing here is financial advice.
