# Course Project: The Complete Smart Doorbell

**AI255TBD Edge AI · Course Project (40 marks)** · Team of four · one ESP32-S3-DevKitC-1 N16R8 per team

**Final submission: 19 December 2026** (demo, viva, report and GitHub link).

> **This project is all four of your assignments, put together into one working system.**
> All semester you built a smart doorbell one part at a time. Now you assemble the parts and
> show that the whole doorbell works: it notices a visitor, understands what they want,
> decides what to do, tells the owner, and knows how long its battery will last.

| Part of the doorbell | Comes from | What you already have |
|---|---|---|
| **The battery brain** | **Assignment 1**: How Long Will the Battery Last? | Your battery model and your FastAPI server |
| **The ears** | **Assignment 2**: The Doorbell's Ears | Audio streamed from Python to the board, MFCC features computed on the board |
| **The understanding** | **Assignment 3**: Quantised model deployment | Your own quantiser (PTQ, QAT) and int8 models that give the same answers on the board as in Python |
| **The gestures and the hardware sense** | **Assignment 4**: Hardware analysis | Your gesture model, and knowing where models should live (flash, SRAM, PSRAM) and what runs them fastest (ESP-NN) |

> **Read this first.** This kit is a template. It was tested, but your laptop and board are
> not the ones it was tested on, so **things will break**, and that is part of the work.
> The sound and motion are synthetic, as in the assignments. Do not chase a perfect score:
> what matters is that your doorbell works as a system and that you can explain, with your own
> measurements, every decision you made.

**Find your team number in `TEAMS.csv`.** Use only your own number.

---

## 1. The complete doorbell

No microphone or motion sensor is attached. As in the assignments, **Python plays the outside world.**

```
 LAPTOP: the front door              ESP32-S3: the doorbell                 LAPTOP: the home hub
 play_scene.py                       doorbell_system.ino                    hub/  (+ your Assignment 1 server)
 ---------------------               --------------------                   ----------------------------------
 A "day at the door":                Ears (A2): MFCC on the board           For every decision of the board:
 visitors wave, knock, speak,   -->  Word model (A3): your quantiser   -->  - counts today's visitors
 walk away; chatter, passers-by.     Gesture model (A4): your quantiser     - asks YOUR Assignment 1 model:
 Sound 16 kHz + motion 50 Hz,        Detection on a continuous stream         how many days of battery left?
 streamed live over USB.             The door's rules -> a decision         - writes a short reply for the owner
```

Everything is **offline**: board and laptop over USB, no internet, no Wi-Fi.

**The rules of the door** (your doorbell is scored on these):

| What happens | What the doorbell should do |
|---|---|
| A visitor **waves** or **knocks** | wake up: action `visitor` |
| Within 6 s the visitor says **"go"** | `ring` the owner |
| ... says **"on"**, or draws a **circle** | `message` (leave a message) |
| ... says **"stop"** or **"off"** | `cancel` |
| ... **shakes** | `urgent` |
| The owner **tilts** the device | `dnd`: switches do not disturb on, the next tilt switches it off |
| A command word while the doorbell is asleep (a passer-by), other words (chatter), silence | **nothing** |

**Do not disturb.** The board reports every `dnd`; the hub keeps the state. While it is on, `ring`
and `message` are still decided and logged, but the owner is **not notified** (held). `urgent`
always gets through.

### Words used in this project
- **A day** is one 5-minute scene, streamed in real time. It stands for one **compressed** day at
  the door: the visitors in it are that day's visitors (this is what the hub gives your battery
  model as `rings_per_day`). `--day N` makes another day at the same door.
- **Per hour** means per hour of **streamed** time. One false wake-up in a 5-minute day is 12 per hour.
- **What leaves the board:** each detection (label, confidence, time, model time) and each
  decision, a few bytes each. **Never the sound or motion samples.** In this simulation the laptop
  generated those samples, so the privacy argument is about a real doorbell, where they would never
  leave the device.
- **Memory a model needs at runtime** is its weights and biases, its scales, the activation
  buffers and the input window, not just the parameters. A 2-bit model is still **stored one weight
  per byte** here: it is no smaller as built and no faster (there is no packed 2-bit kernel). How you
  would pack it, and what that would cost, is part of your analysis.
- **The twin** (`doorbell_twin.py`) runs the board's logic on your laptop. In our tests it gave the
  same detections as the board's code for all 30 teams with kernel `c`; on your real board expect the
  same or nearly the same. With ESP-NN (`ansi`, `simd`) a few detections can differ (Assignment 4).

---

## 2. What is in this folder

| File | What it is | Do you change it? |
|---|---|---|
| `project_models.ipynb` | Makes your **word** model (new) and **gesture** model with **your own quantiser** (paste your five functions from Assignments 3 and 4; it tests them first), then tries settings on the twin. | Yes: paste your functions, choose methods and bits |
| `door_scene.py` | Makes your team's day at the door, with the right answers. `--day N` gives a different day. | No |
| `export_model.py` | Puts a model into the sketch: `--as word` or `--as gesture` | No |
| `doorbell_system/` | The board sketch. `door_logic.h` holds the detection and the door's rules: **the file to improve**. `mlp.h` runs your models, `features.h` is the Assignment 2 MFCC. | `door_logic.h`: yes |
| `play_scene.py` | Plays the day into the board in real time, sends the decisions to the hub, checks nothing was lost, scores the run. | You may extend it |
| `board_check.py` | Measures both models in every placement and kernel; `--stress N` checks your setup can stream whole days. | No |
| `doorbell_twin.py` | The board's logic on your laptop: try settings in seconds. | You may, to try ideas |
| `score_scene.py` | Scores a run against the right answers. | No |
| `hub/` | The home hub: `app.py` (calls your Assignment 1 model, keeps do not disturb), `reply.py` (the reply). | Yes: improve the reply |
| `board_link.py` | Talks to the board: `info`, `send "..."`. | No |
| `requirements.txt` | The tested Python package versions. | No |
| `team_audio.py`, `speech_pool.npz`, `features.py`, `team_motion.py` | The sound and motion of your team, as in the assignments. | No |

---

## 3. Set up

1. Python 3.11 to 3.13, then `pip install -r requirements.txt` (tested versions; if one is not
   available for your system, install the nearest and say so in your report).
2. Arduino IDE with **esp32 by Espressif Systems 3.3.3** (tested; any 3.x should work). ESP-NN is
   **included** in it: nothing else to install. On an older core the sketch still builds, but only
   kernel `c` is available (`INFO` shows `espnn=no`).
   Tools: **ESP32S3 Dev Module · USB CDC On Boot: Enabled · PSRAM: OPI PSRAM**.
3. Open `project_models.ipynb`, set `TEAM`, paste your **five functions** (your four TODOs:
   `quantise_tensor`; `calibrate` and `quantise`; `int_forward`; `fake_quant`), and run all. The cell
   after yours **tests all five**; if one fails, its message says which and why. You get
   `model_word.npz` and `model_gesture.npz`.
4. Put them on the board and upload `doorbell_system/doorbell_system.ino`:
   ```
   python export_model.py model_word.npz --as word
   python export_model.py model_gesture.npz --as gesture
   ```
5. Make your day and play it (no hub yet). It takes 5 minutes; the result is your **baseline**:
   ```
   python door_scene.py --team <TEAM>
   python board_link.py --port <PORT> info
   python play_scene.py --team <TEAM> --port <PORT> --tag baseline
   ```
   Before this, the board carries **demo models** trained at *another* door. Play one minute with
   them (`--seconds 60 --tag demo`): they hear words that were never said, because your door's hum,
   whine and noise are different. That is the domain shift you met in Assignment 2.
6. The hub, in two more terminals:
   ```
   cd <your Assignment 1 repo>  &&  uvicorn app.main:app --port 8001      # your battery server, now local
   A1_URL=http://127.0.0.1:8001 uvicorn hub.app:app --port 8000          # in this folder
   python play_scene.py --team <TEAM> --port <PORT> --hub http://localhost:8000
   ```
   On Windows set the variable first: `set A1_URL=http://127.0.0.1:8001` (cmd) or
   `$env:A1_URL="http://127.0.0.1:8001"` (PowerShell). The hub calls your server exactly as
   Assignment 1 defined it:
   ```
   POST /predict  {"battery_v": 3.7, "temp_c": 28.0, "rings_per_day": 12, "wifi_rssi_dbm": -60, "age_months": 8}
               -> {"days_left": 52.1, ...}
   ```
   If your server no longer runs, `A1_DIR=<your A1 repo>` makes the hub load `app/model.py`,
   `model/config.json` and `model/model.pt` itself. `A1_MOCK=1` is a stand-in formula **only for
   debugging** the rest; your report and demo must use your own Assignment 1 model. If the hub
   cannot reach your model, `play_scene.py` prints a warning at the start.
7. Optional: a real language model for the replies. Install Ollama (ollama.com), then
   `ollama pull qwen2.5:0.5b`. Without it the hub uses a template. **A good template reply earns
   the same marks as a language model.** If the model is slow (over 5 s), the hub answers from the
   template and stops asking the model for a minute, so replies never pile up.

---

## 4. What you do

1. **Choose your two models.** Float, PTQ or QAT, how many bits. Your Assignments 3 and 4 results
   should guide you; say why.
2. **Fit both on one board.** Where does each model live, which kernel, what does it cost?
   ```
   python board_check.py --port <PORT>
   python board_link.py --port <PORT> send "PLACE word sram"
   python board_link.py --port <PORT> send "KERNEL gesture simd"
   ```
3. **Make detection work on a continuous stream.** The models run on sliding windows many times a
   second; your doorbell must decide when a word or a gesture really happened. Tune the settings
   (twin first, then the board), and **improve `door_logic.h`**.
   ```
   python doorbell_twin.py --team <TEAM> --word model_word.npz --gesture model_gesture.npz --set word_thr=0.9
   python play_scene.py --team <TEAM> --port <PORT> --set word_thr=0.9 gest_need=3 --tag thr09
   ```
   Settings: `word_hop word_thr word_need word_cool gest_hop gest_thr gest_need gest_cool awake`
   (meanings at the top of `door_logic.h`).
4. **Tune on day 1 only, then freeze.** Choose your final settings and models using day 1. Then,
   without changing anything, run **day 2** (`door_scene.py --day 2`, then `--day 2` on the twin and
   the board). Day 2 tells you how your doorbell does on a day it has never seen. Report both.
5. **Connect the hub** and improve the reply (`hub/reply.py`).
6. **Measure, evaluate, write.**

**One deliberate improvement.** Choose at least one change (logic, settings, models, placement,
the reply), and show its effect with **before and after on both days**, with the same models,
placement, kernel and scene for the "before" and the "after" except the one thing you changed.
Every run file records its settings, models, placement and kernel, so you can show this.

**Runs are kept.** `--tag` names a run (`run_07_baseline.json`, `run_07_day2_final.json`); a run is
never overwritten (a time is added if the name exists). `--note "..."` records what you changed.

> **Clues.** A 2-bit model is less *sure* of itself than an 8-bit one: look at its probabilities
> before you choose its threshold. Look at **which** mistakes your doorbell makes (the scorer lists
> them), not only how many. A missed wake-up also loses the command that follows it.

---

## 5. Valid runs

`play_scene.py` checks every run. A run is **VALID** only if every sound and motion sample reached
the board, no frame was lost or corrupted in either direction, every detection the board sent
arrived, and the board finished the day. Otherwise it prints **RUN INVALID**, saves the run marked
invalid, and `score_scene.py` refuses to score it.

**An invalid run is an infrastructure failure (cable, port, laptop), not your algorithm: run it
again.** Only valid runs count, in your report and at the demo. If your laptop falls behind real
time, the run is still valid (scores use the stream's own clock), but say so in your report.

---

## 6. What you measure: the cost breakdown

At the end of every run, `play_scene.py` prints how long the board spent on each stage, measured on
the board, and the bytes in and out. `board_check.py` gives each model's time in every placement and
kernel. Fill this table for **your final system**:

| Stage | Where it runs | Memory (bytes, and where) | Time per run | Runs per second | Share of the processor |
|---|---|---|---|---|---|
| MFCC features (A2) | board | | | 50 | |
| Word model (A3) | board | | | 50 / `word_hop` | |
| Gesture model (A4) | board | | | 50 / `gest_hop` | |
| Detection + door rules | board | | | | |
| Sending results | board | | | | |
| Framing, CRC, buffers | board | | | | |
| **Total busy** | board | | | | |
| Link: board to hub | USB | bytes per day | | | |
| Battery model (A1) | laptop | | | per decision | |
| Reply | laptop | | | per decision | |

Then answer:
- **Bytes:** how many bytes went **into** the board during the day, and how many came **out**? What
  would leave the house if the board sent the raw sound instead?
- **Energy (an estimate, not a measurement).** While the laptop streams over USB the chip never
  sleeps, so count energy as an **idle baseline plus the extra for each stage**:

  > energy of a stage = its busy time × (P_active − P_idle)
  > energy of the day = P_idle × length of the day + the sum of the stages

  Take P_active and P_idle from the ESP32-S3 datasheet (state the operating condition you chose:
  240 MHz, radios off) and say they are datasheet values. *Example of the arithmetic only, with
  made-up numbers:* if P_idle = 0.10 W, P_active = 0.20 W and the stages were busy for 3 s in a
  300 s day, the day costs 0.10 × 300 + 0.10 × 3 = 30.3 J, of which 0.3 J is the AI. Do not count
  idle energy twice, and do not claim a sleep mode the board never enters.
- **Battery.** Your Assignment 1 model predicts days left from the battery's state and the number of
  rings per day; it does not see compute. Explain how your measured busy time and the number of
  visitors would change a real battery's life, and whether your A1 model would see that change.
- **Latency.** From the true moment of a gesture or word to the board's decision (the scorer's
  *avg delay*), and from the decision to the hub's reply (`play_scene.py` prints both).

---

## 7. Evaluation and responsible AI

- **Two kinds of numbers.** Classification accuracy on held-out clips and windows (the notebook)
  *and* system scores on the stream: recall and precision for words, gestures and actions, false
  wake-ups per streamed hour, delay. They are not the same thing; explain where they differ.
- **Both days, baseline and final.** With 30 to 50 actions in a day, one action more or less moves
  recall by 2 to 3 points: treat small differences with care.
- **Your operating point.** Higher precision usually costs recall. Say which you chose and why,
  for a doorbell.
- **Errors:** explain three mistakes your doorbell made (from the scorer's lists). If it made fewer
  than three, explain near-misses instead (detections that only just passed or failed a threshold).
- **Responsible AI** (answer with your system, not in general):
  1. A real visitor is ignored, or a stranger triggers "urgent". Which is worse for whom, and how did you trade them off?
  2. Your doorbell sends detections and decisions, not sound. What does that protect, and what does it cost you (debugging, accuracy)?
  3. The reply (language model or template) speaks to the owner. What could it say that it should not, and how do you stop it?
  4. The models were trained on synthetic voices and motion. Who might your doorbell fail for in real life?

---

## 8. Demo day (19 December)

1. Your board, your laptop, the hub running with **your own Assignment 1 model**, your final models uploaded.
2. Your instructor gives you a **day number you have not seen**. You run, live:
   ```
   python door_scene.py --team <TEAM> --day <N>
   python play_scene.py --team <TEAM> --port <PORT> --day <N> --hub http://localhost:8000 --tag demo
   ```
3. While it plays, explain what the board is doing. At the end, the score appears.
4. If the run is **INVALID**, you may run it again (up to twice). An invalid run is never marked down.
5. Viva: each member explains their part and answers questions on any part.

**Suggested split** (one owner each, everyone understands all): ears and word model · gestures and
the door logic · placement, kernels and the cost breakdown · hub, evaluation and responsible AI.

---

## 9. What to hand in (19 December)

1. **A PDF report** (about 8 pages): your system and its decisions, the cost breakdown table with the
   energy estimate, evaluation on both days (baseline and final), the deliberate improvement with
   before and after, three errors (or near-misses) explained, responsible AI, an LLM log (what you
   asked, where it was wrong; or one line saying you used none), and **who did what**.
2. **A GitHub link** with your notebook (with outputs), `model_word.npz`, `model_gesture.npz`, the
   sketch as uploaded, your `hub/`, your `run_*.json` files and `board_check.json`.

| Marks (40) | What earns them |
|---|---|
| **Working demonstration (12)** | **4**: the unseen day runs end to end as a valid run, with the board's decisions arriving live. **3**: the hub works: your own A1 battery estimate and a reply for each decision, do not disturb respected (a template reply earns these in full). **3**: detection quality on the unseen day, judged against your door's own reference (doors differ in difficulty). **2**: you explain live what the board is doing. |
| **Cost breakdown (10)** | The table, bytes, energy estimate and battery reasoning, with your own measurements |
| **Evaluation and responsible AI (8)** | Both days, baseline against final, operating point, errors explained, the four questions |
| **Individual contribution and viva (10)** | Your part, and your understanding of the whole system |

---

## 10. When things break

| You see | Try |
|---|---|
| `no PONG` | Port, cable (data, not charge-only), sketch not uploaded, USB CDC On Boot not Enabled. |
| A test in the notebook fails | Its message names the function. Compare with your Assignment 3/4 notebook, where it worked. |
| `export_model.py` refuses | It says which array is wrong. A word model takes 637 inputs, a gesture model 600. |
| `RUN INVALID` | Not your algorithm. Check the cable and port, close other programs, run again. `board_check.py --stress 2` tests your setup. |
| Board score far below the twin | Did you upload after exporting? Same settings (`GET`)? With ESP-NN small differences are normal. |
| `WARNING: YOUR BATTERY MODEL IS NOT REACHABLE` | Start your Assignment 1 server on port 8001 (or use `A1_DIR`), then start the hub. |
| `ERR this ESP32 core has no ESP-NN` | Use esp32 core 3.x, or stay with kernel `c`. |
| The reply is always the template | Ollama not running, the model not pulled, or it was slow. The template is allowed. |
| PyTorch will not install | Use Colab for the notebook; the rest needs only numpy, pyserial, fastapi, uvicorn, requests. |
