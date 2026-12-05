# XAI-NIDS — Presentation Guide (easy version)

Read this top to bottom once. Every idea has a simple example. Section 12 has
likely viva questions with ready answers.

---

## 1. The project in one line

> **We built a system that looks at a network connection, says "Normal" or
> "Attack", and then explains WHY it said that.**

- **NIDS** = Network Intrusion Detection System → a "security guard" for a network.
- **ML** = Machine Learning → the guard learned from 1.25 lakh past examples instead of hand-written rules.
- **XAI** = Explainable AI → the guard doesn't just shout "Attack!", it also tells you the reasons.

### Simple analogy (use this in the intro)

Think of a bank's fraud detection on your card.
- A normal system: "Transaction blocked." (You're left confused.)
- An explainable system: "Blocked because: amount is 50× your usual, the shop is in another country, and it's 3 AM."

Our project does the second thing, but for network traffic.

---

## 2. The problem we are solving

1. **Cyber attacks are common** — floods of fake connections (DoS), port scanning (Probe), password guessing (R2L), getting admin access (U2R).
2. **Rule-based systems** (like old antivirus signatures) only catch attacks someone already wrote a rule for.
3. **ML models catch patterns**, but they are **black boxes** — a security analyst can't trust "Attack, 92%" without knowing why.
4. **Our answer:** an accurate ML model **+** SHAP explanations **+** an easy dashboard.

---

## 3. The dataset — NSL-KDD

NSL-KDD is the standard, freely available dataset for intrusion-detection research
(a cleaned-up version of the older KDD Cup 99, with duplicate rows removed).

**Each row = one network connection**, described by **41 features** + a **label**.

| File | Rows | What it is |
|---|---|---|
| `train.csv` (KDDTrain+) | 125,973 | Used to teach the model. 46.5% attacks. |
| `test.csv` (KDDTest-21) | 11,850 | **The hard test set.** 81.8% attacks. Has 17 attack types the model never saw in training. |
| `test_plus.csv` (KDDTest+) | 22,544 | The full standard test set (planned for Phase 3). |

### What do the features look like? (example row)

| Feature | Meaning in simple words | Example value |
|---|---|---|
| `duration` | how long the connection lasted (sec) | 0 |
| `protocol_type` | tcp / udp / icmp | tcp |
| `service` | which service (http, ftp, smtp, private…) | private |
| `flag` | how the connection ended (SF = normal finish, S0 = no reply…) | S0 |
| `src_bytes` | bytes sent from attacker/client → server | 0 |
| `dst_bytes` | bytes sent back from server | 0 |
| `logged_in` | 1 if login succeeded | 0 |
| `count` | connections to the same host in last 2 seconds | 228 |
| `rerror_rate` | % of those connections that got "rejected" | 1.0 |
| `label` | the answer | **neptune** (a DoS attack) |

👉 This exact pattern — 0 bytes, 228 connections in 2 seconds, all rejected — is
a **SYN flood**. That's the kind of thing the model learns.

### The 4 attack families (good for one slide)

| Family | What the attacker does | Example in data | Real-life analogy |
|---|---|---|---|
| **DoS** (Denial of Service) | Flood the server so real users can't use it | `neptune`, `smurf`, `back` | 1000 people blocking a shop door |
| **Probe** | Scan the network to find weak spots | `satan`, `nmap`, `portsweep` | A thief checking which windows are open |
| **R2L** (Remote to Local) | Get in from outside, e.g. guess passwords | `guess_passwd`, `warezmaster` | Trying many keys on your door |
| **U2R** (User to Root) | Normal user becomes admin | `buffer_overflow`, `rootkit` | A guest stealing the master key |

We do **binary** classification: `normal` → 0, **any** attack name → 1.

---

## 4. How the system works (the pipeline)

```
 Raw CSV  →  Load & name columns  →  Clean & encode  →  Random Forest  →  Normal/Attack
                                                                  ↓
                                                          SHAP explanation
                                                                  ↓
                                                      Streamlit dashboard
```

Step by step, with the file that does it:

| Step | File | What happens | Example |
|---|---|---|---|
| 1. Settings | `src/config.py` | All paths + the 43 column names in one place | The CSV has no header, so we add names like `src_bytes` ourselves |
| 2. Load | `src/data_loader.py` | Reads the CSV, checks the label column exists | Empty file → clean error message instead of a crash |
| 3. Preprocess | `src/preprocessing.py` | Drop `difficulty` column, label → 0/1, one-hot encode text columns | `protocol_type = tcp` becomes `protocol_type_tcp=1, protocol_type_udp=0, protocol_type_icmp=0` |
| 4. Train | `src/train.py` | Random Forest with 100 trees | Learns from 125,973 rows |
| 5. Evaluate | `src/evaluate.py` | Accuracy, precision, recall, confusion matrix, detection per attack | `neptune` 99.9% caught, `guess_passwd` 0% |
| 6. Improve | `src/experiments.py` | Tries settings, picks the best threshold | Chose threshold 0.3 |
| 7. Explain | `src/explain.py` | SHAP values for each prediction | "src_bytes=0 pushed toward Attack" |
| 8. Predict | `src/predict.py` | Takes new rows → prediction + probability | Row → Attack, 0.97 |
| 9. History | `src/history.py` | Saves predictions & training runs to CSV | Audit trail |
| 10. Dashboard | `app.py` | The web UI | See section 7 |

### Why one-hot encoding? (simple)
ML models only understand numbers. We can't just say tcp=1, udp=2, icmp=3,
because the model will think "icmp is bigger than tcp" — which is meaningless.
So each category becomes its own yes/no column. 3 text columns with many
categories → total features go from **41 to 122**.

**Important detail:** the encoder is fitted on **train data only**. If the test
data has a service never seen before, it's simply ignored
(`handle_unknown="ignore"`) instead of crashing. This avoids "data leakage"
(peeking at the test set).

---

## 5. The model — Random Forest (explained simply)

**A decision tree** is like a flowchart of yes/no questions:

```
Is src_bytes == 0?
 ├─ yes → Is count > 100?
 │         ├─ yes → ATTACK
 │         └─ no  → ...
 └─ no  → Is logged_in == 1? ...
```

**A Random Forest = 100 such trees**, each trained on a slightly different random
sample of data. Every tree votes. If 70 of 100 trees say "Attack", the
**attack probability = 0.70**.

**Analogy:** asking 100 doctors instead of 1 — one doctor can be wrong, the
majority is usually right.

### The threshold
The probability is compared with a **threshold**:
- probability ≥ threshold → **Attack**
- probability < threshold → **Normal**

Default is 0.5. We found **0.3** works better (catches more attacks).
Example: a connection with probability 0.40 → Normal at threshold 0.5, but
**Attack** at threshold 0.3.

Trade-off: lower threshold = catch more attacks **but** more false alarms.

---

## 6. Explainable AI — SHAP (the "XAI" part)

**SHAP** (SHapley Additive exPlanations) comes from game theory. Idea: if a team
wins a prize, how much credit does each player deserve? Here the "players"
are features, and the "prize" is the attack probability.

For every prediction SHAP gives each feature a number:
- **Positive (red)** → pushed the prediction **toward Attack**
- **Negative (blue)** → pushed it **toward Normal**
- Bigger number = bigger influence

We use **TreeExplainer**, the fast, exact SHAP method made specially for tree models like Random Forest.

### Example 1 — `neptune` (DoS attack), model says Attack with probability 1.00
| Feature | Value | Push |
|---|---|---|
| `src_bytes` | 0 | → Attack 🔴 |
| `count` | 228 | → Attack 🔴 |
| `flag_SF` | 0 (connection didn't finish normally) | → Attack 🔴 |
| `rerror_rate` | 1.0 (all rejected) | → Attack 🔴 |

**Story:** "Hundreds of empty, rejected connections in 2 seconds → this is a flood." Makes sense to a human. ✅

### Example 2 — `guess_passwd` (password guessing), model says Normal (0.00) ❌ missed
| Feature | Value | Push |
|---|---|---|
| `logged_in` | 1 | → Normal 🔵 |
| `flag_SF` | 1 | → Normal 🔵 |
| `count` | 1 | → Normal 🔵 |

**Story:** "Each single connection looks like a normal successful login." The
model only sees one connection at a time, so it can't see that someone is
trying again and again. **SHAP helped us understand WHY the model fails** — this is the real power of XAI.

### Global importance (across 500 test rows) — top 5 features
1. `src_bytes` (bytes sent)
2. `dst_bytes` (bytes received)
3. `count` (connections in last 2 sec)
4. `flag_SF` (connection finished normally)
5. `dst_host_same_srv_rate`

Chart file: `artifacts/figures/shap_global_importance.png`

⚠️ Say this in the viva: *"SHAP explains the model's behaviour, not the real cause of the attack."*

---

## 7. The Dashboard — how to actually use it (DEMO SCRIPT)

### Start it
Open PowerShell **in the inner `XAI-NIDS` folder**, then:

```powershell
.\.venv\Scripts\Activate.ps1
```

```powershell
streamlit run app.py
```

It opens in the browser at `http://localhost:8501`.
(If PowerShell blocks activation: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.)

### Layout
- **Left sidebar:** *Attack threshold* slider (0.05 – 0.95, default 0.50).
- **3 tabs:** *Detect and Explain* · *Model Performance* · *History*.

### Tab 1 — Detect and Explain
Choose an **Input source**:

**A) Sample from test set**
1. Click **Pick random row** (or type a row number).
2. You see: **Prediction** (Normal/Attack), **Attack probability**, and the **actual label** from the dataset (so you can check if the model was right).
3. Below: **SHAP bar chart** — top 10 features, red = toward Attack, blue = toward Normal. Each bar is labelled like `count = 228`.
4. **Show raw record** → see all 43 values of that connection.
5. **Save this prediction to history** → stored for the History tab.

**B) Upload CSV** (how a real user would use it)
1. Upload a CSV/TXT with the 41 feature columns (label optional).
2. If it is raw NSL-KDD (no header row), tick **"My file has no header row"**.
3. The app **validates** the file — missing columns, text in number columns, empty cells → shows a friendly red error instead of crashing.
4. Shows: number of records, how many flagged Attack vs Normal, a results table (first 500 rows).
5. **Download predictions (CSV)** or **Save all predictions to history**.
6. **Explain row number** → SHAP chart for any row.

Test files for this demo are in `data/processed/`:
`t_header.csv` (valid ✅), `t_noheader.csv` (valid, tick the checkbox ✅),
`t_missing_col.csv`, `t_nonnumeric.csv`, `t_empty.csv` (all show errors ❌ — good for showing validation).

### Tab 2 — Model Performance
- Train and test metrics (accuracy, precision, recall, F1, ROC-AUC) + false positives/negatives.
- Confusion matrix images (train and test).
- Bar chart: **detection rate per attack type** (20 most common).
- Global SHAP importance chart.
- Note: these are saved numbers at threshold 0.5; the slider doesn't change them.

### Tab 3 — History
- All saved predictions (with timestamp & source) + **Clear** button.
- Log of every training run (when, which model, what scores).

### 🎤 Suggested 3-minute live demo
1. Open dashboard, explain the 3 tabs.
2. Type a row whose label is `neptune` (or click random until you get one) → "Attack, 1.00" → walk through the red bars.
3. Find a `guess_passwd` row → model says Normal → show blue bars → "this is why it misses it — XAI helped us find the weakness."
4. Move threshold slider from 0.5 to 0.3 on a borderline row (probability ~0.35–0.45) → prediction flips Normal → Attack.
5. Upload `t_header.csv` → show batch results + download. Upload `t_nonnumeric.csv` → show the clean error.
6. Model Performance tab → attack-wise chart. History tab → saved predictions.

---

## 8. Results (and how to explain them)

### First, the 4 terms using the "security guard" example
| Term | Meaning | Guard example |
|---|---|---|
| **True Positive (TP)** | Attack, and we said Attack | Caught the thief ✅ |
| **True Negative (TN)** | Normal, and we said Normal | Let the employee in ✅ |
| **False Positive (FP)** | Normal, but we said Attack | Stopped an employee — false alarm 😬 |
| **False Negative (FN)** | Attack, but we said Normal | Let the thief in — **worst case** ❌ |

- **Accuracy** = how many total predictions were right.
- **Precision** = when we say "Attack", how often are we right?
- **Recall (Detection rate)** = out of all real attacks, how many did we catch? **← most important for security.**
- **F1** = balance of precision and recall.
- **ROC-AUC** = how well the model ranks attacks above normals, at all thresholds (1.0 = perfect, 0.5 = coin toss).
- **FPR (false positive rate)** = of all normal traffic, how much we wrongly flagged.

### Our numbers (test set = KDDTest-21, the HARD one)

| Metric | Train (thr 0.5) | Test baseline (thr 0.5) | **Test improved (thr 0.3)** |
|---|---|---|---|
| Accuracy | 0.9999 | 0.578 | **0.673** |
| Precision | 0.9999 | 0.950 | **0.954** |
| Recall | 0.9999 | 0.512 | **0.631** |
| F1 | 0.9999 | 0.665 | **0.760** |
| ROC-AUC | 1.000 | 0.815 | 0.815 |
| False negatives (missed attacks) | 3 | 4,737 | **3,578** |
| False positives (false alarms) | 4 | 259 | 297 |

**How to say it:** "By lowering the threshold from 0.5 to 0.3, we caught
about **1,160 more attacks** (recall 51% → 63%) at the cost of only **38 more false alarms**. Precision stayed above 95%."

(ROC-AUC is the same because it's the **same model** — only the threshold changed.)

### Why is test so much lower than train? (They WILL ask this)
1. **KDDTest-21 is deliberately hard** — it only contains the records that most classic models got wrong.
2. **17 attack types never appear in training** (`apache2`, `mscan`, `processtable`, `mailbomb`, `snmpguess`…). ~3,740 test rows. You can't recognise something you've never seen.
3. **Class imbalance:** `guess_passwd` has **53** training examples but **1,231** test examples. `warezmaster`: 20 vs 944.
4. Train ≈ 1.0 just means the forest memorised training data well; **the test number is the honest one.**

This is a **known limitation of NSL-KDD**, reported in research papers too — not a bug in our code.

### Detection by attack type (improved model)
- ✅ ~100%: `neptune`, `smurf`, `satan`, `back`, `portsweep`, `ipsweep`, `nmap`, `teardrop`, `saint`, `pod`
- 🟡 Medium: `apache2` 86%, `mscan` 78%, `warezmaster` 52% (was 17%)
- ❌ Weak: `guess_passwd` ~0%, `snmpguess` 1%, `mailbomb` 0%, `processtable` 19%

**Pattern:** DoS and Probe attacks are easy (they look very different — floods, scans).
R2L/U2R are hard (they look like normal logins/usage).

---

## 9. Phase 2 — how we picked threshold 0.3 (honest model selection)

**Problem:** If we tune the threshold by looking at test results, we are
"cheating" — the test set is supposed to be unseen.

**Our solution — Grouped 5-fold cross-validation on training data only:**
- Split training data into 5 parts. Train on 4, check on 1, repeat 5 times.
- **"Grouped"** = all rows of one attack type go into the **same** part. So when
  checking, the model faces attack types it **did not train on** — just like the real test set.

**Example:** in one round, all `smurf` rows are in the checking part → the model
was trained without ever seeing `smurf` → we measure how well it handles a "new" attack.

**Tried 6 combinations:** {normal Random Forest, class-balanced Random Forest} × {threshold 0.3, 0.4, 0.5}.

**Rule:** maximise recall, but false alarm rate must stay ≤ 10%.

**Winner:** normal Random Forest, threshold 0.3 (validation recall 92.5%, FPR 0.16%).
Then trained once on all data and tested **once** on the test set.

---

## 10. Tech stack — and WHY we chose each

| Tool | What it does here | Why we chose it |
|---|---|---|
| **Python** | Whole project | #1 language for ML; every library we need exists; easy to read |
| **pandas** | Load and handle CSV tables | Best tool for tabular data — 1.25 lakh rows load in seconds |
| **numpy** | Fast number crunching | Base of all Python ML libraries |
| **scikit-learn** | Random Forest, one-hot encoder, cross-validation, metrics | Industry standard, reliable, well-documented, everything in one place |
| **Random Forest** (the algorithm) | The classifier | Works great on tabular data; handles mixed feature types; no need to scale numbers; resists overfitting better than one tree; **fast + exact SHAP support**; no GPU needed |
| **SHAP** | Explanations | Most trusted XAI method — mathematically fair (game theory), gives both global and per-prediction explanations; TreeExplainer is fast and exact for forests |
| **Streamlit** | Web dashboard | Build a full web app in **pure Python** — no HTML/CSS/JS or separate backend needed; perfect for ML demos |
| **Plotly** | Interactive charts in the dashboard | Hover, zoom; works directly in Streamlit |
| **Matplotlib** | Static PNG charts for the report | Simple, standard for saving figures |
| **joblib** | Save/load trained model | Recommended by scikit-learn for saving models; train once, reuse in the app instantly |
| **pytest** | Automated tests (32 tests) | Simple, most popular Python testing tool |
| **venv** | Isolated environment | Keeps project libraries separate, so versions don't clash |

### "Why not deep learning (CNN/LSTM)?"
- Our data is a **table** of 41 features — tree models usually match or beat neural nets on tabular data.
- Neural nets are harder to explain (SHAP is slower and approximate for them) — and **explainability is our main goal**.
- Random Forest trains in seconds on a normal laptop, no GPU.

### "Why not Flask/React for the UI?"
Streamlit lets us build the whole UI in Python in a fraction of the time, so we could focus on the ML and XAI parts.

---

## 11. Problems we faced and how we solved them

| # | Problem | What happened | How we fixed it |
|---|---|---|---|
| 1 | **Nested folder confusion** | Project was inside `XAI-NIDS/XAI-NIDS/`; `requirements.txt` "not found" | Opened the inner folder in VS Code and recreated `.venv` there |
| 2 | **PowerShell blocked `.venv` activation** | Windows security policy | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` |
| 3 | **Dataset has no header row** | Columns had no names | Defined all 43 column names in `config.py` |
| 4 | **Indentation bug** in `data_loader.py` | `try/except` was inside the wrong `if` block | Fixed indentation |
| 5 | **Crash on empty file** (`EmptyDataError`) | pandas threw an ugly error | Caught it and show a clean message |
| 6 | **Tests showed 10 instead of 14** | Files weren't saved before running pytest | Learned to always save (Ctrl+S) before running |
| 7 | **Very low test score** (accuracy 58%) | Looked like a bug at first | Investigated: test file is KDDTest-21 (hard subset) with 17 unseen attack types — a genuine dataset limitation |
| 8 | **Train 99.99% vs test 58%** | Looked like overfitting | Explained by unseen attacks + rare classes; we report test numbers honestly |
| 9 | **Class imbalance** | `guess_passwd` 53 train rows vs 1,231 test rows | Tried `class_weight="balanced"` and lower thresholds (Phase 2) |
| 10 | **How to tune without cheating on test set** | Tuning on test = data leakage | Grouped cross-validation on train only; test used once |
| 11 | **Unseen categories in new data** | New `service` value could crash the encoder | `OneHotEncoder(handle_unknown="ignore")` |
| 12 | **SHAP is slow** on all rows | Thousands of rows × 122 features | Computed global importance on 500 random rows; cached explainer in the app |
| 13 | **Dashboard crashing on bad uploads** | Missing columns, text in number columns, empty cells | Added validation that shows friendly error messages |
| 14 | **Uploaded file read twice = empty** | Streamlit reruns the script; file pointer was at the end | `uploaded.seek(0)` before reading |
| 15 | **Streamlit warnings** | `use_container_width` deprecated; Arrow error on mixed-type table | Switched to `width="stretch"`; converted raw record to text |
| 16 | **Dashboard reloading model every click** | Slow | `@st.cache_resource` / `@st.cache_data` caching |

---

## 12. Likely viva questions + answers

**Q: What is the novelty / what is "explainable" here?**
A: Normal NIDS only say Attack/Normal. We show *which features* caused each decision using SHAP, so an analyst can trust or challenge it. We also used SHAP to *diagnose* why the model misses password-guessing attacks.

**Q: Why Random Forest?**
A: Strong on tabular data, fast, no GPU, robust, and TreeExplainer gives exact SHAP values quickly.

**Q: Why is your accuracy only 67%? Papers report 99%.**
A: Those papers usually test on the easy split or even on training data. We used KDDTest-21, the hardest official split, with 17 attack types never seen in training. Our train accuracy is 99.99%; the 67% is an honest result on unseen attacks. Precision is still 95%.

**Q: What is recall and why does it matter most?**
A: Out of all real attacks, how many we caught. A missed attack is more dangerous than a false alarm.

**Q: Why threshold 0.3?**
A: Selected by grouped cross-validation on training data: highest recall while keeping false alarms under 10%. On test it raised recall from 51% to 63%.

**Q: What is grouped cross-validation?**
A: Cross-validation where each attack type stays in one fold, so the model is always validated on attack types it didn't train on — simulating new attacks.

**Q: What is SHAP? How is it different from feature importance?**
A: Regular feature importance gives one global ranking. SHAP gives a contribution for each feature for **each individual prediction**, with direction (toward Attack or Normal), and the contributions add up exactly to the prediction.

**Q: What is one-hot encoding?**
A: Turning a text column like `protocol_type` into separate 0/1 columns (tcp, udp, icmp), because the model needs numbers without a fake order.

**Q: What is data leakage and how did you avoid it?**
A: When test information sneaks into training. We fit the encoder on train only, tuned only with cross-validation on train, and used the test set once.

**Q: Can it work on live traffic?**
A: Not yet. It works on connection records in NSL-KDD format (CSV). For live use, a tool like Zeek/CICFlowMeter would need to convert packets into these features — that's future work.

**Q: Limitations?**
A: (1) Weak on unseen and rare attacks (R2L/U2R). (2) NSL-KDD is old (1998-based traffic). (3) Binary only, not attack type. (4) Not real-time. (5) SHAP explains the model, not the attacker's intent.

**Q: Future work?**
A: Evaluate on KDDTest+ (Phase 3, in progress), try newer datasets (CIC-IDS2017, UNSW-NB15), multi-class classification, live traffic capture, use the tuned model in the dashboard, try XGBoost/LightGBM.

**Q: How did you test your code?**
A: 32 automated pytest tests on small synthetic data covering loading, preprocessing, prediction, SHAP, history and model selection — all pass.

---

## 13. Things to be honest about (don't overclaim)

- The dashboard uses the **baseline model** (threshold set by the slider, default 0.5). Set the slider to **0.3** during the demo to match our best result.
- **Phase 3** (testing on the full KDDTest+) is **started but not finished** — call it "in progress / future work".
- On the test set, the false-positive rate at 0.3 is **13.8%**, above the 10% target we met on validation — because the test set is so different.
- Model is **not real-time**; it works on CSV records.

---

## 14. Suggested slide order (10–12 slides)

1. Title + team
2. Problem: attacks + black-box ML
3. Objective: detect + explain + dashboard
4. Dataset: NSL-KDD, 41 features, 4 attack families
5. Architecture / pipeline diagram (section 4)
6. Preprocessing + Random Forest (simple tree picture)
7. SHAP explained (neptune vs guess_passwd example)
8. Model selection: grouped CV + threshold 0.3
9. Results table + attack-wise chart
10. Dashboard screenshots / live demo
11. Challenges faced (pick 5–6 from section 11)
12. Limitations + future work + conclusion

### Who says what (split for 2 people)
- **Person 1:** slides 1–6 (problem, dataset, pipeline, model) + challenges.
- **Person 2:** slides 7–10 (SHAP, model selection, results, demo) + limitations/future work.

### One-line conclusion
> "XAI-NIDS detects known attacks like DoS and Probe almost perfectly, honestly
> reports where it struggles, and — through SHAP — shows exactly why each
> decision was made, turning a black-box model into one a security analyst can trust."
