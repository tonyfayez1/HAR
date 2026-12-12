# Project 1: Human Activity Recognition (HAR) — CNN & LSTM Team Starter

## 1. Zero-Waiting Parallel Workflow (عقد الشغل المتوازي)
كل عضو يشتغل في ملفه المستقل فوراً بدون انتظار باقي الفريق:
- مبدئياً في `config.py` المتغير `USE_DUMMY_DATA = True` عشان **الأشخاص 2 و 3 و 4 و 5** يقدروا يبنوا ويشغلوا موديلاتهم من أول دقيقة ويتأكدوا إن الـ Shapes والـ JSON شغالين تمام.
- في نفس الوقت **الشخص 1** بيخلص `data_pipeline.py` (تحميل `Inertial Signals` + تقسيم Subject-Based بدون Data Leakage + 3D `StandardScaler`) و `eval_utils.py`.
- أول ما الشخص 1 يخلص ويختبر الداتا الحقيقية، يغير `USE_DUMMY_DATA = False` في `config.py` ويرفع على GitHub، والباقي يعمل `git pull` ويشغّل ملفه على الداتا الحقيقية!

## 2. File Ownership (تقسيمة الملفات للـ 5 أشخاص)
| Member | Owned File(s) | Main Code Responsibilities | Proposal / Report Section |
| :--- | :--- | :--- | :--- |
| **Person 1** | `data_pipeline.py`, `eval_utils.py` | Load 9 Inertial Signals `(N, 128, 9)`, Subject-based split (`VAL_SUBJECTS`), Leakage-free per-channel `StandardScaler`, EDA plots, polish curve/CM plots | Problem & Dataset Description, Input Representation, No-Leakage Proof |
| **Person 2** | `exp1_cnn.py` | Build & tune **Exp 1: 1D-CNN Baseline**, export `results/exp1_results.json` | CNN design justification + Exp 1 error analysis |
| **Person 3** | `exp2_lstm.py` | Build & tune **Exp 2: LSTM Baseline**, export `results/exp2_results.json` | LSTM design justification + Exp 2 error analysis |
| **Person 4** | `exp3_cnn_lstm.py` | Build & tune **Exp 3: Proposed CNN-LSTM**, export `results/exp3_results.json` | Official Architecture Block Diagram + Full design justifications |
| **Person 5** | `exp4_improved.py`, `compare_all.py` | Build & tune **Exp 4: Improved Architecture (BiLSTM + BN + LR Scheduler)** + run `compare_all.py` | Improvement justification + 4-way comparison + Deep Error Analysis (`Sitting` vs `Standing`) |

## 3. Quick Setup
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -r requirements.txt
```

## 4. Dataset Placement (For Person 1 & Final Run)
1. Download UCI HAR Dataset from:
   https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones
2. Extract it so the path looks like:
   `data/UCI HAR Dataset/train/Inertial Signals/...`
   `data/UCI HAR Dataset/test/Inertial Signals/...`

## 5. Git Branching Rule (No Merge Conflicts!)
- Each member creates their own branch:
  - `feat/person1-data-eval`
  - `feat/person2-exp1-cnn`
  - `feat/person3-exp2-lstm`
  - `feat/person4-exp3-cnn-lstm`
  - `feat/person5-exp4-compare`
- **NEVER edit another member's `.py` file.** Only commit your assigned file(s) and your `results/expX_*` outputs.
