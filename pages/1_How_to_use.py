"""Plain-language guide for the dashboard. Shown in the sidebar before the other pages."""

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.common import require_login

st.set_page_config(page_title="How to use", layout="wide")
require_login()

st.title("How to use this app")
st.caption("Local research prototype. Not a medical device. Do not use it for patient care.")

st.markdown(
    """
This app asks **MedGemma** medical questions on this Jetson and records the answers.
Use the left sidebar to move between pages. You can close the browser while an experiment is running. The work continues on the Jetson.
"""
)

st.subheader("What each page is for")
st.markdown(
    """
- **Overview** — is the model server up, is the worker up, and how much memory is free.
- **Models** — see installed MedGemma builds, download one that fits, and load a single model. MedGemma 2 stays blocked when the board cannot hold it.
- **Playground** — choose MedGemma 1.5 or MedGemma 2, then type one prompt. This is a trial. It is not a scored experiment.
- **Model comparison** — put two stored experiments next to each other. The page says when the questions or settings differ.
- **Datasets** — browse stored questions one at a time, filter by specialty, and queue a scored experiment from the questions you select. The correct answer stays on this page and is not sent to the model.
- **Experiments** — queue a scored run, then pause, resume, or stop it.
- **Results** — accuracy and consistency for a finished or running experiment.
- **Capability** — the same scores grouped by subject, with research filters. A handful of questions is not a finding about that specialty.
- **Hardware** — memory, temperature, and power, refreshed every few seconds.
- **Reports** — write the stored scores to files on the Jetson.
- **Configuration** — change model settings. They apply only after you restart the inference server.
- **GPT Judge** — optional external scoring of stored MedGemma answers. The key, model, cost limit, and approval step are on that page.
"""
)

st.subheader("Try one question")
st.markdown(
    """
1. Open **Playground**.
2. Type a question in **Prompt**.
3. Leave the other boxes as they are, or change temperature and repetitions if you want several answers.
4. Press **Run locally**.
5. The answer appears on the page. A reference you type is only for text-overlap numbers. It is not a medical ground truth.
6. To ask GPT about those answers, use **Judge with GPT** under the answers. Choose **GPT API Judge** or **ChatGPT MCP Judge**. For the API, leave every seed selected or remove the ones you want to skip, read the cost, check the approval box, and press **Judge selected**. Without a reference, GPT compares the answers with each other and medical correctness stays unverified. After a reading is saved, that first box is replaced by one checkbox and **Re-evaluate saved answers**. Approving it spends more API money and does not generate new MedGemma answers. The key and model come from the **GPT Judge** page. For ChatGPT, choose **ChatGPT MCP Judge**, then press **Prepare selected test for ChatGPT**. That does not send the test. ChatGPT reads it only after you connect the MCP server. This does not change the MedGemma text.
"""
)

st.subheader("Run a scored experiment")
st.markdown(
    """
1. On **Overview**, check that **Inference server** and **Worker** both say **up**. If the worker is down, a queued experiment will not start.
2. Open **Experiments**.
3. Choose the dataset, how many questions, how many repetitions, and the temperature.
4. Press **Queue experiment**.
5. Stay on that page to watch progress. Each question is asked one at a time. The **Live response** box is partial text until the row is stored.
6. **Pause** holds the queue. **Resume** continues from the questions already stored. **Stop** marks the run interrupted and keeps the rows already saved.

The first completed run is already in the list: **initial-medmcqa-10x10-t0.7**. You can open it in **Results** without starting a new one.
"""
)

st.subheader("Read the scores")
st.markdown(
    """
Open **Results** and pick an experiment.

- **Accuracy** — share of replies whose letter matched the dataset answer.
- **Consistency** — how often the model repeated the same answer. A wrong letter repeated every time is consistent and still wrong.
- **Majority-vote accuracy** — if you keep only the most common letter, how often that letter is right.
- **All-runs-correct** — questions where every repetition was right.

The confidence interval is wide when the experiment has only a few questions. **Re-score stored responses** recalculates these numbers from saved answers. It does not call the model again.
"""
)

st.subheader("Hardware and settings")
st.markdown(
    """
**Hardware** warns you when free memory is under 800 MB or the GPU is at or above 80 C. The worker also pauses a run on its own if safety limits are crossed.

**Configuration** edits context size, batch size, and related settings. Press **Save configuration**, then **Restart inference server**. Until that restart finishes, the model keeps the previous settings. Load one model at a time.

**Reports** writes JSON, CSV, Markdown, and HTML under `reports/generated` on the Jetson. The button does not download those files to your Mac.
"""
)

st.subheader("What this app does not do")
st.markdown(
    """
- It does not give clinical advice.
- It does not read images. The loaded model is text only.
- MedGemma runs on this Jetson. GPT Judge sends stored public-benchmark text to OpenAI only after you save a key, see the cost preview, and approve that send. It does not send patient records, and it does not change the stored MedGemma answers.
- A high consistency score is not proof that the model is reliable.
"""
)
