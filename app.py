"""Your app.    Run: streamlit run app.py"""
import hmac
import random
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

import api
from model import CLASSES, load_model, predict

MODEL_FILE = Path("model.pt")
TEST_FOLDER = Path("data/test")
LOG_FILE = Path("experiments.csv")      # written by train.py, one line per training run

TEAM = "ALLAN"
WHAT_WE_LEARNED = """Augmentation gave the biggest gain, from X% to Y% validation accuracy.
Training the last block added Z points, and efficientnet_b0 beat mobilenet_v3_small by W points.
With only 100 validation photos, gaps of 2 or 3 points may be luck."""


SURE = 0.6      # below this probability, the app says "not sure"
BINS = {        # which bin, and one tip. Sorting rules change from one city to another: check yours.
    "cardboard": ("📦", "Paper and cardboard bin", "Flatten boxes. Greasy or wet cardboard goes in the general waste."),
    "glass": ("🍾", "Glass bin", "Bottles and jars only, empty. No plates, mirrors or light bulbs."),
    "metal": ("🥫", "Packaging bin", "Cans, tins, foil trays and aerosols, empty."),
    "paper": ("📄", "Paper and cardboard bin", "Only if dry and clean: used tissues go in the general waste."),
    "plastic": ("🧴", "Packaging bin", "Bottles, pots, trays and bags, empty."),
}

st.set_page_config(page_title="Smart Bin", page_icon="♻️")


@st.cache_resource(show_spinner="Loading the model")
def get_model(changed_at):          # reloaded only when model.pt changes
    return load_model(MODEL_FILE)


def try_page(model):
    # TO_DO 6: the bin to use with a tip, an honest "not sure", and example photos for visitors with no waste at hand.
    st.header("Which bin?")
    st.caption("One piece of waste per photo, seen from above, filling most of the picture.")
    source = st.radio("Photo", ["Upload", "Camera", "Example"], horizontal=True)
    if source == "Upload":
        file = st.file_uploader("Choose a photo", type=["jpg", "jpeg", "png"])
    elif source == "Camera":
        file = st.camera_input("Take a photo")
    else:
        another = st.button("Another example")
        if another or "example" not in st.session_state:
            st.session_state.example = random.choice(sorted(TEST_FOLDER.glob("*.jpg")))
        file = st.session_state.example
        st.caption("A test photo: the model never saw it during training.")
    if file is None:
        return
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")        # phone photos: put them upright
    probabilities = predict(model, [image])[0].tolist()
    best, second = sorted(range(len(CLASSES)), key=lambda i: probabilities[i], reverse=True)[:2]
    left, right = st.columns(2)
    left.image(image)
    icon, bin_name, tip = BINS[CLASSES[best]]
    if probabilities[best] >= SURE:
        right.metric(f"{probabilities[best]:.0%} sure", f"{icon} {CLASSES[best].capitalize()}")
        right.success(f"**{bin_name}**. {tip}")
    else:
        right.metric("Not sure", f"{CLASSES[best].capitalize()} or {CLASSES[second]}?")
        right.warning("\n\n".join([f"{CLASSES[k].capitalize()} ({probabilities[k]:.0%}): {BINS[CLASSES[k]][1]}"
                                   for k in (best, second)] + ["Try another photo: closer, one object, plain background."]))
    right.bar_chart(pd.Series(probabilities, index=CLASSES), horizontal=True)


def about_page(model):
    st.header("How we built it")
    # TO_DO 7: who we are, which model, what we tried and what it changed.
    st.write(f"By **{TEAM}**, Master BDIA, Deep Learning for Image Analysis.")
    if model is not None:
        st.write(f"Model in this app: **{type(model).__name__}** pretrained on ImageNet, "
                 f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters, 5 outputs.")
    st.markdown(f"""
Only 100 photos per class: far too few to train a network from scratch. So we start from a network
pretrained on ImageNet and adapt it to our 5 classes (**transfer learning**, lecture 3).

**Our ideas**
1. **Fine-tune the last block, not only the last layer.** Our photos look like ImageNet photos: the early layers
   (edges, textures) stay frozen, and the last block, the most specific to ImageNet, learns with the new layer (strategy B of TP4).
2. **Two learning rates.** The new layer starts from random weights (lr = 1e-3), the pretrained last block learns
   10 times slower (1e-4) so that it adapts without forgetting what it knows. Both decrease along a cosine.
3. **Frozen BatchNorm really frozen.** `model.train()` would keep updating the statistics of the frozen BatchNorm layers:
   we put them back in eval mode (TP4).
4. **Data augmentation.** Random crops, left-right and upside-down flips, light and colour changes: the same kinds of
   changes as in the test photos, which are taken from above, cropped, flipped and recoloured.
5. **Test-time augmentation.** The app averages the predictions of the photo and of its two flipped copies.
6. **An honest app.** Below {SURE:.0%} it says "not sure" and gives the two most likely bins.
""")
    st.subheader("Our experiments")
    if not LOG_FILE.exists():
        st.write("No training run yet: `python train.py` writes one line per run in experiments.csv.")
        return
    runs = pd.read_csv(LOG_FILE)
    for column in ["val_accuracy", "val_accuracy_app"]:
        runs[column] = runs[column].map("{:.1%}".format)
    st.dataframe(runs.fillna("").rename(columns={
        "date": "When", "model": "Model", "last_block": "Last block trained", "augment": "Augmentation", "tta": "TTA",
        "epochs": "Epochs", "lr": "LR new layer", "old_layers_lr": "LR last block", "val_accuracy": "Validation accuracy",
        "val_accuracy_app": "Validation accuracy in the app", "minutes": "Minutes", "note": "Note"}), hide_index=True)
    st.caption("One line per run of train.py, changing one thing at a time. Validation = 100 photos never used for "
               "training, so 1 photo = 1 point: a difference of 2 or 3 points may be luck. The model in this app comes "
               "from the last run.")
    if WHAT_WE_LEARNED:
        st.write(WHAT_WE_LEARNED)


# ------------------------------------------------------------------ submission page: complete, nothing to change
def predict_test_set(model):
    files = sorted(TEST_FOLDER.glob("*.jpg"))
    names, bar = [], st.progress(0.0, "Looking at the test images")
    for i in range(0, len(files), 32):
        images = [Image.open(f).convert("RGB") for f in files[i:i + 32]]
        names += [CLASSES[k] for k in predict(model, images).argmax(dim=1).tolist()]
        bar.progress(len(names) / len(files), f"{len(names)} of {len(files)} images")
    bar.empty()
    return pd.DataFrame({"id": [f.stem for f in files], "prediction": names})


def show_error(e):
    st.error("\n\n".join([str(e), *[f"- {d}" for d in e.details]]))


def submit_page(model, version):
    st.header("Send our predictions")
    pin = api.get_secret("APP_PIN")
    if not pin:
        st.warning("Choose an APP_PIN in your .env file (or in the Secrets box online): it keeps visitors off this page.")
        return
    if not st.session_state.get("unlocked"):
        with st.form("pin"):
            typed = st.text_input("Team PIN", type="password")
            if st.form_submit_button("Enter"):
                if hmac.compare_digest(typed.encode(), pin.encode()):
                    st.session_state.unlocked = True
                    st.rerun()
                time.sleep(1)
                st.error("Wrong PIN.")
        return

    if st.button("Check our token"):
        try:
            team = api.check_team()
            st.success(f"Hello {team['team']}. Submissions are {'open' if team['phase'] == 'open' else 'closed'}, "
                       f"{team['attempts_left']} attempts left.")
        except api.ApiError as e:
            show_error(e)

    if model is None:
        return
    if st.button("1. Predict the test images"):
        st.session_state.table, st.session_state.table_version = predict_test_set(model), version
    table = st.session_state.get("table")
    if table is None:
        return
    if st.session_state.table_version != version:
        st.warning("Your model has changed: predict the test images again.")
        return
    csv_text = table.to_csv(index=False)
    st.write("Images per class:", table["prediction"].value_counts().reindex(CLASSES, fill_value=0).to_frame("images").T)
    st.download_button("Download the CSV", csv_text, "submission.csv", "text/csv")

    already_sent = st.session_state.get("sent") == csv_text
    if st.button("2. Send to the leaderboard (uses 1 attempt)", type="primary", disabled=already_sent):
        try:
            with st.spinner("Sending"):
                st.session_state.result = api.submit(csv_text)
            st.session_state.sent = csv_text
            st.rerun()
        except api.ApiError as e:
            show_error(e)
    if already_sent:
        r = st.session_state.result
        st.success(r["message"])
        for column, name, value in zip(st.columns(4), ["Score", "Best score", "Rank", "Attempts left"],
                                       [f"{r['score']:.1%}", f"{r['best_score']:.1%}", r["rank"], r["attempts_left"]]):
            column.metric(name, value)


# ------------------------------------------------------------------ the app
st.title("Smart Bin")
model, version = None, None
if MODEL_FILE.exists():
    version = MODEL_FILE.stat().st_mtime
    model = get_model(version)
else:
    st.info("No model yet. Complete the TO_DOs, then run: python train.py")

try_tab, about_tab, submit_tab = st.tabs(["Try it", "About", "Submit"])
with try_tab:
    if model is not None:
        try_page(model)
with about_tab:
    about_page(model)
with submit_tab:
    submit_page(model, version)
