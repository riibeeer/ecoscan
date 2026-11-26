import io
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO

MODEL_PATH = Path(__file__).parent / "best.pt"
IMGSZ = 1024      # resolução de treino/avaliação do exp4
MAX_SIDE = 1600   # reduz fotos grandes de celular

st.set_page_config(page_title="EcoScan", layout="wide")


@st.cache_resource
def load_model(path):
    return YOLO(str(path))


model = load_model(MODEL_PATH)

st.title("EcoScan")
st.caption("Detecção de materiais recicláveis em imagens")

conf_pct = st.sidebar.slider("Confiança mínima (%)", 5, 100, 25, 5)

file = st.file_uploader("Envie uma imagem", type=["jpg", "jpeg", "png"])

if file is None:
    st.info("Envie uma imagem para iniciar a detecção.")
    st.stop()

img = Image.open(file)
img = ImageOps.exif_transpose(img).convert("RGB")
img.thumbnail((MAX_SIDE, MAX_SIDE))  # só reduz, nunca amplia

with st.spinner("Detectando..."):
    result = model.predict(
        img, conf=conf_pct / 100, imgsz=IMGSZ, device="cpu", verbose=False
    )[0]
annotated = Image.fromarray(result.plot()[:, :, ::-1])

col1, col2 = st.columns(2)
with col1:
    st.subheader("Original")
    st.image(img)
with col2:
    st.subheader("Detecções")
    st.image(annotated)

buf = io.BytesIO()
annotated.save(buf, format="PNG")
st.download_button(
    "Baixar imagem anotada",
    data=buf.getvalue(),
    file_name="ecoscan_resultado.png",
    mime="image/png",
)

boxes = result.boxes
if len(boxes) == 0:
    st.warning("Nenhum material detectado com essa confiança mínima. Tente diminuir o valor no menu lateral.")
else:
    df = pd.DataFrame(
        {
            "Classe": [model.names[int(c)] for c in boxes.cls],
            "Confiança (%)": (boxes.conf.cpu().numpy() * 100).round(1),
        }
    )
    df.index += 1

    resumo = (
        df["Classe"]
        .value_counts()
        .rename_axis("Material")
        .reset_index(name="Quantidade")
    )

    t1, t2 = st.columns(2)
    with t1:
        st.subheader("Contagem por material")
        st.dataframe(resumo, hide_index=True)
    with t2:
        st.subheader("Detecções")
        st.dataframe(df)
