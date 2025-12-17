import streamlit as st
from face_utils import load_image, extract_embedding, cosine_similarity

st.set_page_config(page_title="Facial Comparator", layout="centered")

st.title("🧑‍🦰 Facial Similarity Comparator")
st.write("Se suben dos imágenes para comparar que tan parecidos son los rostros.")

img1 = st.file_uploader("Imagen 1", type=["jpg", "png"])
img2 = st.file_uploader("Imagen 2", type=["jpg", "png"])

if img1 and img2:
    try:
        st.image([img1, img2], caption=["Imagen 1", "Imagen 2"], width=250)

        emb1 = extract_embedding(load_image(img1))
        emb2 = extract_embedding(load_image(img2))

        similarity = cosine_similarity(emb1, emb2)
        similarity_percent = round(similarity * 100, 2)

        st.subheader("Resultado")
        st.progress(min(similarity, 1.0))
        st.success(f"Similitud facial: {similarity_percent}%")

        if similarity_percent > 70:
            st.write("🔍 Los rostros son muy parecidos")
        elif similarity_percent > 50:
            st.write("🙂 Los rostros tienen cierto parecido")
        else:
            st.write("❌ Los rostros no se parecen")

    except Exception as e:
        st.error("No se pudo detectar un rostro en una de las imágenes.")
