"""Streamlit chat UI for the RAG document assistant."""

import streamlit as st

import api_client
from api_client import BackendError

st.set_page_config(
    page_title="Asistente RAG - Documentación Dinámica",
    page_icon="📚",
    layout="wide",
)


def init_session_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("active_documents", [])


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander("📍 Fuentes consultadas"):
        for source in sources:
            st.markdown(f"- {source['document']} — pág. {source['page']}")


def index_documents(uploaded_files: list) -> None:
    with st.spinner("Extrayendo texto, troceando y generando vectores en ChromaDB..."):
        try:
            result = api_client.upload_documents(
                [(file.name, file.getvalue()) for file in uploaded_files]
            )
        except BackendError as exc:
            st.error(f"Error al procesar: {exc}")
            return

    st.session_state.active_documents = result["indexed_documents"]
    # A new session starts with an empty chat so answers about different documents don't mix.
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "✅ **Sesión iniciada con éxito.**\n\n"
                f"He indexado {len(result['indexed_documents'])} documento(s) "
                f"en un total de **{result['indexed_chunks']} fragmentos vectoriales**.\n\n"
                "¿Qué deseas consultar sobre este material?"
            ),
        }
    ]
    st.rerun()


def render_sidebar() -> None:
    with st.sidebar:
        st.header("⚙️ Gestión Documental")
        st.caption("Modo Sesión: Los documentos cargados reemplazarán el contexto anterior.")

        uploaded_files = st.file_uploader(
            "Subir uno o varios archivos PDF",
            type=["pdf"],
            accept_multiple_files=True,
            help="Selecciona los manuales o guías sobre los que deseas consultar.",
        )
        if st.button("Indexar y comenzar sesión", type="primary", width="stretch"):
            if uploaded_files:
                index_documents(uploaded_files)
            else:
                st.warning("Selecciona al menos un archivo PDF antes de indexar.")

        st.divider()
        st.subheader("📄 Fuentes Activas")
        if st.session_state.active_documents:
            for document in st.session_state.active_documents:
                st.markdown(f"- `{document}`")
        else:
            st.info("No hay documentos indexados en esta sesión.")


def render_feedback(index: int, message: dict) -> None:
    rating = st.feedback("thumbs", key=f"feedback_{index}")
    if rating is None or message["feedback_sent"]:
        return
    try:
        api_client.send_feedback(
            message["question"], message["content"], message["sources"], rating
        )
    except BackendError as exc:
        st.error(f"No se pudo guardar la valoración: {exc}")
        return
    message["feedback_sent"] = True


def render_chat_history() -> None:
    for index, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            render_sources(message.get("sources", []))
            if "question" in message:
                render_feedback(index, message)


def answer_question(question: str) -> None:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with (
        st.chat_message("assistant"),
        st.spinner("Buscando fragmentos relevantes y redactando respuesta..."),
    ):
        try:
            result = api_client.ask(question)
        except BackendError as exc:
            st.warning(str(exc))
            return

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
            "question": question,
            "feedback_sent": False,
        }
    )
    st.rerun()  # Redraw from the history so the new answer gets its feedback buttons.


def main() -> None:
    init_session_state()
    render_sidebar()

    st.title("Asistente RAG Multi-Documento")
    st.markdown("Consulta especificaciones técnicas y operativas con trazabilidad de fuentes.")
    if not st.session_state.active_documents and api_client.get_indexed_chunks() == 0:
        st.info(
            "👈 Comienza subiendo uno o más documentos PDF en la barra lateral "
            "para iniciar la sesión."
        )

    render_chat_history()
    if question := st.chat_input("Escribe tu pregunta sobre la documentación cargada..."):
        answer_question(question)


main()
