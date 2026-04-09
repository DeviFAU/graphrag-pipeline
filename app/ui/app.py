import sys, tempfile, os
from pathlib import Path
# Point to project root (two levels up from app/ui/)
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import streamlit as st
from app.pipeline import GraphRAGPipeline
from app.config import KG_VIZ_PATH

st.set_page_config(page_title="GraphRAG", page_icon="🧠", layout="wide")

# ── Session ────────────────────────────────────────────────────────────────
if "pipeline" not in st.session_state:
    p = GraphRAGPipeline()
    try: p.load(); st.session_state.ready = True
    except: st.session_state.ready = False
    st.session_state.pipeline = p
if "history" not in st.session_state:
    st.session_state.history = []

pipeline = st.session_state.pipeline

# ── Header ──────────────────────────────────────────────────────────────────
st.title("🧠 GraphRAG — Technical Document Q&A")

# ── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("📁 Upload Files")
    st.caption("PDF, TXT, MD, PNG, JPG — any mix")
    uploads = st.file_uploader("", accept_multiple_files=True,
                               type=["pdf","txt","md","png","jpg","jpeg"])

    if st.button("🚀 Build Pipeline", type="primary", use_container_width=True):
        if not uploads:
            st.warning("Upload at least one file.")
        else:
            tmp = tempfile.mkdtemp()
            paths = []
            for uf in uploads:
                p = os.path.join(tmp, uf.name)
                with open(p,"wb") as f: f.write(uf.read())
                paths.append(p)
            with st.spinner("Processing... this may take a few minutes."):
                try:
                    pipeline.ingest(paths)
                    st.session_state.ready = True
                    st.success("✅ Pipeline ready!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error: {e}")

    st.divider()
    if st.session_state.ready:
        s = pipeline.stats()
        st.subheader("📊 Stats")
        c1, c2 = st.columns(2)
        c1.metric("Nodes",   s["kg"].get("nodes",0))
        c2.metric("Edges",   s["kg"].get("edges",0))
        c1.metric("Vectors", s["vector"].get("total",0))
        c2.metric("Sources", s["vector"].get("sources",0))
    else:
        st.info("Upload files → Build Pipeline to start.")

# ── Tabs ────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["💬 Chat", "🕸️ Knowledge Graph", "🔍 Debug"])

# ── Chat ────────────────────────────────────────────────────────────────────
with tab1:
    for msg in st.session_state.history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "meta" in msg:
                m   = msg["meta"]
                c   = m.get("confidence",0)
                col = "green" if c>=0.7 else "orange" if c>=0.4 else "red"
                st.markdown(f"**Confidence:** :{col}[{c:.0%}]")
                if m.get("warning"):       st.warning(m["warning"])
                if m.get("sources"):
                    with st.expander("📚 Sources"):
                        [st.text(s) for s in m["sources"]]
                if m.get("graph_context"):
                    with st.expander("🕸️ Graph context"):
                        st.code(m["graph_context"])
                if m.get("unsupported_claims"):
                    with st.expander("⚠️ Unverified claims"):
                        [st.text(f"• {c}") for c in m["unsupported_claims"]]

    if q := st.chat_input("Ask a question...", disabled=not st.session_state.ready):
        st.session_state.history.append({"role":"user","content":q})
        with st.chat_message("user"): st.markdown(q)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    r   = pipeline.query(q)
                    c   = r.confidence
                    col = "green" if c>=0.7 else "orange" if c>=0.4 else "red"
                    st.markdown(r.answer)
                    st.markdown(f"**Confidence:** :{col}[{c:.0%}]")
                    if r.warning: st.warning(r.warning)
                    if r.sources:
                        with st.expander("📚 Sources"): [st.text(s) for s in r.sources]
                    if r.graph_context:
                        with st.expander("🕸️ Graph context"): st.code(r.graph_context)
                    st.session_state.history.append({
                        "role":"assistant","content":r.answer,
                        "meta":{"confidence":r.confidence,"warning":r.warning,
                                "sources":r.sources,"graph_context":r.graph_context,
                                "unsupported_claims":r.unsupported_claims}
                    })
                except Exception as e:
                    st.error(f"Error: {e}")

    if not st.session_state.ready:
        st.info("👈 Upload files in the sidebar and click Build Pipeline.")

# ── KG Viz ──────────────────────────────────────────────────────────────────
with tab2:
    st.subheader("Interactive Knowledge Graph")
    if Path(KG_VIZ_PATH).exists():
        st.components.v1.html(open(KG_VIZ_PATH).read(), height=750)
    else:
        st.info("Graph will appear here after ingestion.")

    if st.session_state.ready:
        st.divider()
        ent = st.text_input("🔍 Search entity:")
        if ent:
            from app.graph.traversal import search_entities, get_neighbors
            hits = search_entities(pipeline.G, ent, top_k=8)
            for name, score in hits:
                with st.expander(f"**{name}** ({score:.2f})"):
                    st.json(get_neighbors(pipeline.G, name, depth=2))

# ── Debug ────────────────────────────────────────────────────────────────────
with tab3:
    st.subheader("Retrieval Inspector")
    if st.session_state.ready:
        dq = st.text_input("Debug query:")
        if dq:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Vector Results**")
                for i, r in enumerate(pipeline.vs.search(dq, top_k=5), 1):
                    with st.expander(f"[{i}] {Path(r['source_file']).name} ({r['score']:.3f})"):
                        st.text(r["text"][:400])
            with c2:
                st.markdown("**Graph Context**")
                from app.graph.traversal import get_context_string
                st.code(get_context_string(pipeline.G, dq) or "No entities found.")
    else:
        st.info("Build pipeline first.")
