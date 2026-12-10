"""Streamlit web app: sentiment of Tunisian telecom customer reviews.

Run from the project root (so that .streamlit/config.toml, the theme, is picked up):
    streamlit run app/app.py
"""
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from predict import load_model, predict  # noqa: E402

APP_NAME = "SentiTel"
LABELS = ["Négatif", "Mitigé", "Positif"]
COLORS = {"Négatif": "#E5484D", "Mitigé": "#8B93A1", "Positif": "#1B64BE"}
VERDICT = {  # label shown to the user, light background of the result card
    "Négatif": ("Client mécontent", "#FDECEC"),
    "Mitigé": ("Avis mitigé", "#EEF0F3"),
    "Positif": ("Client satisfait", "#E8F1FC"),
}
# Line icons (Lucide style, stroke = currentColor), used instead of emojis
_PATHS = {
    "Positif": '<path d="M7 10v12"/><path d="M15 5.88 14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4'
               'a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2a3.13 3.13 0 0 1 3 3.88Z"/>',
    "Négatif": '<path d="M17 14V2"/><path d="M9 18.12 10 14H4.17a2 2 0 0 1-1.92-2.56l2.33-8A2 2 0 0 1 6.5 2H20'
               'a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-2.76a2 2 0 0 0-1.79 1.11L12 22a3.13 3.13 0 0 1-3-3.88Z"/>',
    "Mitigé": '<path d="M5 12h14"/>',
    # logo: a speech bubble (a review) holding signal bars (telecom)
    "logo": '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>'
            '<path d="M8 13v-1"/><path d="M12 13v-3.5"/><path d="M16 13V7.5"/>',
}


def icon(name, size=24, color="currentColor", width=2):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="{color}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round">{_PATHS[name]}</svg>')
DEMO_FILE = ROOT / "data" / "demo" / "avis_sans_etoiles.csv"
EXAMPLES = [
    ("Français", "Application nulle, impossible de recharger depuis la mise à jour"),
    ("Darija", "5ayba barcha, el reseau ma3adech yemchi"),
    ("Arabe", "تطبيق ممتاز"),
    ("Anglais", "Very fast and easy to use, thank you!"),
    ("Français", "Application correcte mais le réseau est instable"),
    ("Darija", "application behya barcha, ya3tikom sa7a"),
]


def pick_example():
    """Selecting an example fills the text box and analyses it right away."""
    choice = st.session_state.example
    if choice is not None:
        st.session_state.text = EXAMPLES[choice][1]
        st.session_state.submitted = EXAMPLES[choice][1]


st.set_page_config(page_title=f"{APP_NAME} · Avis clients télécom", page_icon=str(ROOT / "app" / "logo.png"),
                   layout="centered")

st.markdown("""
<style>
  #MainMenu, footer, [data-testid="stToolbar"] { display: none !important; }
  [data-testid="stHeader"] { background: transparent; }
  .block-container { padding-top: 2.5rem; max-width: 860px; }
  h1, h2, h3 { letter-spacing: -0.01em; }
  .hero h1 { font-size: 2.3rem; font-weight: 750; margin: 0 0 .35rem 0; color: #162033; }
  .hero p  { font-size: 1.08rem; color: #4A5568; margin: 0 0 1.4rem 0; }
  .verdict { border-radius: 16px; padding: 1.4rem 1.6rem; display: flex; align-items: center; gap: 1.2rem; margin-top: .6rem; }
  .verdict .badge { width: 60px; height: 60px; border-radius: 50%; display: flex; align-items: center;
                    justify-content: center; flex: none; }
  .prow .pl { display: inline-flex; align-items: center; gap: .5rem; }
  .prow .mini { display: inline-flex; }
  .hero .logo { width: 48px; height: 48px; border-radius: 12px; background: #1B64BE; display: inline-flex;
                align-items: center; justify-content: center; vertical-align: middle; margin-right: .7rem; }
  .hero h1 { display: flex; align-items: center; }
  .verdict .lab { font-size: 1.55rem; font-weight: 700; margin: 0; }
  .verdict .conf { font-size: 1rem; color: #4A5568; margin: .15rem 0 0 0; }
  .probs { background: #FFFFFF; border-radius: 16px; padding: 1.2rem 1.6rem; margin-top: .9rem; }
  .probs .pt { font-weight: 650; color: #162033; margin: 0 0 .8rem 0; }
  .prow { display: flex; align-items: center; gap: .9rem; margin: .55rem 0; }
  .prow .pl { width: 7.5rem; color: #162033; font-size: .98rem; }
  .ptrack { flex: 1; height: 14px; background: #EEF0F3; border-radius: 999px; overflow: hidden; }
  .pfill { height: 100%; border-radius: 999px; }
  .prow .pv { width: 3rem; text-align: right; font-weight: 650; color: #162033; }
  .kpi { background: #FFFFFF; border-radius: 14px; padding: 1rem 1.2rem; }
  .kpi .v { font-size: 1.9rem; font-weight: 750; margin: 0; line-height: 1.15; }
  .kpi .l { font-size: .92rem; color: #4A5568; margin: 0; }
  div[data-testid="stTabs"] button p { font-size: 1.02rem; font-weight: 600; }
  .stButton > button, [data-testid="stFormSubmitButton"] > button { border-radius: 999px; padding: .45rem 1.6rem; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_model():
    return load_model()


model = get_model()

st.markdown(
    f'<div class="hero"><h1><span class="logo">{icon("logo", 28, "#FFFFFF", 2.2)}</span>{APP_NAME}</h1>'
    "<p>Analyse des avis clients des opérateurs télécom : savoir en un instant si un client est "
    "satisfait ou mécontent, en français, arabe, darija ou anglais.</p></div>",
    unsafe_allow_html=True,
)

tab_one, tab_file = st.tabs(["Analyser un avis", "Analyser un fichier d’avis"])

# ------------------------------------------------------------------ one review
with tab_one:
    for key in ("text", "submitted"):
        st.session_state.setdefault(key, "")

    st.selectbox("Avis d’exemple", range(len(EXAMPLES)), index=None, key="example", on_change=pick_example,
                 format_func=lambda i: f"{EXAMPLES[i][0]} · {EXAMPLES[i][1]}",
                 placeholder="Choisir un avis d’exemple…", label_visibility="collapsed")

    st.text_area("Avis du client", key="text", height=120,
                 placeholder="Collez ou écrivez un avis client, puis cliquez sur « Analyser l’avis »",
                 label_visibility="collapsed")
    if st.button("Analyser l’avis", type="primary", icon=":material/search:"):
        st.session_state.submitted = st.session_state.text
        if not st.session_state.text.strip():
            st.info("Écrivez d’abord un avis dans la zone de texte.")

    text = st.session_state.submitted

    if text.strip():
        res = predict(model, [text]).iloc[0]
        if res["sentiment"] == "Vide":
            st.warning("Cet avis ne contient pas de mots à analyser.")
        else:
            label, bg = VERDICT[res["sentiment"]]
            color = COLORS[res["sentiment"]]
            if res["sentiment"] == "Mitigé":
                conf_txt = "Le modèle hésite : l’avis n’est ni clairement positif ni clairement négatif"
            else:
                conf_txt = f'Confiance : {res["confiance"]:.0%}'
            st.markdown(
                f'<div class="verdict" style="background:{bg}">'
                f'<div class="badge" style="background:{color}">{icon(res["sentiment"], 30, "#FFFFFF")}</div><div>'
                f'<p class="lab" style="color:{color}">{label}</p>'
                f'<p class="conf">{conf_txt}</p>'
                f"</div></div>",
                unsafe_allow_html=True,
            )

            rows = ""
            for lab in ["Positif", "Négatif"]:
                p = float(res[f"p_{lab}"])
                rows += (f'<div class="prow"><span class="pl">'
                         f'<span class="mini" style="color:{COLORS[lab]}">{icon(lab, 16, width=2.4)}</span>{lab}</span>'
                         f'<div class="ptrack"><div class="pfill" style="width:{max(p * 100, 1.5):.1f}%;'
                         f'background:{COLORS[lab]}"></div></div>'
                         f'<span class="pv">{p:.0%}</span></div>')
            st.markdown(f'<div class="probs"><p class="pt">Probabilité de chaque sentiment</p>{rows}</div>',
                        unsafe_allow_html=True)

# ------------------------------------------------------------------ file
with tab_file:
    st.write("Importez un fichier CSV d’avis (commentaires Facebook, e-mails, enquêtes…) : "
             "chaque avis est classé et les clients mécontents sont listés en premier.")
    up = st.file_uploader("Fichier CSV", type="csv", label_visibility="collapsed")
    use_demo = up is None and st.toggle("Utiliser un fichier d’exemple (450 avis)", value=True)

    df = pd.read_csv(up) if up is not None else (pd.read_csv(DEMO_FILE) if use_demo else None)

    if df is not None:
        text_cols = [c for c in df.columns if df[c].dtype == object]
        guess_text = next((c for c in text_cols if c.lower() in {"avis", "text", "texte", "commentaire", "review"}),
                          text_cols[0] if text_cols else None)
        guess_group = next((c for c in df.columns if c.lower() in {"operateur", "opérateur", "operator"}), None)
        with st.expander("Colonnes du fichier"):
            c1, c2 = st.columns(2)
            text_col = c1.selectbox("Colonne des avis", text_cols,
                                    index=text_cols.index(guess_text) if guess_text else 0)
            group_opts = ["(aucune)"] + [c for c in df.columns if c != text_col]
            group_col = c2.selectbox("Regrouper par", group_opts,
                                     index=group_opts.index(guess_group) if guess_group in group_opts else 0)

        with st.spinner("Analyse en cours…"):
            res = pd.concat([df.reset_index(drop=True),
                             predict(model, df[text_col]).reset_index(drop=True)], axis=1)
        res = res[res["sentiment"] != "Vide"]
        share = res["sentiment"].value_counts(normalize=True)

        k = st.columns(4)
        tiles = [(f"{len(res):,}".replace(",", " "), "avis analysés", "#162033"),
                 (f"{share.get('Négatif', 0):.0%}", "mécontents", COLORS["Négatif"]),
                 (f"{share.get('Mitigé', 0):.0%}", "mitigés", COLORS["Mitigé"]),
                 (f"{share.get('Positif', 0):.0%}", "satisfaits", COLORS["Positif"])]
        for col, (v, l, c) in zip(k, tiles):
            col.markdown(f'<div class="kpi"><p class="v" style="color:{c}">{v}</p><p class="l">{l}</p></div>',
                         unsafe_allow_html=True)

        if group_col != "(aucune)":
            pretty = {"operateur": "opérateur"}.get(group_col.lower(), group_col)
            st.subheader(f"Satisfaction par {pretty}")
            agg = res.groupby([group_col, "sentiment"]).size().reset_index(name="avis")
            agg["part"] = agg["avis"] / agg.groupby(group_col)["avis"].transform("sum")
            agg["ordre"] = agg["sentiment"].map({l: i for i, l in enumerate(LABELS)})
            chart = (alt.Chart(agg).mark_bar(height=26, stroke="#F6F5F1", strokeWidth=2)
                     .encode(x=alt.X("part:Q", stack="normalize", axis=alt.Axis(format="%", grid=False), title=None),
                             y=alt.Y(f"{group_col}:N", title=None),
                             color=alt.Color("sentiment:N", scale=alt.Scale(domain=LABELS, range=[COLORS[l] for l in LABELS]),
                                             legend=alt.Legend(orient="bottom", title=None)),
                             order=alt.Order("ordre:Q"),
                             tooltip=[alt.Tooltip(f"{group_col}:N"), alt.Tooltip("sentiment:N"),
                                      alt.Tooltip("avis:Q"), alt.Tooltip("part:Q", format=".0%")])
                     .configure_view(stroke=None))
            st.altair_chart(chart.properties(height=56 * agg[group_col].nunique() + 30), width="stretch")

        st.subheader("Clients mécontents à recontacter en priorité")
        shown = [c for c in [group_col if group_col != "(aucune)" else None, text_col] if c]
        neg = res[res["sentiment"] == "Négatif"].sort_values("confiance", ascending=False)[shown + ["confiance"]].copy()
        neg["confiance"] = neg["confiance"] * 100
        st.dataframe(neg.head(50), width="stretch", hide_index=True,
                     column_config={c: c.capitalize().replace("Operateur", "Opérateur") for c in shown} | {
                         "confiance": st.column_config.ProgressColumn(
                         "certitude", format="%.0f%%", min_value=0, max_value=100)})

        st.download_button("Télécharger les résultats (CSV)",
                           res.drop(columns=["langue"], errors="ignore").to_csv(index=False).encode("utf-8-sig"),
                           file_name="avis_analyses.csv", mime="text/csv")
