"""VoxTel : la voix des clients télécom. Application web Streamlit (thème nuit).

Run from the project root (so that .streamlit/config.toml, the dark theme, is picked up):
    streamlit run app/app.py
"""
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import preprocess as pp  # noqa: E402
from predict import MITIGE_THRESHOLD, load_model, predict  # noqa: E402
from word_contributions import word_contributions  # noqa: E402

APP_NAME = "VoxTel"
LABELS = ["Négatif", "Mitigé", "Positif"]
COLORS = {"Négatif": "#FF5C8A", "Mitigé": "#B794F6", "Positif": "#4DA3FF"}
VERDICT = {  # title shown to the user, translucent background of the result card
    "Négatif": ("Client mécontent", "rgba(255,92,138,.13)"),
    "Mitigé": ("Avis mitigé", "rgba(183,148,246,.13)"),
    "Positif": ("Client satisfait", "rgba(77,163,255,.13)"),
}
ACTIONS = {
    "Négatif": ("À rappeler en priorité", "Le client exprime clairement son mécontentement : à traiter en premier par le service client."),
    "Mitigé": ("À relire par un humain", "L’avis mélange du positif et du négatif : le modèle hésite, mieux vaut une lecture humaine."),
    "Positif": ("À valoriser", "Client satisfait : un remerciement, ou un témoignage à mettre en avant."),
}
LANG_NAMES = {"arabizi": "darija"}

# ------------------------------------------------------------------ icons
_PATHS = {
    "Positif": '<path d="M7 10v12"/><path d="M15 5.88 14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4'
               'a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2a3.13 3.13 0 0 1 3 3.88Z"/>',
    "Négatif": '<path d="M17 14V2"/><path d="M9 18.12 10 14H4.17a2 2 0 0 1-1.92-2.56l2.33-8A2 2 0 0 1 6.5 2H20'
               'a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-2.76a2 2 0 0 0-1.79 1.11L12 22a3.13 3.13 0 0 1-3-3.88Z"/>',
    "Mitigé": '<path d="M5 12h14"/>',
}


def icon(name, size=24, color="currentColor", width=2):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="{color}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round">{_PATHS[name]}</svg>')


def logo(size=56):
    """VoxTel logo: a speech bubble (a customer voice) holding rising signal bars, on a blue-to-purple tile."""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 100 100">'
            '<defs><linearGradient id="vg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#257DE0"/>'
            '<stop offset="1" stop-color="#8B5CF6"/></linearGradient>'
            '<linearGradient id="vb" x1="0" y1="1" x2="0" y2="0"><stop offset="0" stop-color="#257DE0"/>'
            '<stop offset="1" stop-color="#8B5CF6"/></linearGradient></defs>'
            '<rect width="100" height="100" rx="24" fill="url(#vg)"/>'
            '<path d="M20 22h60a8 8 0 0 1 8 8v30a8 8 0 0 1-8 8H48L30 84V68h-10a8 8 0 0 1-8-8V30a8 8 0 0 1 8-8z" fill="#fff"/>'
            '<rect x="31" y="46" width="8" height="12" rx="3" fill="url(#vb)"/>'
            '<rect x="46" y="38" width="8" height="20" rx="3" fill="url(#vb)"/>'
            '<rect x="61" y="29" width="8" height="29" rx="3" fill="url(#vb)"/></svg>')


DEMO_FILE = ROOT / "data" / "demo" / "avis_sans_etoiles.csv"
EXAMPLES = [
    ("Français", "Application nulle, impossible de recharger depuis la mise à jour"),
    ("Darija", "5ayba barcha, el reseau ma3adech yemchi"),
    ("Arabe", "تطبيق ممتاز"),
    ("Anglais", "Very fast and easy to use, thank you!"),
    ("Français", "Application correcte mais le réseau est instable"),
    ("Darija", "application behya barcha, ya3tikom sa7a"),
]
STOPWORDS = set("""le la les de des du un une et est pas que qui pour sur dans par avec mon ma mes je il elle on nous vous ils ne se ce
cette ces au aux en y a ai ont the is it to of and in for this that my me you your but not no are was be have has with on at
من في على الى إلى عن مع هذا هذه ما لا هو هي انا أنا كل لي لم ان أن او أو
application l'application app apps c'est j'ai n'est qu'il d'une est-ce télécom orange ooredoo tunisie telecom""".split())


def pick_example():
    """Selecting an example fills the text box and analyses it right away."""
    choice = st.session_state.example
    if choice is not None:
        st.session_state.text = EXAMPLES[choice][1]
        st.session_state.submitted = EXAMPLES[choice][1]


st.set_page_config(page_title=f"{APP_NAME} · La voix des clients télécom", page_icon=str(ROOT / "app" / "logo.png"),
                   layout="centered")

st.markdown("""
<style>
  @property --num { syntax: '<integer>'; initial-value: 0; inherits: false; }
  #MainMenu, footer, [data-testid="stToolbar"] { display: none !important; }
  [data-testid="stHeader"] { background: transparent; }
  .block-container { padding-top: 2.2rem; max-width: 1020px; position: relative; z-index: 1; }
  html, body, .stApp { background: #080B1A; }
  /* animated aurora background */
  .stApp::before { content: ""; position: fixed; inset: -20%; z-index: 0; pointer-events: none;
     background: radial-gradient(40% 35% at 18% 20%, rgba(37,125,224,.30), transparent 70%),
                 radial-gradient(38% 34% at 85% 15%, rgba(139,92,246,.28), transparent 70%),
                 radial-gradient(45% 40% at 60% 90%, rgba(37,99,235,.20), transparent 70%);
     animation: aurora 22s ease-in-out infinite alternate; filter: blur(24px); }
  @keyframes aurora { 0% { transform: translate3d(0,0,0) scale(1); } 50% { transform: translate3d(3%,2%,0) scale(1.08); }
                      100% { transform: translate3d(-3%,-2%,0) scale(1.03); } }
  @keyframes fadeUp { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
  @keyframes grow { from { transform: scaleX(0); } to { transform: scaleX(1); } }
  @keyframes glow { 0%,100% { box-shadow: 0 0 0 0 rgba(139,92,246,.45); } 50% { box-shadow: 0 0 28px 6px rgba(77,163,255,.35); } }
  @keyframes slide { from { left: 50%; } to { left: var(--p); } }
  @keyframes pop { 0% { transform: scale(.6); opacity: 0; } 70% { transform: scale(1.08); } 100% { transform: scale(1); opacity: 1; } }
  @keyframes count { from { --num: 0; } to { --num: var(--v); } }
  @keyframes shimmer { to { background-position: 200% center; } }

  .hero { animation: fadeUp .8s ease both; }
  .hero .row { display: flex; align-items: center; gap: 1rem; }
  .hero .logo { display: inline-flex; border-radius: 16px; animation: glow 3.2s ease-in-out infinite; }
  .hero h1 { font-size: 2.7rem; font-weight: 800; margin: 0; letter-spacing: -0.02em; line-height: 1.1; padding: 0;
     background: linear-gradient(90deg, #6CB4FF, #A78BFA, #6CB4FF); background-size: 200% auto;
     -webkit-background-clip: text; background-clip: text; color: transparent; animation: shimmer 6s linear infinite; }
  .hero p { font-size: 1.08rem; color: #AEB8E6; margin: .6rem 0 1rem 0; max-width: 46rem; }
  .chips { display: flex; flex-wrap: wrap; gap: .5rem; margin-bottom: 1.2rem; }
  .chip { font-size: .82rem; color: #C9D2FF; padding: .28rem .8rem; border-radius: 999px;
          background: rgba(139,92,246,.12); border: 1px solid rgba(139,92,246,.35); }

  .glass { background: rgba(20,26,56,.62); border: 1px solid rgba(120,140,255,.16); border-radius: 18px;
           backdrop-filter: blur(8px); padding: 1.2rem 1.5rem; margin-top: .9rem; animation: fadeUp .6s ease both; }
  .glass h4 { margin: 0 0 .8rem 0; font-size: 1.02rem; font-weight: 650; color: #E8ECFF; }
  .verdict { border-radius: 20px; padding: 1.5rem 1.7rem; display: flex; align-items: center; gap: 1.3rem; margin-top: .8rem;
             border: 1px solid rgba(255,255,255,.08); animation: fadeUp .6s ease both; }
  .verdict .badge { width: 66px; height: 66px; border-radius: 50%; display: flex; align-items: center; justify-content: center;
                    flex: none; animation: pop .7s cubic-bezier(.2,.9,.3,1.3) both; }
  .verdict .lab { font-size: 1.7rem; font-weight: 750; margin: 0; }
  .verdict .conf { font-size: 1rem; color: #AEB8E6; margin: .2rem 0 0 0; }
  .meter { position: relative; height: 14px; border-radius: 999px; margin: 2.1rem 0 .4rem 0;
           background: linear-gradient(90deg, #FF5C8A 0%, #B794F6 50%, #4DA3FF 100%); }
  .meter .dot { position: absolute; top: 50%; width: 26px; height: 26px; margin: -13px 0 0 -13px; border-radius: 50%;
                background: #fff; border: 4px solid #0B1030; box-shadow: 0 0 18px rgba(255,255,255,.6);
                left: var(--p); animation: slide 1.3s cubic-bezier(.2,.8,.2,1) both; }
  .meter-lab { display: flex; justify-content: space-between; font-size: .82rem; color: #8F9BD0; }
  .prow { display: flex; align-items: center; gap: .9rem; margin: .6rem 0; }
  .prow .pl { width: 7.5rem; color: #E8ECFF; font-size: .98rem; display: inline-flex; align-items: center; gap: .5rem; }
  .ptrack { flex: 1; height: 14px; background: rgba(255,255,255,.07); border-radius: 999px; overflow: hidden; }
  .pfill { height: 100%; border-radius: 999px; transform-origin: left; animation: grow 1.2s cubic-bezier(.2,.8,.2,1) both; }
  .prow .pv { width: 3rem; text-align: right; font-weight: 650; color: #E8ECFF; }
  .words { display: flex; flex-wrap: wrap; gap: .4rem; }
  .w { padding: .25rem .7rem; border-radius: 999px; font-size: .95rem; color: #fff; animation: pop .5s ease both; }
  .legend { font-size: .82rem; color: #8F9BD0; margin-top: .7rem; }
  .action { border-left: 4px solid; padding: .7rem 1rem; border-radius: 8px; background: rgba(255,255,255,.04); }
  .action b { color: #fff; }
  .kpi { background: rgba(20,26,56,.62); border: 1px solid rgba(120,140,255,.16); border-radius: 16px; padding: 1rem 1.2rem;
         animation: fadeUp .7s ease both; }
  .kpi .v { font-size: 2.1rem; font-weight: 780; margin: 0; line-height: 1.15; }
  .kpi .l { font-size: .9rem; color: #AEB8E6; margin: 0; }
  .count { animation: count 1.5s cubic-bezier(.2,.8,.2,1) both; counter-reset: num var(--num); }
  .count.pct::after { content: counter(num) " %"; }
  .count.int::after { content: counter(num); }
  .note { color: #8F9BD0; font-size: .88rem; margin: .2rem 0 .8rem 0; }
  h2, h3 { color: #E8ECFF !important; letter-spacing: -0.01em; }
  div[data-testid="stTabs"] button p { font-size: 1.02rem; font-weight: 600; }
  .stButton > button, [data-testid="stFormSubmitButton"] > button, .stDownloadButton > button {
      border: 0; border-radius: 999px; padding: .5rem 1.7rem; color: #fff;
      background: linear-gradient(90deg, #257DE0, #8B5CF6); transition: transform .15s, box-shadow .2s; }
  .stButton > button:hover, .stDownloadButton > button:hover { transform: translateY(-2px); box-shadow: 0 8px 26px rgba(139,92,246,.45); color: #fff; }
  textarea, [data-baseweb="select"] > div { background: rgba(20,26,56,.7) !important; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_model():
    return load_model()


model = get_model()


# ------------------------------------------------------------------ chart helpers (dark theme)
def dark(chart, height=None):
    c = chart.configure(background="rgba(0,0,0,0)").configure_view(strokeWidth=0)
    c = c.configure_axis(labelColor="#AEB8E6", titleColor="#AEB8E6", gridColor="rgba(255,255,255,.08)",
                         domainColor="rgba(255,255,255,.2)", tickColor="rgba(255,255,255,.2)", labelFontSize=12, titleFontSize=12)
    c = c.configure_legend(labelColor="#E8ECFF", titleColor="#AEB8E6", orient="bottom", labelFontSize=12)
    return c.properties(height=height) if height else c


def kpi_tile(col, value, label, color="#E8ECFF", kind="pct", delay=0.0):
    col.markdown(f'<div class="kpi" style="animation-delay:{delay}s"><p class="v" style="color:{color}">'
                 f'<span class="count {kind}" style="--v:{int(round(value))}"></span></p><p class="l">{label}</p></div>',
                 unsafe_allow_html=True)


def kpi_text(col, text, label, color="#E8ECFF", delay=0.0):
    col.markdown(f'<div class="kpi" style="animation-delay:{delay}s"><p class="v" style="color:{color}">{text}</p>'
                 f'<p class="l">{label}</p></div>', unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def test_scores():
    """Probabilities of the saved model on the untouched Tunisian test set (for the Performance tab)."""
    te = pd.read_csv(ROOT / "data" / "processed" / "test.csv", keep_default_na=False)
    return te, model.predict_proba(te["clean_text"]), list(model.classes_)


# ------------------------------------------------------------------ header
st.markdown(
    f'<div class="hero"><div class="row"><span class="logo">{logo(64)}</span><h1>{APP_NAME}</h1></div>'
    "<p>La voix des clients télécom : savoir en un instant si un client est satisfait ou mécontent, "
    "en français, arabe, darija ou anglais, et agir au bon moment.</p>"
    '<div class="chips"><span class="chip">Ooredoo · Orange · Tunisie Telecom</span>'
    '<span class="chip">Entraîné sur 80 000 avis</span><span class="chip">Testé sur 3 862 avis tunisiens jamais vus</span></div></div>',
    unsafe_allow_html=True,
)

tab_one, tab_file, tab_perf = st.tabs(["Analyser un avis", "Analyser un fichier d’avis", "Performance du modèle"])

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
            s = res["sentiment"]
            label, bg = VERDICT[s]
            color = COLORS[s]
            conf_txt = ("Le modèle hésite : l’avis n’est ni clairement positif ni clairement négatif" if s == "Mitigé"
                        else f'Confiance : {res["confiance"]:.0%}')
            st.markdown(
                f'<div class="verdict" style="background:{bg}">'
                f'<div class="badge" style="background:{color}">{icon(s, 32, "#0B1030")}</div><div>'
                f'<p class="lab" style="color:{color}">{label}</p><p class="conf">{conf_txt}</p></div></div>',
                unsafe_allow_html=True)

            p_pos = float(res["p_Positif"])
            st.markdown(
                '<div class="glass"><h4>Où se situe cet avis ?</h4>'
                f'<div class="meter" style="--p:{p_pos * 100:.1f}%"><div class="dot"></div></div>'
                '<div class="meter-lab"><span>Très mécontent</span><span>Hésitant</span><span>Très satisfait</span></div></div>',
                unsafe_allow_html=True)

            rows = ""
            for lab in ["Positif", "Négatif"]:
                p = float(res[f"p_{lab}"])
                rows += (f'<div class="prow"><span class="pl"><span style="color:{COLORS[lab]};display:inline-flex">'
                         f'{icon(lab, 16, width=2.4)}</span>{lab}</span><div class="ptrack"><div class="pfill" '
                         f'style="width:{max(p * 100, 1.5):.1f}%;background:{COLORS[lab]}"></div></div>'
                         f'<span class="pv">{p:.0%}</span></div>')
            st.markdown(f'<div class="glass"><h4>Probabilité de chaque sentiment</h4>{rows}</div>', unsafe_allow_html=True)

            # words that tipped the balance (blue = pushes towards satisfied, pink = towards unhappy)
            try:
                _, contribs, *_ = word_contributions(model, text, "Positif")
                contribs = contribs[:40]
                m = max((abs(v) for _, v in contribs), default=1) or 1
                chips = ""
                for k, (w, v) in enumerate(contribs):
                    c = "77,163,255" if v >= 0 else "255,92,138"
                    a = 0.18 + 0.7 * min(abs(v) / m, 1)
                    chips += f'<span class="w" style="background:rgba({c},{a:.2f});animation-delay:{k * 0.04:.2f}s">{w}</span>'
                st.markdown('<div class="glass"><h4>Les mots qui ont fait pencher la balance</h4>'
                            f'<div class="words">{chips}</div>'
                            '<p class="legend"><span style="color:#4DA3FF">■</span> pousse vers « satisfait » &nbsp; '
                            '<span style="color:#FF5C8A">■</span> pousse vers « mécontent » &nbsp; · plus la couleur est vive, '
                            'plus le mot compte.</p></div>', unsafe_allow_html=True)
            except Exception:
                pass

            act_t, act_b = ACTIONS[s]
            lang = LANG_NAMES.get(res["langue"], res["langue"])
            n_words = len(pp.clean_text(text).split())
            st.markdown(
                f'<div class="glass"><h4>Que faire de cet avis ?</h4><div class="action" style="border-color:{color}">'
                f'<b>{act_t}.</b> {act_b}</div>'
                f'<p class="legend">Langue détectée : {lang} · {n_words} mot{"s" if n_words > 1 else ""} analysé{"s" if n_words > 1 else ""} · '
                f'seuil « mitigé » : confiance sous {MITIGE_THRESHOLD:.0%}</p></div>', unsafe_allow_html=True)

# ------------------------------------------------------------------ file
with tab_file:
    st.write("Importez un fichier CSV d’avis (commentaires Facebook, e-mails, enquêtes…) : "
             "chaque avis est classé, les tendances apparaissent et les clients mécontents sont listés en premier.")
    up = st.file_uploader("Fichier CSV", type="csv", label_visibility="collapsed")
    use_demo = up is None and st.toggle("Utiliser un fichier d’exemple (450 avis)", value=True)
    df = pd.read_csv(up) if up is not None else (pd.read_csv(DEMO_FILE) if use_demo else None)

    if df is not None:
        text_cols = [c for c in df.columns if df[c].dtype == object]
        guess_text = next((c for c in text_cols if c.lower() in {"avis", "text", "texte", "commentaire", "review"}),
                          text_cols[0] if text_cols else None)
        guess_group = next((c for c in df.columns if c.lower() in {"operateur", "opérateur", "operator"}), None)
        guess_date = next((c for c in df.columns if c.lower() in {"date", "created_at", "jour"}), None)
        with st.expander("Colonnes du fichier"):
            c1, c2 = st.columns(2)
            text_col = c1.selectbox("Colonne des avis", text_cols, index=text_cols.index(guess_text) if guess_text else 0)
            group_opts = ["(aucune)"] + [c for c in df.columns if c != text_col]
            group_col = c2.selectbox("Regrouper par", group_opts, index=group_opts.index(guess_group) if guess_group in group_opts else 0)

        with st.spinner("Analyse en cours…"):
            res = pd.concat([df.reset_index(drop=True), predict(model, df[text_col]).reset_index(drop=True)], axis=1)
        res = res[res["sentiment"] != "Vide"].copy()
        share = res["sentiment"].value_counts(normalize=True)

        k = st.columns(4)
        kpi_tile(k[0], len(res), "avis analysés", kind="int")
        kpi_tile(k[1], share.get("Négatif", 0) * 100, "mécontents", COLORS["Négatif"], delay=.1)
        kpi_tile(k[2], share.get("Mitigé", 0) * 100, "mitigés", COLORS["Mitigé"], delay=.2)
        kpi_tile(k[3], share.get("Positif", 0) * 100, "satisfaits", COLORS["Positif"], delay=.3)

        # --- donut + by group
        st.markdown("### Vue d’ensemble")
        left, right = st.columns([1, 1.5])
        counts = res["sentiment"].value_counts().reindex(LABELS).fillna(0).rename_axis("sentiment").reset_index(name="avis")
        donut = (alt.Chart(counts).mark_arc(innerRadius=62, outerRadius=105, stroke="#080B1A", strokeWidth=3)
                 .encode(theta="avis:Q", color=alt.Color("sentiment:N", scale=alt.Scale(domain=LABELS, range=[COLORS[l] for l in LABELS]), legend=None),
                         tooltip=["sentiment:N", "avis:Q"]))
        left.altair_chart(dark(donut, 250), width="stretch")
        if group_col != "(aucune)":
            agg = res.groupby([group_col, "sentiment"]).size().reset_index(name="avis")
            agg["part"] = agg["avis"] / agg.groupby(group_col)["avis"].transform("sum")
            agg["ordre"] = agg["sentiment"].map({l: i for i, l in enumerate(LABELS)})
            bars = (alt.Chart(agg).mark_bar(height=30, stroke="#080B1A", strokeWidth=2, cornerRadius=4)
                    .encode(x=alt.X("part:Q", stack="normalize", axis=alt.Axis(format="%", grid=False), title=None),
                            y=alt.Y(f"{group_col}:N", title=None),
                            color=alt.Color("sentiment:N", scale=alt.Scale(domain=LABELS, range=[COLORS[l] for l in LABELS]), legend=alt.Legend(title=None)),
                            order=alt.Order("ordre:Q"),
                            tooltip=[alt.Tooltip(f"{group_col}:N"), "sentiment:N", "avis:Q", alt.Tooltip("part:Q", format=".0%")]))
            right.altair_chart(dark(bars, 56 * agg[group_col].nunique() + 70), width="stretch")
        else:
            right.info("Choisissez une colonne « Regrouper par » (ex. l’opérateur) pour comparer les groupes.")

        # --- trend curve
        if guess_date:
            res["_date"] = pd.to_datetime(res[guess_date], errors="coerce")
            dated = res.dropna(subset=["_date"]).copy()
            if len(dated) >= 30:
                span_years = (dated["_date"].max() - dated["_date"].min()).days / 365
                dated["période"] = dated["_date"].dt.to_period("Y" if span_years > 3 else "M").dt.to_timestamp()
                keys = ["période"] + ([group_col] if group_col != "(aucune)" else [])
                tr = dated.groupby(keys).agg(avis=("sentiment", "size"), neg=("sentiment", lambda s: (s == "Négatif").mean() * 100)).reset_index()
                tr = tr[tr["avis"] >= 5]
                if len(tr) >= 3:
                    st.markdown("### Évolution des clients mécontents")
                    st.markdown('<p class="note">Part d’avis négatifs dans le temps (périodes avec au moins 5 avis). '
                                'Une courbe qui monte est un signal d’alerte.</p>', unsafe_allow_html=True)
                    enc = dict(x=alt.X("période:T", title=None, axis=alt.Axis(format="%Y", tickCount="year") if span_years > 3 else alt.Axis(format="%b %Y")),
                               y=alt.Y("neg:Q", title="% d’avis négatifs", scale=alt.Scale(domain=[0, 100])),
                               tooltip=[alt.Tooltip("période:T"), alt.Tooltip("neg:Q", format=".0f", title="% négatifs"), "avis:Q"])
                    if group_col != "(aucune)":
                        line = alt.Chart(tr).mark_line(point=alt.OverlayMarkDef(size=60), strokeWidth=3, interpolate="monotone").encode(
                            color=alt.Color(f"{group_col}:N", scale=alt.Scale(range=["#4DA3FF", "#A78BFA", "#FF5C8A", "#2DD4BF"]),
                                            legend=alt.Legend(title=None)), **enc)
                    else:
                        area = alt.Chart(tr).mark_area(opacity=.25, color="#A78BFA", interpolate="monotone").encode(**enc)
                        line = area + alt.Chart(tr).mark_line(point=alt.OverlayMarkDef(size=60), strokeWidth=3, color="#A78BFA",
                                                              interpolate="monotone").encode(**enc)
                    st.altair_chart(dark(line, 300), width="stretch")

        # --- most frequent words in unhappy reviews
        neg_words = pd.Series([w for t in res.loc[res["sentiment"] == "Négatif", text_col].astype(str)
                               for w in pp.clean_text(t).split() if len(w) >= 3 and w not in STOPWORDS])
        if len(neg_words) >= 20:
            st.markdown("### De quoi se plaignent les clients ?")
            top = neg_words.value_counts().head(12).rename_axis("mot").reset_index(name="occurrences")
            wbars = (alt.Chart(top).mark_bar(cornerRadiusEnd=5, color="#FF5C8A")
                     .encode(x=alt.X("occurrences:Q", title="apparitions dans les avis négatifs"),
                             y=alt.Y("mot:N", sort="-x", title=None), tooltip=["mot:N", "occurrences:Q"]))
            st.altair_chart(dark(wbars, 330), width="stretch")

        # --- priority list
        st.markdown("### Clients mécontents à recontacter en priorité")
        shown = [c for c in [group_col if group_col != "(aucune)" else None, text_col] if c]
        neg = res[res["sentiment"] == "Négatif"].sort_values("confiance", ascending=False)[shown + ["confiance"]].copy()
        neg["confiance"] = neg["confiance"] * 100
        st.dataframe(neg.head(50), width="stretch", hide_index=True,
                     column_config={c: c.capitalize().replace("Operateur", "Opérateur") for c in shown} | {
                         "confiance": st.column_config.ProgressColumn("certitude", format="%.0f%%", min_value=0, max_value=100)})
        st.download_button("Télécharger les résultats (CSV)",
                           res.drop(columns=["langue", "_date"], errors="ignore").to_csv(index=False).encode("utf-8-sig"),
                           file_name="avis_analyses.csv", mime="text/csv")

# ------------------------------------------------------------------ performance
with tab_perf:
    st.write("Le modèle a été évalué sur **3 862 avis tunisiens qu’il n’a jamais vus** pendant son entraînement. "
             "Voici ce qu’il vaut, honnêtement.")
    te, proba, classes = test_scores()
    y = te["label"].to_numpy()
    i_pos = classes.index("Positif")
    p_pos = proba[:, i_pos]
    pred = np.array(classes)[proba.argmax(axis=1)]
    conf = proba.max(axis=1)
    acc = float((pred == y).mean())
    f1s = {c: 2 * ((pred == c) & (y == c)).sum() / (((pred == c).sum() + (y == c).sum()) or 1) for c in classes}
    auc = roc_auc_score(y == "Positif", p_pos)

    k = st.columns(4)
    kpi_text(k[0], f"{acc:.1%}".replace(".", ","), "d’avis bien classés", "#4DA3FF")
    kpi_text(k[1], f"{np.mean(list(f1s.values())):.2f}".replace(".", ","), "F1 macro (hasard : 0,50)", "#A78BFA", .1)
    kpi_text(k[2], f"{auc:.3f}".replace(".", ","), "AUC (1 = parfait)", "#6CB4FF", .2)
    kpi_text(k[3], f"{(pred != y).sum():,}".replace(",", " "), f"erreurs sur {len(te):,}".replace(",", " "), "#FF5C8A", .3)

    st.markdown("### La fiabilité selon la confiance du modèle")
    st.markdown('<p class="note">Plus on demande de certitude, plus le modèle est fiable… mais moins d’avis sont tranchés. '
                'Le trait blanc marque le seuil utilisé par l’application pour dire « mitigé ».</p>', unsafe_allow_html=True)
    ts = np.linspace(0.5, 0.97, 48)
    curve = pd.DataFrame({"seuil": ts,
                          "Fiabilité quand le modèle tranche": [(pred[conf >= t] == y[conf >= t]).mean() * 100 for t in ts],
                          "Part d’avis tranchés": [(conf >= t).mean() * 100 for t in ts]}).melt("seuil", var_name="courbe", value_name="pct")
    base = alt.Chart(curve)
    lines = base.mark_line(strokeWidth=4, interpolate="linear", clip=True).encode(
        x=alt.X("seuil:Q", title="confiance exigée du modèle", axis=alt.Axis(format="%", tickCount=8), scale=alt.Scale(domain=[0.5, 0.97])),
        y=alt.Y("pct:Q", title="%", axis=alt.Axis(values=[40, 50, 60, 70, 80, 90, 100]), scale=alt.Scale(domain=[38, 103])),
        color=alt.Color("courbe:N", scale=alt.Scale(domain=["Fiabilité quand le modèle tranche", "Part d’avis tranchés"],
                                                    range=["#22D3EE", "#C084FC"]),
                        legend=alt.Legend(title=None, columns=1, labelLimit=500, symbolType="stroke", symbolStrokeWidth=4)),
        tooltip=["courbe:N", alt.Tooltip("seuil:Q", format=".0%"), alt.Tooltip("pct:Q", format=".1f")])
    rule = alt.Chart(pd.DataFrame({"x": [MITIGE_THRESHOLD]})).mark_rule(color="#fff", strokeDash=[5, 4], opacity=.7).encode(x="x:Q")
    st.altair_chart(dark(lines + rule, 330), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Courbe ROC")
        st.markdown('<p class="note">Plus la courbe monte vers le coin haut-gauche, mieux le modèle sépare satisfaits et mécontents.</p>',
                    unsafe_allow_html=True)
        fpr, tpr, _ = roc_curve(y == "Positif", p_pos)
        grid = np.linspace(0, 1, 101)                      # 101 points: a clean, readable curve
        roc = pd.DataFrame({"x": grid, "y": np.interp(grid, fpr, tpr)})
        axx = alt.X("x:Q", title="Avis mécontents pris à tort pour satisfaits", axis=alt.Axis(format="%", tickCount=5), scale=alt.Scale(domain=[0, 1]))
        axy = alt.Y("y:Q", title="Avis satisfaits bien reconnus", axis=alt.Axis(format="%", tickCount=5), scale=alt.Scale(domain=[0, 1]))
        area = alt.Chart(roc).mark_area(color="#22D3EE", opacity=.16, interpolate="linear", clip=True).encode(x=axx, y=axy)
        curve_roc = alt.Chart(roc).mark_line(color="#22D3EE", strokeWidth=4.5, interpolate="linear", clip=True).encode(
            x=axx, y=axy, tooltip=[alt.Tooltip("x:Q", format=".0%", title="faux positifs"), alt.Tooltip("y:Q", format=".0%", title="vrais positifs")])
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(color="#FFFFFF", strokeDash=[6, 6], strokeWidth=2, opacity=.55).encode(x="x:Q", y="y:Q")
        diag_lab = alt.Chart(pd.DataFrame({"x": [0.62], "y": [0.5], "t": ["Hasard (AUC 0,5)"]})).mark_text(
            color="#FFFFFF", opacity=.75, fontSize=13, angle=315).encode(x="x:Q", y="y:Q", text="t:N")
        pt = pd.DataFrame({"x": [float(((pred == "Positif") & (y == "Négatif")).sum() / (y == "Négatif").sum())],
                           "y": [float(((pred == "Positif") & (y == "Positif")).sum() / (y == "Positif").sum())]})
        point = alt.Chart(pt).mark_point(size=260, filled=True, color="#FF5C8A", stroke="#FFFFFF", strokeWidth=2.5).encode(x="x:Q", y="y:Q")
        point_lab = alt.Chart(pt.assign(t="Notre modèle")).mark_text(color="#FF8FB0", fontSize=13, fontWeight="bold", dx=62, dy=14).encode(
            x="x:Q", y="y:Q", text="t:N")
        auc_lab = alt.Chart(pd.DataFrame({"x": [0.97], "y": [0.12], "t": [f"AUC = {auc:.3f}".replace(".", ",")]})).mark_text(
            color="#22D3EE", fontSize=24, fontWeight="bold", align="right").encode(x="x:Q", y="y:Q", text="t:N")
        st.altair_chart(dark(area + diag + diag_lab + curve_roc + point + point_lab + auc_lab, 320), width="stretch")
        st.caption("Cyan : notre modèle. Pointillés blancs : le hasard. Le point rose est ce que le modèle fait à confiance 50 %.")
    with c2:
        st.markdown("### Matrice de confusion")
        st.markdown('<p class="note">Ce que le modèle a répondu (colonnes) selon la vraie étiquette (lignes).</p>', unsafe_allow_html=True)
        cm = pd.crosstab(pd.Series(y, name="vrai"), pd.Series(pred, name="prédit")).reindex(index=["Négatif", "Positif"], columns=["Négatif", "Positif"]).fillna(0)
        cmd = cm.reset_index().melt("vrai", var_name="prédit", value_name="avis")
        cmd["part"] = cmd["avis"] / cmd.groupby("vrai")["avis"].transform("sum")
        heat = alt.Chart(cmd).mark_rect(cornerRadius=8, stroke="#080B1A", strokeWidth=3).encode(
            x=alt.X("prédit:N", title="réponse du modèle", axis=alt.Axis(labelAngle=0)), y=alt.Y("vrai:N", title="vraie étiquette"),
            color=alt.Color("part:Q", scale=alt.Scale(range=["#141A33", "#4DA3FF"], domain=[0, 1]), legend=None),
            tooltip=["vrai:N", "prédit:N", "avis:Q", alt.Tooltip("part:Q", format=".0%")])
        txt = alt.Chart(cmd).mark_text(fontSize=18, fontWeight="bold", color="#fff").encode(
            x="prédit:N", y="vrai:N", text=alt.Text("part:Q", format=".0%"))
        st.altair_chart(dark(heat + txt, 300), width="stretch")
        st.caption("Les erreurs sont symétriques : le modèle ne favorise aucune classe.")

    st.markdown("### Fiabilité par langue")
    lang = te.assign(ok=(pred == y), langue=te["language"].replace(LANG_NAMES)).groupby("langue").agg(avis=("ok", "size"), accuracy=("ok", "mean")).reset_index()
    lbars = (alt.Chart(lang).mark_bar(cornerRadiusEnd=6, height=26).encode(
        x=alt.X("accuracy:Q", title="avis bien classés", axis=alt.Axis(format="%", tickCount=5), scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("langue:N", sort="-x", title=None),
        color=alt.Color("accuracy:Q", scale=alt.Scale(range=["#8B5CF6", "#4DA3FF"], domain=[0.7, 0.95]), legend=None),
        tooltip=["langue:N", "avis:Q", alt.Tooltip("accuracy:Q", format=".1%")]))
    st.altair_chart(dark(lbars, 260), width="stretch")
    st.caption("Un seul modèle pour toutes les langues, sans traduction. Les étoiles des clients contredisent parfois leur texte : "
               "une partie des erreurs mesurées sont donc des erreurs d’étiquette, et le vrai score est probablement un peu meilleur.")
