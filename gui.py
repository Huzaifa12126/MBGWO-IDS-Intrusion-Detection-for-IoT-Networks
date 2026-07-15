"""
MBGWO-IDS Streamlit Dashboard
Run: streamlit run gui.py
"""
import os
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import streamlit as st

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix,
)

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MBGWO-IDS Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.title("MBGWO-IDS — Intrusion Detection Dashboard")
st.caption("Modified Binary Grey Wolf Optimizer · NF-ToN-IoT-v2")

# ── Session state ─────────────────────────────────────────────────────────────
_KEYS = [
    "df", "feature_cols", "X_train", "X_test", "y_train", "y_test",
    "mbgwo", "y_pred_svm", "y_pred_rf", "svm_metrics", "rf_metrics",
    "rf_model", "selected_features", "log_lines",
]
for _k in _KEYS:
    if _k not in st.session_state:
        st.session_state[_k] = None
if st.session_state.log_lines is None:
    st.session_state.log_lines = []


# ── MBGWO ─────────────────────────────────────────────────────────────────────
class MBGWO:
    def __init__(self, n_wolves=10, max_iter=15, alpha=0.01,
                 random_state=42, progress_cb=None):
        self.n_wolves = n_wolves
        self.max_iter = max_iter
        self.alpha = alpha
        self.random_state = random_state
        self.progress_cb = progress_cb

    @staticmethod
    def _transfer(x):
        return np.abs(np.tanh(x))

    def _fitness(self, mask, X_sub, y_sub, n_features):
        sel = np.where(mask)[0]
        if len(sel) == 0:
            return 1.0
        X_s, _, y_s, _ = train_test_split(
            X_sub[:, sel], y_sub, test_size=0.70,
            stratify=y_sub, random_state=self.random_state,
        )
        Xtr, Xte, ytr, yte = train_test_split(
            X_s, y_s, test_size=0.30,
            stratify=y_s, random_state=self.random_state,
        )
        knn = KNeighborsClassifier(n_neighbors=3)
        knn.fit(Xtr, ytr)
        return (1.0 - knn.score(Xte, yte)) + self.alpha * (len(sel) / n_features)

    def fit(self, X_train, y_train, feature_names):
        rng = np.random.default_rng(self.random_state)
        n_f = X_train.shape[1]
        pos = rng.integers(0, 2, size=(self.n_wolves, n_f)).astype(float)
        cont = pos.copy()

        fit_vals = np.array([
            self._fitness(pos[i].astype(bool), X_train, y_train, n_f)
            for i in range(self.n_wolves)
        ])
        si = np.argsort(fit_vals)
        a_pos, b_pos, d_pos = cont[si[0]].copy(), cont[si[1]].copy(), cont[si[2]].copy()
        a_fit = fit_vals[si[0]]
        curve = []

        for t in range(self.max_iter):
            a = 2.0 * (1.0 - t / self.max_iter)
            for i in range(self.n_wolves):
                new_pos = np.zeros(n_f)
                for leader in (a_pos, b_pos, d_pos):
                    r1, r2 = rng.random(n_f), rng.random(n_f)
                    A = 2 * a * r1 - a
                    C = 2 * r2
                    D = np.abs(C * leader - cont[i])
                    new_pos += leader - A * D
                cont[i] = new_pos / 3.0
                T = self._transfer(cont[i])
                rand = rng.random(n_f)
                pos[i] = np.where(rand < T, 1.0 - pos[i], pos[i])

            fit_vals = np.array([
                self._fitness(pos[i].astype(bool), X_train, y_train, n_f)
                for i in range(self.n_wolves)
            ])
            si = np.argsort(fit_vals)
            if fit_vals[si[0]] < a_fit:
                a_fit = fit_vals[si[0]]
                a_pos = cont[si[0]].copy()
            b_pos, d_pos = cont[si[1]].copy(), cont[si[2]].copy()
            curve.append(a_fit)

            if self.progress_cb:
                self.progress_cb(t + 1, self.max_iter, a_fit, int(pos[si[0]].sum()))

        self.best_mask_ = pos[si[0]].astype(bool)
        self.convergence_curve_ = curve
        self.feature_names_ = np.array(feature_names)
        return self


# ── Metric helper ─────────────────────────────────────────────────────────────
def _metrics(y_true, y_pred):
    return {
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall":    recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1":        f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Configuration")

    st.subheader("Dataset")
    data_path = st.text_input(
        "Path",
        value="./data/NF-ToN-IoT-V2.parquet",
        help="CSV or Parquet path relative to this script",
    )
    sample_n = st.number_input(
        "Sample N", min_value=1_000, max_value=1_000_000,
        value=150_000, step=10_000,
    )

    st.subheader("MBGWO Parameters")
    n_wolves = st.slider("Wolves",      min_value=5,  max_value=50, value=10)
    max_iter = st.slider("Iterations",  min_value=5,  max_value=50, value=15)
    alpha    = st.number_input(
        "Alpha (feature penalty)", min_value=0.0, max_value=1.0,
        value=0.01, step=0.005, format="%.3f",
    )

    st.subheader("Classifiers")
    run_svm = st.checkbox("SVM (RBF kernel)",      value=True)
    run_rf  = st.checkbox("Random Forest (100 trees)", value=True)

    st.divider()
    run_btn   = st.button("Run Pipeline", type="primary", use_container_width=True)
    reset_btn = st.button("Reset",                        use_container_width=True)

    if reset_btn:
        for k in _KEYS:
            st.session_state[k] = None
        st.session_state.log_lines = []
        st.rerun()


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_data, tab_fs, tab_cls, tab_cmp = st.tabs(
    ["Data Overview", "Feature Selection", "Classification", "Comparison"]
)


# ── Pipeline execution ────────────────────────────────────────────────────────
if run_btn:
    log: list[str] = []
    st.session_state.log_lines = log

    overall = st.progress(0, text="Starting …")

    try:
        # ── 1. Load data ──────────────────────────────────────────────────────
        overall.progress(5, "Loading dataset …")
        path = data_path
        if not os.path.exists(path):
            # Try swapping extension
            alt = path.replace(".csv", ".parquet") if path.endswith(".csv") \
                  else path.replace(".parquet", ".csv")
            if os.path.exists(alt):
                path = alt
            else:
                st.error(f"File not found: {data_path}")
                st.stop()

        df_full = pd.read_parquet(path) if path.endswith(".parquet") \
                  else pd.read_csv(path)

        n = min(int(sample_n), len(df_full))
        df = df_full.sample(n=n, random_state=RANDOM_STATE).reset_index(drop=True)
        log.append(f"Loaded {df_full.shape[0]:,} rows → sampled {n:,}")
        del df_full

        # ── 2. Preprocess ─────────────────────────────────────────────────────
        overall.progress(12, "Preprocessing …")
        _drop = ["Attack", "IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "L4_DST_PORT"]
        df.drop(columns=[c for c in _drop if c in df.columns], inplace=True)
        df.dropna(inplace=True)

        feature_cols = [c for c in df.columns if c != "Label"]
        X = df[feature_cols].values.astype(np.float64)
        y = df["Label"].values.astype(int)

        X_sc = MinMaxScaler().fit_transform(X)
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_sc, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE,
        )
        st.session_state.update({
            "df": df, "feature_cols": feature_cols,
            "X_train": X_tr, "X_test": X_te,
            "y_train": y_tr, "y_test": y_te,
        })
        log.append(f"Features: {len(feature_cols)} | Train: {X_tr.shape[0]:,} | Test: {X_te.shape[0]:,}")

        # ── 3. MBGWO ──────────────────────────────────────────────────────────
        overall.progress(20, "Running MBGWO …")
        _prog_bar  = st.progress(0)
        _prog_text = st.empty()

        def _mbgwo_cb(it, max_it, fit, n_sel):
            _prog_bar.progress(int(it / max_it * 100))
            _prog_text.caption(f"MBGWO  iter {it}/{max_it}  "
                               f"fitness={fit:.5f}  selected={n_sel}")
            log.append(f"  Iter {it:2d}/{max_it}  fitness={fit:.5f}  selected={n_sel}")

        t0 = time.time()
        mbgwo = MBGWO(n_wolves=n_wolves, max_iter=max_iter, alpha=alpha,
                      random_state=RANDOM_STATE, progress_cb=_mbgwo_cb)
        mbgwo.fit(X_tr, y_tr, feature_cols)
        _prog_bar.empty(); _prog_text.empty()

        elapsed = time.time() - t0
        sel_feats = np.array(feature_cols)[mbgwo.best_mask_]
        st.session_state.mbgwo = mbgwo
        st.session_state.selected_features = sel_feats
        n_sel = int(mbgwo.best_mask_.sum())
        log.append(f"MBGWO done in {elapsed:.1f}s — {n_sel}/{len(feature_cols)} features")

        X_tr_sel = X_tr[:, mbgwo.best_mask_]
        X_te_sel = X_te[:, mbgwo.best_mask_]

        # ── 4. SVM ────────────────────────────────────────────────────────────
        if run_svm:
            overall.progress(55, "Training SVM — this may take several minutes …")
            t0 = time.time()
            svm = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=RANDOM_STATE)
            svm.fit(X_tr_sel, y_tr)
            y_pred_svm = svm.predict(X_te_sel)
            svm_m = _metrics(y_te, y_pred_svm)
            st.session_state.y_pred_svm = y_pred_svm
            st.session_state.svm_metrics = svm_m
            elapsed = time.time() - t0
            log.append(f"SVM done in {elapsed:.1f}s — acc={svm_m['accuracy']:.4f}")

        # ── 5. Random Forest ──────────────────────────────────────────────────
        if run_rf:
            overall.progress(85, "Training Random Forest …")
            t0 = time.time()
            rf = RandomForestClassifier(
                n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1,
            )
            rf.fit(X_tr_sel, y_tr)
            y_pred_rf = rf.predict(X_te_sel)
            rf_m = _metrics(y_te, y_pred_rf)
            st.session_state.y_pred_rf = y_pred_rf
            st.session_state.rf_metrics = rf_m
            st.session_state.rf_model = rf
            elapsed = time.time() - t0
            log.append(f"RF done in {elapsed:.1f}s — acc={rf_m['accuracy']:.4f}")

        overall.progress(100, "Pipeline complete!")
        st.success("Pipeline complete! Navigate the tabs to explore results.")

    except Exception as exc:
        st.error(f"Pipeline error: {exc}")
        raise


# ── Tab 1: Data Overview ──────────────────────────────────────────────────────
with tab_data:
    df = st.session_state.df
    if df is None:
        st.info("Configure parameters in the sidebar and click **Run Pipeline**.")
    else:
        fc = st.session_state.feature_cols
        lc = df["Label"].value_counts()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows sampled",   f"{len(df):,}")
        c2.metric("Features",       len(fc))
        c3.metric("Benign",         f"{lc.get(0, 0):,}")
        c4.metric("Attack",         f"{lc.get(1, 0):,}  ({lc.get(1,0)/len(df)*100:.1f}%)")

        col_a, col_b = st.columns([1, 1])
        with col_a:
            st.subheader("Label Distribution")
            fig, ax = plt.subplots(figsize=(4, 3))
            sns.countplot(data=df, x="Label",
                          palette=["steelblue", "tomato"], ax=ax)
            ax.set_xlabel("0 = Benign   |   1 = Attack")
            ax.set_ylabel("Count")
            for p in ax.patches:
                ax.annotate(f"{int(p.get_height()):,}",
                            (p.get_x() + p.get_width() / 2, p.get_height()),
                            ha="center", va="bottom", fontsize=9)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        with col_b:
            st.subheader("Feature List")
            st.dataframe(
                pd.DataFrame({"Feature": fc}).reset_index(names="#"),
                height=280, use_container_width=True,
            )

        if st.session_state.log_lines:
            with st.expander("Pipeline log"):
                st.code("\n".join(st.session_state.log_lines))


# ── Tab 2: Feature Selection ──────────────────────────────────────────────────
with tab_fs:
    mbgwo = st.session_state.mbgwo
    if mbgwo is None:
        st.info("Run the pipeline to see feature selection results.")
    else:
        fc   = st.session_state.feature_cols
        sel  = st.session_state.selected_features
        n_sel = int(mbgwo.best_mask_.sum())

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Features",  len(fc))
        c2.metric("Selected",        n_sel)
        c3.metric("Reduction",       f"{(1 - n_sel / len(fc)) * 100:.1f}%")
        c4.metric("Best Fitness",    f"{mbgwo.convergence_curve_[-1]:.5f}")

        col_a, col_b = st.columns([3, 2])
        with col_a:
            st.subheader("Convergence Curve")
            fig, ax = plt.subplots(figsize=(6, 3.5))
            ax.plot(range(1, mbgwo.max_iter + 1), mbgwo.convergence_curve_,
                    marker="o", color="darkgreen", linewidth=2, markersize=5)
            ax.set_xlabel("Iteration")
            ax.set_ylabel("Best Fitness  (lower = better)")
            ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        with col_b:
            st.subheader(f"Selected Features ({n_sel})")
            st.dataframe(
                pd.DataFrame({"Feature": sel}).reset_index(names="#"),
                height=320, use_container_width=True,
            )


# ── Tab 3: Classification ─────────────────────────────────────────────────────
with tab_cls:
    svm_m = st.session_state.svm_metrics
    rf_m  = st.session_state.rf_metrics
    if svm_m is None and rf_m is None:
        st.info("Run the pipeline to see classification results.")
    else:
        y_te       = st.session_state.y_test
        y_pred_svm = st.session_state.y_pred_svm
        y_pred_rf  = st.session_state.y_pred_rf

        # Metrics table
        st.subheader("Metrics")
        _metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score"]
        _metric_keys   = ["accuracy", "precision", "recall", "f1"]
        rows = []
        for name, key in zip(_metric_labels, _metric_keys):
            sv = f"{svm_m[key]:.4f}" if svm_m else "—"
            rv = f"{rf_m[key]:.4f}"  if rf_m  else "—"
            if svm_m and rf_m:
                w = ("SVM" if svm_m[key] > rf_m[key]
                     else "RF" if rf_m[key] > svm_m[key] else "Tie")
            else:
                w = "SVM" if svm_m else "RF"
            rows.append({"Metric": name, "SVM (RBF)": sv, "Random Forest": rv, "Winner": w})
        st.dataframe(
            pd.DataFrame(rows).set_index("Metric"),
            use_container_width=True,
        )

        # Confusion matrices
        col_a, col_b = st.columns(2)
        with col_a:
            if y_pred_svm is not None:
                st.subheader("SVM — Confusion Matrix")
                fig, ax = plt.subplots(figsize=(4, 3.5))
                cm = confusion_matrix(y_te, y_pred_svm)
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                            xticklabels=["Benign", "Attack"],
                            yticklabels=["Benign", "Attack"])
                ax.set_xlabel("Predicted")
                ax.set_ylabel("True")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

        with col_b:
            if y_pred_rf is not None:
                st.subheader("Random Forest — Confusion Matrix")
                fig, ax = plt.subplots(figsize=(4, 3.5))
                cm = confusion_matrix(y_te, y_pred_rf)
                sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", ax=ax,
                            xticklabels=["Benign", "Attack"],
                            yticklabels=["Benign", "Attack"])
                ax.set_xlabel("Predicted")
                ax.set_ylabel("True")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()


# ── Tab 4: Comparison ────────────────────────────────────────────────────────
with tab_cmp:
    svm_m    = st.session_state.svm_metrics
    rf_m     = st.session_state.rf_metrics
    rf_model = st.session_state.rf_model
    sel      = st.session_state.selected_features

    if svm_m is None and rf_m is None:
        st.info("Run the pipeline to see comparison results.")
    else:
        col_a, col_b = st.columns(2)

        with col_a:
            if svm_m and rf_m:
                st.subheader("SVM vs Random Forest")
                keys   = ["accuracy", "precision", "recall", "f1"]
                labels = ["Accuracy", "Precision", "Recall", "F1"]
                svm_vals = [svm_m[k] for k in keys]
                rf_vals  = [rf_m[k]  for k in keys]
                x = np.arange(len(labels))
                w = 0.35
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.bar(x - w / 2, svm_vals, w, label="SVM",    color="steelblue")
                ax.bar(x + w / 2, rf_vals,  w, label="RF",     color="darkorange")
                for i, (sv, rv) in enumerate(zip(svm_vals, rf_vals)):
                    ax.text(i - w / 2, sv + 0.004, f"{sv:.3f}", ha="center", fontsize=8)
                    ax.text(i + w / 2, rv + 0.004, f"{rv:.3f}", ha="center", fontsize=8)
                ax.set_xticks(x)
                ax.set_xticklabels(labels)
                ax.set_ylim(0, 1.12)
                ax.set_ylabel("Score")
                ax.legend()
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

        with col_b:
            if rf_model is not None and sel is not None:
                st.subheader("RF Feature Importances")
                imps = rf_model.feature_importances_
                idx  = np.argsort(imps)
                fig, ax = plt.subplots(figsize=(5, max(3, len(sel) * 0.32)))
                ax.barh(sel[idx], imps[idx], color="steelblue")
                ax.set_xlabel("Mean Decrease in Gini Impurity")
                ax.tick_params(axis="y", labelsize=7)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
