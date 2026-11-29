# ============================================================
#  UFC Bayesian Pipeline Dashboard
#  Case 1 (Pre-fight) -> Case 2 (In-fight) -> Final Win Probability
#  Install: pip install streamlit numpy pandas
#  Run:     streamlit run app.py
# ============================================================

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="UFC Bayesian Pipeline",
    page_icon="🥊",
    layout="wide",
)

st.title("🥊 UFC Bayesian Pipeline")
st.markdown(
    """
    **One continuous pipeline:**  
    Pre-fight prior → in-fight tactical update → **Final Red-win probability**

    All **9 pre-fight predictors** and **6 in-fight predictors** are included.
    """
)

# ------------------------------------------------------------
# 0. Helper
# ------------------------------------------------------------
def sigmoid(x: float) -> float:
    """Numerically stable logistic transform."""
    x = float(np.clip(x, -500, 500))
    return 1.0 / (1.0 + np.exp(-x))


DIVISIONS = [
    "Flyweight",
    "Bantamweight",
    "Featherweight",
    "Lightweight",
    "Welterweight",
    "Middleweight",
    "Light Heavyweight",
    "Heavyweight",
]

# All 9 pre-fight predictors (final slides: model WITHOUT market implied prob)
PRE_NAMES = [
    "Age_Diff",
    "Reach_Diff",
    "Southpaw_Adv_Diff",
    "pre_win_rate_diff",
    "pre_streak_diff",
    "pre_layoff_days_diff",
    "pre_sig_landed_pm_diff",
    "pre_td_avg_diff",
    "pre_grappling_to_striking_diff",
]

# All 6 in-fight predictors from your original app.py
IN_NAMES = [
    "head_ratio_diff",
    "body_ratio_diff",
    "clinch_ratio_diff",
    "td_success_diff",
    "ctrl_time_diff",
    "sig_acc_diff",
]

# Defaults from your app.py / slides.
# TODO: replace the three 0.0 values marked below with your final
#       9-predictor pre-fight posterior means (no market variable).
PRE_DEFAULTS = {
    "Age_Diff": -0.352,
    "Reach_Diff": 0.091,
    "Southpaw_Adv_Diff": 0.043,
    "pre_win_rate_diff": 0.129,
    "pre_streak_diff": 0.173,
    "pre_layoff_days_diff": 0.0,          # TODO: fill your posterior mean
    "pre_sig_landed_pm_diff": 0.0,        # TODO: fill your posterior mean
    "pre_td_avg_diff": 0.133,
    "pre_grappling_to_striking_diff": 0.0,# TODO: fill your posterior mean
}

# From slides: sig-strike accuracy OR ~= 11.09 -> beta = log(11.09)
IN_DEFAULTS = {
    "head_ratio_diff": 0.45,
    "body_ratio_diff": 0.0,               # inconclusive in slides
    "clinch_ratio_diff": 0.0,             # inconclusive in slides
    "td_success_diff": 0.40,
    "ctrl_time_diff": 0.80,
    "sig_acc_diff": float(np.log(11.09)),
}

# ------------------------------------------------------------
# 1. Sidebar: editable posterior coefficients
# ------------------------------------------------------------
with st.sidebar:
    st.header("Posterior coefficients")
    st.caption("Override defaults with your actual posterior means.")

    beta0 = st.number_input(
        "Pre-fight intercept β₀",
        value=0.321,
        step=0.001,
        format="%.3f",
        key="beta0",
    )

    with st.expander("Pre-fight β (9 predictors)"):
        pre_beta = {}
        for name in PRE_NAMES:
            pre_beta[name] = st.number_input(
                name,
                value=PRE_DEFAULTS[name],
                step=0.001,
                format="%.3f",
                key=f"beta_{name}",
            )

    with st.expander("In-fight γ (6 predictors)"):
        gamma = {}
        for name in IN_NAMES:
            gamma[name] = st.number_input(
                name,
                value=IN_DEFAULTS[name],
                step=0.001,
                format="%.3f",
                key=f"gamma_{name}",
            )

    with st.expander("Random effects"):
        st.caption("Division effect is negligible in the slides (σ_div ≈ 0.043), so defaults are 0.")
        u_div_map = {}
        for d in DIVISIONS:
            u_div_map[d] = st.number_input(
                f"u_div: {d}",
                value=0.0,
                step=0.001,
                format="%.3f",
                key=f"udiv_{d}",
            )

    st.warning(
        "Three pre-fight β defaults are still 0.0 placeholders. "
        "Replace them in the sidebar with your final 9-predictor posterior means."
    )

# ------------------------------------------------------------
# 2. Tabs
# ------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(
    ["① Case 1 · Pre-fight", "② Case 2 · In-fight", "③ Model Comparison"]
)

# ============================================================
# TAB 1: PRE-FIGHT  ->  store eta_pre
# ============================================================
with tab1:
    st.header("Step 1 — Pre-fight Prior")
    st.write(
        "Enter all **9 pre-fight predictors** on the standardised (z-score) scale, "
        "then choose the division and the fighter latent-ability contrast."
    )

    left, right = st.columns(2)

    pre_values = {}

    with left:
        st.subheader("Physical")
        pre_values["Age_Diff"] = st.slider(
            "Age difference (z)", -3.0, 3.0, 0.0, 0.01,
            format="%.2f", key="pre_age",
        )
        pre_values["Reach_Diff"] = st.slider(
            "Reach difference (z)", -3.0, 3.0, 0.0, 0.01,
            format="%.2f", key="pre_reach",
        )
        pre_values["Southpaw_Adv_Diff"] = st.slider(
            "Southpaw advantage (z)", -3.0, 3.0, 0.0, 0.01,
            format="%.2f", key="pre_southpaw",
            help="Raw encoding: +2 = red southpaw vs orthodox, 0 = same, -2 = reverse.",
        )

        st.subheader("Form")
        pre_values["pre_win_rate_diff"] = st.slider(
            "Pre-fight win-rate diff (z)", -3.0, 3.0, 0.0, 0.01,
            format="%.2f", key="pre_winrate",
        )
        pre_values["pre_streak_diff"] = st.slider(
            "Win/loss streak diff (z)", -3.0, 3.0, 0.0, 0.01,
            format="%.2f", key="pre_streak",
        )
        pre_values["pre_layoff_days_diff"] = st.slider(
            "Layoff days diff (z)", -3.0, 3.0, 0.0, 0.01,
            format="%.2f", key="pre_layoff",
        )

    with right:
        st.subheader("Style")
        pre_values["pre_sig_landed_pm_diff"] = st.slider(
            "Sig. strikes landed / min diff (z)", -3.0, 3.0, 0.0, 0.01,
            format="%.2f", key="pre_sig",
        )
        pre_values["pre_td_avg_diff"] = st.slider(
            "Takedowns / min diff (z)", -3.0, 3.0, 0.0, 0.01,
            format="%.2f", key="pre_td",
        )
        pre_values["pre_grappling_to_striking_diff"] = st.slider(
            "Grappling-to-striking ratio diff (z)", -3.0, 3.0, 0.0, 0.01,
            format="%.2f", key="pre_grappling",
        )

        st.subheader("Hierarchical context")
        division = st.selectbox("Division", DIVISIONS, key="division_select")
        u_rb = st.slider(
            "Fighter latent contrast (u_R − u_B)",
            min_value=-2.0,
            max_value=2.0,
            value=0.0,
            step=0.05,
            format="%.2f",
            key="u_rb",
        )

    fixed_part = sum(pre_beta[k] * pre_values[k] for k in PRE_NAMES)
    eta_pre = beta0 + fixed_part + u_div_map[division] + u_rb

    # Store eta for Case 2
    st.session_state["eta_pre"] = float(eta_pre)
    st.session_state["division"] = division
    st.session_state["u_rb"] = float(u_rb)

    st.markdown("---")
    st.subheader("Pre-fight output")

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Fixed-effect part", f"{fixed_part:+.3f}")
    col_b.metric("Random effects", f"{u_div_map[division] + u_rb:+.3f}")
    col_c.metric("η_pre", f"{eta_pre:+.3f}")

    st.progress(float(sigmoid(eta_pre)))
    st.success(f"**Pre-fight P(red win) = {sigmoid(eta_pre):.1%}**")

    with st.expander("Show η_pre formula"):
        st.code(
            "η_pre = β₀ + Σ(βₖ × xₖ) + u_div[division] + (u_R − u_B)\n"
            f"      = {beta0:+.3f} + {fixed_part:+.3f} "
            f"+ {u_div_map[division]:+.3f} + {u_rb:+.3f}\n"
            f"      = {eta_pre:+.3f}"
        )

# ============================================================
# TAB 2: IN-FIGHT  ->  add eta_pre + eta_tactic
# ============================================================
with tab2:
    st.header("Step 2 — In-fight Tactical Update")
    st.write(
        "Enter all **6 in-fight tactical differentials**. "
        "The tactical η is added to the stored pre-fight η."
    )

    st.info(
        f"Using stored η_pre = **{st.session_state.get('eta_pre', 0.0):+.3f}** "
        f"from Case 1 ({st.session_state.get('division', 'N/A')})."
    )

    left2, right2 = st.columns(2)

    in_values = {}

    with left2:
        st.subheader("Target & position")
        in_values["head_ratio_diff"] = st.slider(
            "Head-strike share diff (z)", -3.0, 3.0, 0.0, 0.01,
            format="%.2f", key="in_head",
        )
        in_values["body_ratio_diff"] = st.slider(
            "Body-strike share diff (z)", -3.0, 3.0, 0.0, 0.01,
            format="%.2f", key="in_body",
        )
        in_values["clinch_ratio_diff"] = st.slider(
            "Clinch-strike share diff (z)", -3.0, 3.0, 0.0, 0.01,
            format="%.2f", key="in_clinch",
        )

    with right2:
        st.subheader("Grappling & precision")
        in_values["td_success_diff"] = st.slider(
            "Takedown success diff (z)", -3.0, 3.0, 0.0, 0.01,
            format="%.2f", key="in_td",
        )
        in_values["ctrl_time_diff"] = st.slider(
            "Control-time share diff (z)", -3.0, 3.0, 0.0, 0.01,
            format="%.2f", key="in_ctrl",
        )
        in_values["sig_acc_diff"] = st.slider(
            "Sig-strike accuracy diff (z)", -3.0, 3.0, 0.0, 0.01,
            format="%.2f", key="in_acc",
        )

    eta_tactic = sum(gamma[k] * in_values[k] for k in IN_NAMES)
    eta_pre = float(st.session_state.get("eta_pre", 0.0))
    eta_final = eta_pre + eta_tactic
    p_final = sigmoid(eta_final)

    st.session_state["eta_tactic"] = float(eta_tactic)
    st.session_state["eta_final"] = float(eta_final)
    st.session_state["p_final"] = float(p_final)

    st.markdown("---")
    st.subheader("Final combined prediction")

    breakdown = pd.DataFrame(
        {
            "Component": [
                "η_pre (Case 1)",
                "η_tactic (Case 2)",
                "η_final",
                "Final P(red win)",
            ],
            "Value": [
                f"{eta_pre:+.3f}",
                f"{eta_tactic:+.3f}",
                f"{eta_final:+.3f}",
                f"{p_final:.1%}",
            ],
        }
    )
    st.table(breakdown)

    st.progress(float(p_final))
    if p_final >= 0.5:
        st.success(f"🔴 **Final Red-corner win probability: {p_final:.1%}**")
    else:
        st.info(f"🔵 **Final Blue-corner win probability: {1 - p_final:.1%}**")

    with st.expander("Show final formula"):
        st.code(
            "η_tactic = Σ(γₖ × zₖ)\n"
            f"         = {eta_tactic:+.3f}\n\n"
            "η_final  = η_pre + η_tactic\n"
            f"         = {eta_pre:+.3f} + {eta_tactic:+.3f}\n"
            f"         = {eta_final:+.3f}\n\n"
            "P(red win) = logistic(η_final)\n"
            f"           = {p_final:.4f}"
        )

    st.caption(
        "Reminder: in-fight variables are realised during the bout. "
        "This combined view is retrospective / illustrative, not a pre-bell forecast."
    )

# ============================================================
# TAB 3: MODEL COMPARISON (from slides)
# ============================================================
with tab3:
    st.header("Model 1 vs Model 2 — Results from the slides")

    st.subheader("Use Case 1 · Pre-fight")
    pre_compare = pd.DataFrame(
        {
            "Metric": [
                "ELPD-LOO (Train ↑)",
                "WAIC (Train ↓)",
                "Test ROC-AUC ↑",
                "Test Accuracy ↑",
                "Test Brier MSE ↓",
                "Test Log-Loss ↓",
            ],
            "Model 1 (Fixed)": ["-3498.0", "6995.8", "0.6992", "63.69%", "0.2218", "0.6340"],
            "Model 2 (Hier.)": ["-3450.1", "6891.4", "0.7000", "64.10%", "0.2212", "0.6324"],
        }
    )
    st.table(pre_compare)

    st.subheader("Use Case 2 · In-fight")
    in_compare = pd.DataFrame(
        {
            "Metric": [
                "WAIC ↓",
                "LOO-IC ↓",
                "LOO ELPD ↑",
                "Stacking weight ↑",
                "Out-of-time AUC ↑",
                "Out-of-time Brier",
            ],
            "Model 1 (Fixed)": ["4842.79", "4842.81", "-2421.41", "0.071", "0.9253", "0.1132"],
            "Model 2 (Hier.)": ["4831.37", "4841.40", "-2415.70", "0.929", "0.9254", "0.1133"],
        }
    )
    st.table(in_compare)

    st.markdown(
        """
        **Interpretation:** Model 2 is slightly preferred in both use cases.  
        In Use Case 1 the gain comes from fighter latent ability (multi-membership),
        while the division variance is negligible (σ_div ≈ 0.043).
        """
    )

# ------------------------------------------------------------
# 3. Pipeline summary at bottom
# ------------------------------------------------------------
st.markdown("---")
st.subheader("Pipeline summary")
st.latex(
    r"""
    \eta_{\text{pre}} = \beta_0 + \sum_{k=1}^{9}\beta_k x_k + u_{\text{div}} + (u_R-u_B)
    """
)
st.latex(
    r"""
    \eta_{\text{final}} = \eta_{\text{pre}} + \sum_{j=1}^{6}\gamma_j z_j
    """
)
st.latex(
    r"""
    P(\text{red win}) = \frac{1}{1+e^{-\eta_{\text{final}}}}
    """
)
st.caption(
    "All 9 pre-fight and all 6 in-fight predictors are included in the pipeline."
)
