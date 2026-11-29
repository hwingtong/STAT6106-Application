# ============================================================
#  UFC Bayesian Pipeline Dashboard
#  Pre-fight Model 2 (JAGS hierarchical)
#  + In-fight Model 2 (hierarchical association)
#  -> Final combined win probability
#
#  Install: pip install streamlit numpy pandas
#  Run:     streamlit run app.py
# ============================================================

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="UFC Bayesian Pipeline — Model 2",
    page_icon="🥊",
    layout="wide",
)

st.title("🥊 UFC Bayesian Pipeline — Hierarchical Models")
st.markdown(
    """
    **Continuous pipeline:**  
    Pre-fight **Model 2** prior → in-fight **Model 2** tactical update → **Final Red-win probability**

    All **9 pre-fight** and **6 in-fight** predictors are included.
    """
)

# ------------------------------------------------------------
# 0. Helper
# ------------------------------------------------------------
def sigmoid(x: float) -> float:
    x = float(np.clip(x, -500, 500))
    return 1.0 / (1.0 + np.exp(-x))


def log_or(odds_ratio: float) -> float:
    """Convert an odds ratio to log-odds coefficient."""
    return float(np.log(odds_ratio))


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

# 9 pre-fight predictors (no market term, as in the final report)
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

# 6 in-fight predictors in your original app.py
IN_NAMES = [
    "head_ratio_diff",
    "body_ratio_diff",
    "clinch_ratio_diff",
    "td_success_diff",
    "ctrl_time_diff",
    "sig_acc_diff",
]

# ------------------------------------------------------------
# Model 2 defaults: PRE-FIGHT
# Source:
#  - Slide 25 explicitly reports M2 Age = -0.476, win-rate = 0.020
#  - Report Table 4 gives the exact M1 beta ladder
#  - Slide 25 says Reach / Streak / Grappling "hold firm", so those
#    are provisionally kept at their Table 4 values.
# TODO: replace with archived no-X10 M2 posterior means if available.
# ------------------------------------------------------------
PRE_BETA_DEFAULTS = {
    "Age_Diff": -0.476,                         # M2, slide 25
    "Reach_Diff": 0.0906,                       # provisional from Table 4
    "Southpaw_Adv_Diff": 0.0425,                # provisional from Table 4
    "pre_win_rate_diff": 0.020,                 # M2, slide 25
    "pre_streak_diff": 0.1727,                  # provisional from Table 4
    "pre_layoff_days_diff": -0.0046,            # provisional from Table 4
    "pre_sig_landed_pm_diff": -0.0280,          # provisional from Table 4
    "pre_td_avg_diff": 0.1327,                  # provisional from Table 4
    "pre_grappling_to_striking_diff": -0.0830,  # provisional from Table 4
}

BETA0_DEFAULT = 0.321  # baseline from slide 25 / report

# Pre-fight hierarchical SDs (report Table 7)
PRE_DIV_SD = 0.0431
PRE_FIGHTER_SD = 0.6218

# ------------------------------------------------------------
# Model 2 defaults: IN-FIGHT
# Source: report Table 14, Hierarchical odds ratios per 2-SD contrast.
# Inputs are therefore on the X* = X / (2*SD) scale.
# ------------------------------------------------------------
IN_OR_2SD_M2 = {
    "head_ratio_diff": 2.36,
    "body_ratio_diff": 0.86,
    "clinch_ratio_diff": 0.94,
    "td_success_diff": 1.97,
    "ctrl_time_diff": 2.67,
    "sig_acc_diff": 11.09,
}

IN_GAMMA_DEFAULTS = {k: log_or(v) for k, v in IN_OR_2SD_M2.items()}

# In-fight hierarchical division SD (report Section 4.2)
IN_DIV_SD = 0.191

# ------------------------------------------------------------
# 1. Sidebar: editable posterior quantities
# ------------------------------------------------------------
with st.sidebar:
    st.header("Model 2 inputs")
    st.caption("Defaults come from the report / slides. Edit to use your archived draws.")

    beta0 = st.number_input(
        "Pre-fight intercept β₀",
        value=BETA0_DEFAULT,
        step=0.001,
        format="%.3f",
        key="beta0",
    )

    with st.expander("Pre-fight β · Model 2"):
        pre_beta = {}
        for name in PRE_NAMES:
            pre_beta[name] = st.number_input(
                name,
                value=PRE_BETA_DEFAULTS[name],
                step=0.001,
                format="%.3f",
                key=f"pre_beta_{name}",
            )
        st.caption(
            "Age (-0.476) and Win-rate (0.020) are explicit M2 values from slide 25. "
            "Other seven terms are provisional Table 4 values."
        )

    with st.expander("In-fight γ · Model 2 = log(OR per 2 SD)"):
        gamma = {}
        for name in IN_NAMES:
            gamma[name] = st.number_input(
                f"{name}  [OR = {IN_OR_2SD_M2[name]:.2f}]",
                value=IN_GAMMA_DEFAULTS[name],
                step=0.001,
                format="%.3f",
                key=f"gamma_{name}",
            )

    with st.expander("Division baselines"):
        st.caption(
            f"Pre-fight σ_div = {PRE_DIV_SD:.4f}; "
            f"fighter contrast σ = {PRE_FIGHTER_SD:.4f}. "
            f"In-fight σ_div = {IN_DIV_SD:.3f}."
        )
        u_div_pre = {}
        u_div_in = {}
        for d in DIVISIONS:
            u_div_pre[d] = st.number_input(
                f"Pre u_div: {d}",
                value=0.0,
                step=0.001,
                format="%.3f",
                key=f"udiv_pre_{d}",
            )
            u_div_in[d] = st.number_input(
                f"In-fight u_div: {d}",
                value=0.0,
                step=0.001,
                format="%.3f",
                key=f"udiv_in_{d}",
            )

    st.warning(
        "Pre-fight M2: only Age and Win-rate are explicitly reported in text. "
        "The other seven β values are provisional M1 values — replace them if you "
        "have the archived hierarchical JAGS draws."
    )

# ------------------------------------------------------------
# 2. Tabs
# ------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(
    ["① Case 1 · Pre-fight M2", "② Case 2 · In-fight M2", "③ Model data & comparison"]
)

# ============================================================
# TAB 1: PRE-FIGHT MODEL 2
# ============================================================
with tab1:
    st.header("Step 1 — Pre-fight Model 2 (Hierarchical)")
    st.write(
        "All **9 pre-fight predictors** are entered on the standardised (1-SD) scale. "
        "Division and fighter latent contrast are the hierarchical additions."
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
            help="Raw encoding: +2 red southpaw vs orthodox, 0 same, -2 reverse.",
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
            "Sig. strikes landed/min diff (z)", -3.0, 3.0, 0.0, 0.01,
            format="%.2f", key="pre_sig",
        )
        pre_values["pre_td_avg_diff"] = st.slider(
            "Takedowns/min diff (z)", -3.0, 3.0, 0.0, 0.01,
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
            help=f"Posterior SD of this contrast is about {PRE_FIGHTER_SD:.3f}.",
        )

    fixed_part = sum(pre_beta[k] * pre_values[k] for k in PRE_NAMES)
    eta_pre = beta0 + fixed_part + u_div_pre[division] + u_rb

    # Store eta for Case 2
    st.session_state["eta_pre"] = float(eta_pre)
    st.session_state["division"] = division
    st.session_state["u_rb"] = float(u_rb)

    st.markdown("---")
    st.subheader("Pre-fight output")

    c1, c2, c3 = st.columns(3)
    c1.metric("Fixed-effect part", f"{fixed_part:+.3f}")
    c2.metric("Random effects", f"{u_div_pre[division] + u_rb:+.3f}")
    c3.metric("η_pre", f"{eta_pre:+.3f}")

    st.progress(float(sigmoid(eta_pre)))
    st.success(f"**Pre-fight P(red win) = {sigmoid(eta_pre):.1%}**")

    with st.expander("Show η_pre formula"):
        st.code(
            "η_pre = β₀ + Σ(βₖ × xₖ) + u_div[division] + (u_R − u_B)\n"
            f"      = {beta0:+.3f} + {fixed_part:+.3f} "
            f"+ {u_div_pre[division]:+.3f} + {u_rb:+.3f}\n"
            f"      = {eta_pre:+.3f}"
        )

# ============================================================
# TAB 2: IN-FIGHT MODEL 2 + FINAL COMBINATION
# ============================================================
with tab2:
    st.header("Step 2 — In-fight Model 2 (Tactical Association)")
    st.write(
        "Inputs are on the **2-SD scale** used in report Table 14, "
        "where γ = log(OR per 2 SD). "
        "The tactical η is added to the stored pre-fight η."
    )

    division = st.session_state.get("division", DIVISIONS[0])

    st.info(
        f"Using stored η_pre = **{st.session_state.get('eta_pre', 0.0):+.3f}** "
        f"from Case 1 ({division})."
    )

    left2, right2 = st.columns(2)
    in_values = {}

    with left2:
        st.subheader("Target & position")
        in_values["head_ratio_diff"] = st.slider(
            "Head-strike share diff (2-SD units)", -3.0, 3.0, 0.0, 0.01,
            format="%.2f", key="in_head",
        )
        in_values["body_ratio_diff"] = st.slider(
            "Body-strike share diff (2-SD units)", -3.0, 3.0, 0.0, 0.01,
            format="%.2f", key="in_body",
        )
        in_values["clinch_ratio_diff"] = st.slider(
            "Clinch-strike share diff (2-SD units)", -3.0, 3.0, 0.0, 0.01,
            format="%.2f", key="in_clinch",
        )

    with right2:
        st.subheader("Grappling & precision")
        in_values["td_success_diff"] = st.slider(
            "Takedown-success diff (2-SD units)", -3.0, 3.0, 0.0, 0.01,
            format="%.2f", key="in_td",
        )
        in_values["ctrl_time_diff"] = st.slider(
            "Control-time share diff (2-SD units)", -3.0, 3.0, 0.0, 0.01,
            format="%.2f", key="in_ctrl",
        )
        in_values["sig_acc_diff"] = st.slider(
            "Sig-strike accuracy diff (2-SD units)", -3.0, 3.0, 0.0, 0.01,
            format="%.2f", key="in_acc",
        )

    tactical_fixed = sum(gamma[k] * in_values[k] for k in IN_NAMES)
    eta_infight = tactical_fixed + u_div_in[division]

    eta_pre = float(st.session_state.get("eta_pre", 0.0))
    eta_final = eta_pre + eta_infight
    p_final = sigmoid(eta_final)

    st.session_state["eta_tactic"] = float(eta_infight)
    st.session_state["eta_final"] = float(eta_final)
    st.session_state["p_final"] = float(p_final)

    st.markdown("---")
    st.subheader("Final combined prediction")

    breakdown = pd.DataFrame(
        {
            "Component": [
                "η_pre (Case 1 M2)",
                "η_tactic (Case 2 M2)",
                "η_final",
                "Final P(red win)",
            ],
            "Value": [
                f"{eta_pre:+.3f}",
                f"{eta_infight:+.3f}",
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
            "η_tactic = Σ(γₖ × zₖ) + u_div_infight[division]\n"
            f"         = {tactical_fixed:+.3f} + {u_div_in[division]:+.3f}\n"
            f"         = {eta_infight:+.3f}\n\n"
            "η_final  = η_pre + η_tactic\n"
            f"         = {eta_pre:+.3f} + {eta_infight:+.3f}\n"
            f"         = {eta_final:+.3f}\n\n"
            "P(red win) = logistic(η_final)\n"
            f"           = {p_final:.4f}"
        )

    st.caption(
        "Boundary: in-fight variables are realised during the bout. "
        "This combined view is retrospective/illustrative, not a pre-bell forecast."
    )

# ============================================================
# TAB 3: MODEL DATA FROM REPORT
# ============================================================
with tab3:
    st.header("Model 2 data from the report")

    st.subheader("Pre-fight · Model comparison (report Table 5)")
    pre_compare = pd.DataFrame(
        {
            "Metric": [
                "ELPD-LOO (Train ↑)",
                "WAIC (Train ↓)",
                "Test ROC-AUC ↑",
                "Test Brier ↓",
                "Test log-loss ↓",
            ],
            "M1 Fixed": [
                "-3498.0", "6995.8", "0.6992", "0.2218", "0.6340"
            ],
            "M2 Hierarchical": [
                "-3450.1", "6891.4", "0.7000", "0.2212", "0.6324"
            ],
        }
    )
    st.table(pre_compare)

    st.markdown(
        f"""
        **Hierarchical structure (report Table 7):**  
        - Division SD = **{PRE_DIV_SD:.4f}** (95% CI 0.0010–0.1470)  
        - Fighter red-minus-blue contrast SD = **{PRE_FIGHTER_SD:.4f}**  
          (95% CI 0.4967–0.7772)

        **Caveat (report Table 9):** the archived hierarchical JAGS block had
        max R-hat 1.138 and min ESS about 24, so treat its posterior summaries
        as approximate.
        """
    )

    st.subheader("In-fight · Model 2 odds ratios per 2 SD (report Table 14)")
    in_or_table = pd.DataFrame(
        {
            "Predictor": list(IN_OR_2SD_M2.keys()),
            "M2 OR per 2 SD": [f"{v:.2f}" for v in IN_OR_2SD_M2.values()],
            "Gamma = log(OR)": [f"{IN_GAMMA_DEFAULTS[k]:.3f}" for k in IN_NAMES],
        }
    )
    st.table(in_or_table)

    st.subheader("In-fight · Model comparison (report Table 15 / Section 4.2)")
    in_compare = pd.DataFrame(
        {
            "Metric": [
                "WAIC ↓",
                "LOO-IC ↓",
                "LOO ELPD ↑",
                "LOO stacking weight ↑",
                "Holdout AUC ↑",
                "Holdout Brier",
                "Division SD (log-odds)",
            ],
            "M1 Fixed": [
                "4842.79", "4842.81", "-2421.41", "0.071",
                "0.9253", "0.1132", "not modelled"
            ],
            "M2 Hierarchical": [
                "4831.37", "4831.40", "-2415.70", "0.929",
                "0.9254", "0.1133", f"{IN_DIV_SD:.3f} (95% CI 0.067–0.397)"
            ],
        }
    )
    st.table(in_compare)

    st.markdown(
        """
        **Note:** the high in-fight AUC (~0.93) is retrospective association,
        not pre-fight forecasting. Do not compare it directly with the 0.70
        pre-fight AUC.
        """
    )

# ------------------------------------------------------------
# 3. Pipeline equations
# ------------------------------------------------------------
st.markdown("---")
st.subheader("Pipeline equations")
st.latex(
    r"""
    \eta_{\text{pre}} = \beta_0 + \sum_{k=1}^{9}\beta_k x_k
                      + u_{\text{div}} + (u_R-u_B)
    """
)
st.latex(
    r"""
    \eta_{\text{in-fight}} = \sum_{j=1}^{6}\gamma_j z_j
                           + u_{\text{div,in-fight}}
    """
)
st.latex(
    r"""
    \eta_{\text{final}} = \eta_{\text{pre}} + \eta_{\text{in-fight}},
    \qquad
    P(\text{red win}) = \frac{1}{1+e^{-\eta_{\text{final}}}}
    """
)
st.caption(
    "Pre-fight inputs are 1-SD z-scores; in-fight inputs are 2-SD units "
    "to match report Table 14."
)
