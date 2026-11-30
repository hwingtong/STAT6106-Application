# ============================================================
#  UFC Bayesian Pipeline Dashboard — Model 2 for both use cases
#  Case 1 (pre-fight M2) -> Case 2 (in-fight M2) -> Final probability
#
#  Install: pip install streamlit numpy pandas
#  Run:     streamlit run app.py
#
#  Pre-fight M2 coefficients are exact posterior means extracted from
#  ufc_model2_mcmc_r.rds.  Report/slide metrics are hard-coded so the app
#  can run without R, RDS files, or internet access.
# ============================================================

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="UFC Bayesian Pipeline — Model 2",
    page_icon="🥊",
    layout="wide",
)

st.title("🥊 UFC Bayesian Pipeline — Model 2 Only")
st.markdown(
    """
    **Continuous pipeline:** Pre-fight **Model 2** prior →
    in-fight **Model 2** tactical update → **Final Red-win probability**.

    This app reports **Model 2 (hierarchical) only**. All **9 pre-fight predictors**
    and the **6 in-fight predictors** from your original `app.py` are included in
    the calculation. The report's two additional in-fight tactics are shown in
    the model-data tab.
    """
)

# ------------------------------------------------------------
# 0. Helpers
# ------------------------------------------------------------
def sigmoid(x: float) -> float:
    """Numerically stable logistic transform."""
    x = float(np.clip(x, -500, 500))
    return 1.0 / (1.0 + np.exp(-x))


def log_or(odds_ratio: float) -> float:
    """Odds ratio -> log-odds coefficient."""
    return float(np.log(odds_ratio))


def approx_log_sd(lower_or: float, upper_or: float) -> float:
    """Approximate SD on log-odds scale from a 95% OR interval."""
    return float((np.log(upper_or) - np.log(lower_or)) / (2 * 1.96))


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

# ------------------------------------------------------------
# 1. Exact Use Case 1 / pre-fight Model 2 posterior summaries
#    Source: ufc_model2_mcmc_r.rds (3 chains x 200 retained draws)
#    beta[1] = intercept; beta[2:10] map to predictor_cols in order.
# ------------------------------------------------------------
PRE_M2_ROWS = [
    # name, label, beta_mean, beta_sd, q2.5, median, q97.5, OR, OR_l, OR_u, DeltaP
    ("Age_Diff", "Age difference", -0.475916, 0.042093, -0.559987, -0.474880, -0.397585, 0.62132, 0.57122, 0.67194, -0.11821),
    ("Reach_Diff", "Reach difference", 0.114252, 0.041628, 0.034588, 0.113634, 0.193364, 1.12103, 1.03519, 1.21332, 0.02755),
    ("Southpaw_Adv_Diff", "Southpaw advantage", 0.051847, 0.041509, -0.026963, 0.051660, 0.131527, 1.05321, 0.97340, 1.14057, 0.01258),
    ("pre_win_rate_diff", "Win-rate difference", 0.020234, 0.044147, -0.068740, 0.019988, 0.107138, 1.02044, 0.93357, 1.11309, 0.00492),
    ("pre_streak_diff", "Streak difference", 0.133833, 0.036655, 0.058672, 0.135188, 0.210824, 1.14320, 1.06043, 1.23469, 0.03221),
    ("pre_layoff_days_diff", "Layoff difference", 0.026622, 0.034429, -0.034607, 0.024968, 0.097048, 1.02698, 0.96599, 1.10191, 0.00647),
    ("pre_sig_landed_pm_diff", "Sig. strikes landed/min difference", 0.015764, 0.042750, -0.068012, 0.014737, 0.095062, 1.01589, 0.93425, 1.09973, 0.00384),
    ("pre_td_avg_diff", "Takedown-average difference", 0.175181, 0.048895, 0.084944, 0.173716, 0.274176, 1.19146, 1.08866, 1.31545, 0.04198),
    ("pre_grappling_to_striking_diff", "Grappling/striking difference", -0.094176, 0.047982, -0.192431, -0.092294, -0.003525, 0.91012, 0.82495, 0.99648, -0.02310),
]

PRE_COLUMNS = [
    "name", "label", "beta_mean", "beta_sd", "beta_l95", "beta_median",
    "beta_u95", "OR", "OR_l95", "OR_u95", "DeltaP",
]
PRE_M2 = pd.DataFrame(PRE_M2_ROWS, columns=PRE_COLUMNS)
PRE_NAMES = PRE_M2["name"].tolist()

PRE_BETA0 = 0.305998
PRE_BETA0_SD = 0.037691
PRE_BETA0_CI = (0.238867, 0.382141)

PRE_BETA_DEFAULTS = dict(zip(PRE_M2["name"], PRE_M2["beta_mean"]))

# Exact division posterior means from the same RDS.
# Order in RDS: Bantamweight, Featherweight, Flyweight, Heavyweight,
# Light Heavyweight, Lightweight, Middleweight, Welterweight.
PRE_U_DIV = {
    "Bantamweight": 0.010268,
    "Featherweight": 0.008305,
    "Flyweight": 0.003054,
    "Heavyweight": 0.011966,
    "Light Heavyweight": -0.013567,
    "Lightweight": -0.005918,
    "Middleweight": -0.018869,
    "Welterweight": -0.017052,
}

PRE_SIGMA_DIV = 0.043105
PRE_SIGMA_DIV_CI = (0.001004, 0.146999)
PRE_SIGMA_FIGHTER = 0.621795
PRE_SIGMA_FIGHTER_CI = (0.496665, 0.777225)

# Diagnostics: beta block from RDS; full-block values from report Table 9.
PRE_MAX_RHAT_BETAS = 1.0267       # beta[5] in saved RDS
PRE_MIN_ESS_BETAS = 163.25        # beta[5] in saved RDS
PRE_MAX_RHAT_FULL = 1.1378        # sigma_fighter, report Table 9
PRE_MIN_ESS_FULL = 23.98          # sigma_fighter, saved RDS / report Table 9

# ------------------------------------------------------------
# 2. Use Case 2 / in-fight Model 2 data from report Tables 14-17
#    The report gives ORs per 2-SD contrast, not posterior draws.
# ------------------------------------------------------------
IN_M2_ROWS = [
    # key, report label, OR2SD, lower, upper, step, M2 natural OR
    ("sig_acc_diff", "Significant-strike accuracy difference", 11.09, 9.18, 13.41, "+0.10", 1.73),
    ("ground_strike_diff", "Ground-strike share difference", 5.02, 3.94, 6.49, "+0.10", 1.33),
    ("submission_attempt_diff", "Submission-attempt difference", 4.15, 3.51, 4.93, "+1", 2.02),
    ("ctrl_time_diff", "Control-time share difference", 2.67, 2.20, 3.25, "+0.10", 1.15),
    ("head_ratio_diff", "Head-strike share difference", 2.36, 1.93, 2.89, "+0.10", 1.15),
    ("td_success_diff", "Takedown-success difference", 1.97, 1.70, 2.28, "+0.10", 1.16),
    ("clinch_ratio_diff", "Clinch-strike share difference", 0.94, 0.79, 1.12, "+0.10", 0.98),
    ("body_ratio_diff", "Body-strike share difference", 0.86, 0.70, 1.05, "+0.10", 0.96),
]
IN_COLUMNS = [
    "key", "label", "OR2SD", "OR_l95", "OR_u95", "step", "M2_natural_OR",
]
IN_M2 = pd.DataFrame(IN_M2_ROWS, columns=IN_COLUMNS)
IN_M2["gamma"] = IN_M2["OR2SD"].apply(log_or)
IN_M2["gamma_l95"] = IN_M2["OR_l95"].apply(log_or)
IN_M2["gamma_u95"] = IN_M2["OR_u95"].apply(log_or)
IN_M2["gamma_sd_approx"] = IN_M2.apply(
    lambda r: approx_log_sd(r["OR_l95"], r["OR_u95"]), axis=1
)

# Your dashboard requirement: the original six in-fight predictors.
IN_ACTIVE_KEYS = [
    "head_ratio_diff",
    "body_ratio_diff",
    "clinch_ratio_diff",
    "td_success_diff",
    "ctrl_time_diff",
    "sig_acc_diff",
]
IN_GAMMA_DEFAULTS = dict(zip(IN_M2["key"], IN_M2["gamma"]))

IN_LABELS = dict(zip(IN_M2["key"], IN_M2["label"]))

# Report Section 4.2: division baseline variation, not tactical variation.
IN_SIGMA_DIV = 0.191
IN_SIGMA_DIV_CI = (0.067, 0.397)

# ------------------------------------------------------------
# 3. Sidebar: editable coefficients and division baselines
# ------------------------------------------------------------
with st.sidebar:
    st.header("Model 2 parameters")
    st.caption(
        "Defaults are exact where the report/RDS supplies them. "
        "Edit any value to run a counterfactual."
    )

    beta0 = st.number_input(
        "Pre-fight intercept β₀",
        value=PRE_BETA0,
        step=0.001,
        format="%.4f",
        key="pre_beta0",
        help=f"RDS posterior mean; SD {PRE_BETA0_SD:.4f}.",
    )

    with st.expander("Pre-fight β · 9 predictors (M2, exact RDS)"):
        pre_beta = {}
        for _, r in PRE_M2.iterrows():
            pre_beta[r["name"]] = st.number_input(
                r["label"],
                value=float(r["beta_mean"]),
                step=0.001,
                format="%.4f",
                key=f"pre_beta_{r['name']}",
                help=(
                    f"RDS mean {r['beta_mean']:+.4f}, SD {r['beta_sd']:.4f}, "
                    f"95% CI [{r['beta_l95']:+.4f}, {r['beta_u95']:+.4f}]"
                ),
            )

    with st.expander("In-fight γ · log(OR per 2 SD)"):
        gamma = {}
        for key in IN_ACTIVE_KEYS:
            row = IN_M2.loc[IN_M2["key"] == key].iloc[0]
            gamma[key] = st.number_input(
                f"{IN_LABELS[key]}",
                value=float(row["gamma"]),
                step=0.001,
                format="%.4f",
                key=f"in_gamma_{key}",
                help=(
                    f"OR {row['OR2SD']:.2f}; gamma SD ≈ {row['gamma_sd_approx']:.4f} "
                    "(approximated from 95% OR interval)."
                ),
            )

    with st.expander("Division baselines"):
        st.caption(
            "Pre-fight u_div values are exact posterior means from the RDS. "
            "In-fight division-specific baselines were not supplied, so they default to 0."
        )
        u_div_pre = {}
        u_div_in = {}
        for d in DIVISIONS:
            u_div_pre[d] = st.number_input(
                f"Pre-fight u_div: {d}",
                value=PRE_U_DIV[d],
                step=0.001,
                format="%.4f",
                key=f"udiv_pre_{d}",
            )
            u_div_in[d] = st.number_input(
                f"In-fight u_div: {d}",
                value=0.0,
                step=0.001,
                format="%.4f",
                key=f"udiv_in_{d}",
            )

    st.info(
        "Pre-fight sigma_fighter has R-hat 1.138 / ESS 24. "
        "Treat the fighter-contrast term as approximate."
    )

# ------------------------------------------------------------
# 4. Tabs
# ------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(
    [
        "① Case 1 · Pre-fight M2",
        "② Case 2 · In-fight M2",
        "③ Model 2 data & diagnostics",
    ]
)

# ============================================================
# TAB 1: PRE-FIGHT MODEL 2
# ============================================================
with tab1:
    st.header("Step 1 — Pre-fight Model 2")
    st.write(
        "Enter all **9 pre-fight predictors** on the standardised 1-SD scale. "
        "Choose the division and set the fighter latent contrast `(u_R − u_B)`."
    )

    left, right = st.columns(2)
    pre_values = {}

    with left:
        st.subheader("Physical & form")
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
            help="+2 = red southpaw vs orthodox; -2 = reverse; 0 = same stance.",
        )
        pre_values["pre_win_rate_diff"] = st.slider(
            "Win-rate difference (z)", -3.0, 3.0, 0.0, 0.01,
            format="%.2f", key="pre_winrate",
        )
        pre_values["pre_streak_diff"] = st.slider(
            "Streak difference (z)", -3.0, 3.0, 0.0, 0.01,
            format="%.2f", key="pre_streak",
        )

    with right:
        st.subheader("Style & hierarchy")
        pre_values["pre_layoff_days_diff"] = st.slider(
            "Layoff difference (z)", -3.0, 3.0, 0.0, 0.01,
            format="%.2f", key="pre_layoff",
        )
        pre_values["pre_sig_landed_pm_diff"] = st.slider(
            "Sig. strikes landed/min difference (z)", -3.0, 3.0, 0.0, 0.01,
            format="%.2f", key="pre_sig",
        )
        pre_values["pre_td_avg_diff"] = st.slider(
            "Takedown-average difference (z)", -3.0, 3.0, 0.0, 0.01,
            format="%.2f", key="pre_td",
        )
        pre_values["pre_grappling_to_striking_diff"] = st.slider(
            "Grappling/striking difference (z)", -3.0, 3.0, 0.0, 0.01,
            format="%.2f", key="pre_grappling",
        )

        division = st.selectbox("Division", DIVISIONS, key="division_select")
        u_rb = st.slider(
            "Fighter latent contrast (u_R − u_B)",
            min_value=-2.0,
            max_value=2.0,
            value=0.0,
            step=0.05,
            format="%.2f",
            key="u_rb",
            help=f"Posterior SD of this contrast ≈ {PRE_SIGMA_FIGHTER:.3f}.",
        )

    fixed_part = sum(pre_beta[k] * pre_values[k] for k in PRE_NAMES)
    random_part = u_div_pre[division] + u_rb
    eta_pre = beta0 + fixed_part + random_part

    # Store for Case 2.
    st.session_state["eta_pre"] = float(eta_pre)
    st.session_state["division"] = division
    st.session_state["u_rb_value"] = float(u_rb)

    st.markdown("---")
    st.subheader("Pre-fight output")

    c1, c2, c3 = st.columns(3)
    c1.metric("Fixed part", f"{fixed_part:+.4f}")
    c2.metric("Random part", f"{random_part:+.4f}")
    c3.metric("η_pre", f"{eta_pre:+.4f}")

    p_pre = sigmoid(eta_pre)
    st.progress(float(p_pre))
    st.success(f"**Pre-fight P(red win) = {p_pre:.1%}**")

    with st.expander("Show η_pre formula"):
        st.code(
            "η_pre = β₀ + Σ(βₖ × zₖ) + u_div[division] + (u_R − u_B)\n"
            f"      = {beta0:+.4f} + {fixed_part:+.4f} "
            f"+ {u_div_pre[division]:+.4f} + {u_rb:+.4f}\n"
            f"      = {eta_pre:+.4f}"
        )

# ============================================================
# TAB 2: IN-FIGHT MODEL 2 + FINAL COMBINATION
# ============================================================
with tab2:
    st.header("Step 2 — In-fight Model 2")
    st.write(
        "Enter the six original in-fight tactical differentials on the "
        "**2-SD scale** used by report Table 14. "
        "The tactical η is added to the stored pre-fight η."
    )

    division = st.session_state.get("division", DIVISIONS[0])
    eta_pre_stored = float(st.session_state.get("eta_pre", 0.0))

    st.info(
        f"Using stored η_pre = **{eta_pre_stored:+.4f}** "
        f"from Case 1 ({division})."
    )

    left2, right2 = st.columns(2)
    in_values = {}

    with left2:
        st.subheader("Striking & position")
        for key in ["head_ratio_diff", "body_ratio_diff", "clinch_ratio_diff"]:
            in_values[key] = st.slider(
                f"{IN_LABELS[key]} (2-SD units)",
                -3.0, 3.0, 0.0, 0.01,
                format="%.2f",
                key=f"in_{key}",
            )

    with right2:
        st.subheader("Grappling & accuracy")
        for key in ["td_success_diff", "ctrl_time_diff", "sig_acc_diff"]:
            in_values[key] = st.slider(
                f"{IN_LABELS[key]} (2-SD units)",
                -3.0, 3.0, 0.0, 0.01,
                format="%.2f",
                key=f"in_{key}",
            )

    tactical_fixed = sum(gamma[k] * in_values[k] for k in IN_ACTIVE_KEYS)
    eta_tactic = tactical_fixed + u_div_in[division]
    eta_final = eta_pre_stored + eta_tactic
    p_final = sigmoid(eta_final)

    st.session_state["eta_tactic"] = float(eta_tactic)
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
                f"{eta_pre_stored:+.4f}",
                f"{eta_tactic:+.4f}",
                f"{eta_final:+.4f}",
                f"{p_final:.2%}",
            ],
        }
    )
    st.table(breakdown)

    st.progress(float(p_final))
    if p_final >= 0.5:
        st.success(f"🔴 **Final Red-corner win probability: {p_final:.2%}**")
    else:
        st.info(f"🔵 **Final Blue-corner win probability: {1 - p_final:.2%}**")

    with st.expander("Show final formula"):
        st.code(
            "η_tactic = Σ(γₖ × zₖ) + u_div,in-fight[division]\n"
            f"         = {tactical_fixed:+.4f} + {u_div_in[division]:+.4f}\n"
            f"         = {eta_tactic:+.4f}\n\n"
            "η_final  = η_pre + η_tactic\n"
            f"         = {eta_pre_stored:+.4f} + {eta_tactic:+.4f}\n"
            f"         = {eta_final:+.4f}\n\n"
            "P(red win) = logistic(η_final)\n"
            f"           = {p_final:.4f}"
        )

    st.caption(
        "Boundary: in-fight tactics are realised during the bout. "
        "This combined value is retrospective/illustrative, not a pre-bell forecast."
    )

# ============================================================
# TAB 3: MODEL 2 DATA, METRICS AND DIAGNOSTICS
# ============================================================
with tab3:
    st.header("Model 2 data incorporated from the RDS and report")

    st.subheader("Use Case 1 · exact M2 posterior coefficients")
    st.caption(
        "Extracted from `ufc_model2_mcmc_r.rds`. OR and ΔP are per +1 SD. "
        "ΔP uses the report's 0.580 baseline probability."
    )
    display_pre = PRE_M2.rename(
        columns={
            "name": "Predictor",
            "label": "Label",
            "beta_mean": "β mean",
            "beta_sd": "β SD",
            "beta_l95": "β 2.5%",
            "beta_median": "β median",
            "beta_u95": "β 97.5%",
            "OR": "OR",
            "OR_l95": "OR 2.5%",
            "OR_u95": "OR 97.5%",
            "DeltaP": "ΔP (+1 SD)",
        }
    )
    st.dataframe(display_pre, hide_index=True)

    st.markdown(
        f"""
        **Intercept:** β₀ = **{PRE_BETA0:.4f}**
        (SD {PRE_BETA0_SD:.4f}; 95% CI {PRE_BETA0_CI[0]:.4f}–{PRE_BETA0_CI[1]:.4f}).

        **Hierarchical terms:** division SD = **{PRE_SIGMA_DIV:.4f}**
        (95% CI {PRE_SIGMA_DIV_CI[0]:.4f}–{PRE_SIGMA_DIV_CI[1]:.4f});
        fighter red-minus-blue contrast SD = **{PRE_SIGMA_FIGHTER:.4f}**
        (95% CI {PRE_SIGMA_FIGHTER_CI[0]:.4f}–{PRE_SIGMA_FIGHTER_CI[1]:.4f}).
        """
    )

    with st.expander("Exact pre-fight division posterior means (u_div)"):
        udf = pd.DataFrame(
            {
                "Division": list(PRE_U_DIV.keys()),
                "u_div posterior mean": list(PRE_U_DIV.values()),
            }
        )
        st.dataframe(udf, hide_index=True)

    st.subheader("Use Case 1 · Model 2 prediction metrics")
    pre_compare = pd.DataFrame(
        {
            "Metric": [
                "Test bouts",
                "ELPD-LOO ↑",
                "WAIC ↓",
                "Test AUC ↑",
                "Test Brier ↓",
                "Test log-loss ↓",
            ],
            "M2 Hierarchical": [
                "493", "-3450.1", "6891.4", "0.7000", "0.2212", "0.6324"
            ],
        }
    )
    st.dataframe(pre_compare, hide_index=True)

    pre_diag = pd.DataFrame(
        {
            "Quantity": [
                "Draws / chain",
                "Max R-hat (β block, RDS)",
                "Min ESS (β block, RDS)",
                "Max R-hat (full M2 block)",
                "Min ESS (full M2 block)",
            ],
            "M2 Hierarchical": [
                "200",
                f"{PRE_MAX_RHAT_BETAS:.4f}",
                f"{PRE_MIN_ESS_BETAS:.1f}",
                f"{PRE_MAX_RHAT_FULL:.4f}",
                f"{PRE_MIN_ESS_FULL:.1f}",
            ],
        }
    )
    st.dataframe(pre_diag, hide_index=True)
    st.caption(
        "The archived sigma_fighter block is the flagged part: "
        "R-hat 1.138 and ESS about 24."
    )

    with st.expander("Fighter-effect shrinkage (report Table 8)"):
        shrinkage = pd.DataFrame(
            {
                "Bout-count bin": ["1–2", "3–5", "6–10", "11–20", "21+"],
                "Fighters": [320, 552, 409, 263, 46],
                "Median fights": [2, 4, 7, 14, 24],
                "Median |posterior mean|": [0.2057, 0.2129, 0.2269, 0.3414, 0.4712],
                "P90 |posterior mean|": [0.3421, 0.4785, 0.5553, 0.7754, 0.8018],
                "Median posterior SD": [0.5932, 0.5536, 0.4998, 0.4382, 0.3720],
            }
        )
        st.dataframe(shrinkage, hide_index=True)

    st.markdown("---")
    st.subheader("Use Case 2 · M2 tactical odds ratios from report Table 14")
    st.caption(
        "The report supplies 2-SD ORs and 95% intervals, not posterior draws. "
        "gamma = log(OR); gamma SD is approximated from the 95% interval."
    )
    display_in = IN_M2.rename(
        columns={
            "key": "Key",
            "label": "Predictor",
            "OR2SD": "M2 OR / 2 SD",
            "OR_l95": "OR 2.5%",
            "OR_u95": "OR 97.5%",
            "step": "Natural step",
            "M2_natural_OR": "M2 natural OR",
            "gamma": "γ = log(OR)",
            "gamma_l95": "γ 2.5%",
            "gamma_u95": "γ 97.5%",
            "gamma_sd_approx": "γ SD (approx.)",
        }
    )
    st.dataframe(display_in, hide_index=True)

    st.info(
        "The interactive Case 2 tab uses the six predictors from your original "
        "`app.py`: head, body, clinch, takedown success, control time and "
        "significant-strike accuracy. Ground-strike share and submission attempts "
        "are shown here because they are in the report but were not in your "
        "original dashboard."
    )

    st.subheader("Use Case 2 · division baseline and Model 2 metrics")
    in_compare_1 = pd.DataFrame(
        {
            "Metric": [
                "Fitting bouts",
                "Division SD (log-odds)",
                "WAIC ↓",
                "LOO-IC ↓",
                "LOO ELPD ↑",
                "LOO SE",
                "LOO stacking weight",
                "Maximum Pareto-k",
                "Problematic Pareto-k",
                "Bayes factor",
                "p_loo",
                "Max Rhat",
                "Min bulk ESS",
                "Min tail ESS",
                "Divergences",
                "Max treedepth saturations",
            ],
            "M2 Hierarchical": [
                "5,827",
                f"{IN_SIGMA_DIV:.3f} (95% CI {IN_SIGMA_DIV_CI[0]:.3f}–{IN_SIGMA_DIV_CI[1]:.3f})",
                "4,831.37",
                "4,831.40",
                "-2,415.70",
                "43.93",
                "0.929",
                "0.259",
                "0",
                "NOT COMPUTED (invalid connection)",
                "not reported in v3 PDF",
                "1.0031",
                "4,830",
                "2,615",
                "0",
                "0",
            ],
        }
    )
    st.dataframe(in_compare_1, hide_index=True)

    with st.expander("LOO comparison context from the source report"):
        st.caption(
            "Shown only to explain the M2 stacking weight. Model 1 is not used "
            "anywhere in the dashboard calculation."
        )
        loo_context = pd.DataFrame(
            {
                "Quantity": [
                    "ELPD difference (M2 − M1)",
                    "SE of ELPD difference",
                    "LOO z",
                    "p_worse",
                    "M2 stacking weight",
                ],
                "Value": ["+5.706", "3.647", "1.565", "0.9412", "0.929"],
            }
        )
        st.dataframe(loo_context, hide_index=True)

    st.subheader("Use Case 2 · M2 classification evidence")
    in_class = pd.DataFrame(
        {
            "Metric": [
                "AUC: in-sample",
                "AUC: PSIS-LOO",
                "Brier: in-sample",
                "Brier: PSIS-LOO",
                "AUC: chronological holdout",
                "Brier: chronological holdout",
            ],
            "M2 Hierarchical": [
                "0.8921", "0.8935", "0.1307", "0.1298", "0.9254", "0.1133"
            ],
            "Sample": [
                "5,827", "5,827", "5,827", "5,827",
                "493 later bouts", "493 later bouts",
            ],
        }
    )
    st.dataframe(in_class, hide_index=True)

    st.info(
        """
        **Source-report notes**

        - **Bayes factor** was not computed in the report because the connection
          was invalid.
        - **p_loo** was not reported in the supplied v3 PDF.
        - The γ SD shown above is approximated from the 95% OR interval because
          the Use Case 2 posterior draws were not supplied.

        No additional statistics are required to run the dashboard.
        """
    )

# ------------------------------------------------------------
# 5. Pipeline equations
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
    \eta_{\text{tactic}} = \sum_{j=1}^{6}\gamma_j z_j
                         + u_{\text{div,in-fight}}
    """
)
st.latex(
    r"""
    \eta_{\text{final}} = \eta_{\text{pre}} + \eta_{\text{tactic}},
    \qquad
    P(\text{red win}) = \frac{1}{1+e^{-\eta_{\text{final}}}}
    """
)
st.caption(
    "Pre-fight inputs: 1-SD z-scores. In-fight inputs: 2-SD units to match "
    "report Table 14."
)
