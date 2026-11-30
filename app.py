# ============================================================
#  UFC Win Probability Dashboard — Model 2 only
#  Case 1: real pre-fight inputs + model-derived fighter effects
#  Case 2: round-by-round live simulation with 8 tactical inputs
#
#  Install: pip install streamlit numpy pandas
#  Run:     streamlit run app.py
#
#  Requires fighter_effects.csv in the same folder.
#  It contains posterior means of u_fighter from ufc_model2_mcmc_r.rds.
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="UFC Win Probability — Model 2",
    page_icon="🥊",
    layout="wide",
)

st.title("🥊 UFC Win Probability Dashboard")
st.markdown(
    """
    **Workflow:** enter real pre-fight data → select both fighters →
    update the fight round by round → read the live final win probability.

    The app uses **Model 2 (hierarchical)** only. All standardisation is done
    automatically in the background.
    """
)

# ------------------------------------------------------------
# 0. Helpers
# ------------------------------------------------------------
def sigmoid(x: float) -> float:
    x = float(np.clip(x, -500, 500))
    return 1.0 / (1.0 + np.exp(-x))


def safe_div(num: float, den: float) -> float:
    if den is None or den <= 0:
        return 0.0
    return float(num) / float(den)


def standardise(diff: float, mean: float, sd: float) -> float:
    if sd == 0:
        return 0.0
    return float((diff - mean) / sd)


def log_or(odds_ratio: float) -> float:
    return float(np.log(odds_ratio))


@st.cache_data
def load_fighter_effects():
    """Load posterior u_fighter summaries exported from the Model 2 RDS."""
    path = Path(__file__).resolve().parent / "fighter_effects.csv"
    df = pd.read_csv(path)
    u_map = dict(zip(df["fighter"], df["u_mean"]))
    return df, u_map


try:
    FIGHTER_DF, FIGHTER_U = load_fighter_effects()
    FIGHTERS = sorted(FIGHTER_U.keys())
    FIGHTER_FILE_OK = True
except Exception as exc:
    FIGHTER_DF = pd.DataFrame(
        columns=["fighter", "u_mean", "u_sd", "u_q2.5", "u_q97.5"]
    )
    FIGHTER_U = {}
    FIGHTERS = ["Unknown fighter"]
    FIGHTER_FILE_OK = False
    st.error(
        "fighter_effects.csv was not found next to app.py. "
        "Fighter effects will be treated as 0 until the file is restored. "
        f"Details: {exc}"
    )

# ------------------------------------------------------------
# 1. Pre-fight constants
# ------------------------------------------------------------
DIVISIONS = [
    "Flyweight", "Bantamweight", "Featherweight", "Lightweight",
    "Welterweight", "Middleweight", "Light Heavyweight", "Heavyweight",
]

STANCE_OPTIONS = ["Orthodox", "Southpaw", "Switch", "Open Stance"]

PRE_SPECS = [
    {
        "key": "Age_Diff", "label": "Age difference", "unit": "years",
        "mean": 0.6486751330, "sd": 5.1541769491,
        "beta": -0.475916, "beta_sd": 0.042093,
        "q2.5": -0.559987, "q97.5": -0.397585,
        "or": 0.62132, "or_l": 0.57122, "or_u": 0.67194,
    },
    {
        "key": "Reach_Diff", "label": "Reach difference", "unit": "inch",
        "mean": 0.0746524798, "sd": 3.2796882982,
        "beta": 0.114252, "beta_sd": 0.041628,
        "q2.5": 0.034588, "q97.5": 0.193364,
        "or": 1.12103, "or_l": 1.03519, "or_u": 1.21332,
    },
    {
        "key": "Southpaw_Adv_Diff", "label": "Southpaw advantage", "unit": "-1 / 0 / +1",
        "mean": -0.0022308284, "sd": 0.6262605682,
        "beta": 0.051847, "beta_sd": 0.041509,
        "q2.5": -0.026963, "q97.5": 0.131527,
        "or": 1.05321, "or_l": 0.97340, "or_u": 1.14057,
    },
    {
        "key": "pre_win_rate_diff", "label": "Pre-fight win-rate difference", "unit": "proportion",
        "mean": 0.0871299181, "sd": 0.3593623620,
        "beta": 0.020234, "beta_sd": 0.044147,
        "q2.5": -0.068740, "q97.5": 0.107138,
        "or": 1.02044, "or_l": 0.93357, "or_u": 1.11309,
    },
    {
        "key": "pre_streak_diff", "label": "Win/loss streak difference", "unit": "fights",
        "mean": -0.0267719238, "sd": 2.4599023834,
        "beta": 0.133833, "beta_sd": 0.036655,
        "q2.5": 0.058672, "q97.5": 0.210824,
        "or": 1.14320, "or_l": 1.06043, "or_u": 1.23469,
    },
    {
        "key": "pre_layoff_days_diff", "label": "Layoff days difference", "unit": "days",
        "mean": 15.7928608203, "sd": 291.2410731363,
        "beta": 0.026622, "beta_sd": 0.034429,
        "q2.5": -0.034607, "q97.5": 0.097048,
        "or": 1.02698, "or_l": 0.96599, "or_u": 1.10191,
    },
    {
        "key": "pre_sig_landed_pm_diff", "label": "Sig. strikes landed/min difference", "unit": "per min",
        "mean": 0.4262573380, "sd": 3.4194706793,
        "beta": 0.015764, "beta_sd": 0.042750,
        "q2.5": -0.068012, "q97.5": 0.095062,
        "or": 1.01589, "or_l": 0.93425, "or_u": 1.09973,
    },
    {
        "key": "pre_td_avg_diff", "label": "Takedown average difference", "unit": "per fight",
        "mean": 0.0139523843, "sd": 0.1679682267,
        "beta": 0.175181, "beta_sd": 0.048895,
        "q2.5": 0.084944, "q97.5": 0.274176,
        "or": 1.19146, "or_l": 1.08866, "or_u": 1.31545,
    },
    {
        "key": "pre_grappling_to_striking_diff", "label": "Grappling/striking ratio difference", "unit": "ratio",
        "mean": -0.0009824409, "sd": 0.0909304003,
        "beta": -0.094176, "beta_sd": 0.047982,
        "q2.5": -0.192431, "q97.5": -0.003525,
        "or": 0.91012, "or_l": 0.82495, "or_u": 0.99648,
    },
]

PRE_BY_KEY = {s["key"]: s for s in PRE_SPECS}
PRE_COEF = {s["key"]: s["beta"] for s in PRE_SPECS}

PRE_BETA0 = 0.305998
PRE_SIGMA_DIV = 0.043105
PRE_SIGMA_DIV_CI = (0.001004, 0.146999)
PRE_SIGMA_FIGHTER = 0.621795
PRE_SIGMA_FIGHTER_CI = (0.496665, 0.777225)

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


def stance_advantage(red_stance: str, blue_stance: str) -> float:
    left = {"Southpaw", "Switch"}
    right = {"Orthodox", "Open Stance"}
    r, b = str(red_stance), str(blue_stance)
    if r in left and b in right:
        return 1.0
    if r in right and b in left:
        return -1.0
    return 0.0


def fighter_u(name: str) -> float:
    return float(FIGHTER_U.get(name, 0.0))


# ------------------------------------------------------------
# 2. In-fight constants — M2 OR per 2 SD
# ------------------------------------------------------------
IN_SPECS = [
    {
        "key": "head_ratio_diff", "label": "Head-strike share diff",
        "or": 2.36, "or_l": 1.93, "or_u": 2.89,
        "step": 0.10, "natural_or": 1.15,
        "formula": "head landed / total sig. landed",
    },
    {
        "key": "body_ratio_diff", "label": "Body-strike share diff",
        "or": 0.86, "or_l": 0.70, "or_u": 1.05,
        "step": 0.10, "natural_or": 0.96,
        "formula": "body landed / total sig. landed",
    },
    {
        "key": "clinch_ratio_diff", "label": "Clinch-strike share diff",
        "or": 0.94, "or_l": 0.79, "or_u": 1.12,
        "step": 0.10, "natural_or": 0.98,
        "formula": "clinch landed / total sig. landed",
    },
    {
        "key": "ground_ratio_diff", "label": "Ground-strike share diff",
        "or": 5.02, "or_l": 3.94, "or_u": 6.49,
        "step": 0.10, "natural_or": 1.33,
        "formula": "ground landed / total sig. landed",
    },
    {
        "key": "td_success_diff", "label": "Takedown-success diff",
        "or": 1.97, "or_l": 1.70, "or_u": 2.28,
        "step": 0.10, "natural_or": 1.16,
        "formula": "TD landed / TD attempted",
    },
    {
        "key": "ctrl_time_diff", "label": "Control-time share diff",
        "or": 2.67, "or_l": 2.20, "or_u": 3.25,
        "step": 0.10, "natural_or": 1.15,
        "formula": "ctrl / (red ctrl + blue ctrl)",
    },
    {
        "key": "sub_att_diff", "label": "Submission-attempt diff",
        "or": 4.15, "or_l": 3.51, "or_u": 4.93,
        "step": 1.0, "natural_or": 2.02,
        "formula": "red submissions - blue submissions",
    },
    {
        "key": "sig_acc_diff", "label": "Sig.-strike accuracy diff",
        "or": 11.09, "or_l": 9.18, "or_u": 13.41,
        "step": 0.10, "natural_or": 1.73,
        "formula": "sig. landed / sig. attempted",
    },
]

IN_BY_KEY = {s["key"]: s for s in IN_SPECS}
IN_GAMMA = {s["key"]: log_or(s["or"]) for s in IN_SPECS}
IN_KEYS = [s["key"] for s in IN_SPECS]

IN_SIGMA_DIV = 0.191
IN_SIGMA_DIV_CI = (0.067, 0.397)
MAX_ROUNDS = 5

# ------------------------------------------------------------
# 3. Sidebar
# ------------------------------------------------------------
with st.sidebar:
    st.header("How to use")
    st.markdown(
        """
        1. Enter real pre-fight numbers for both fighters.
        2. Select both fighter names. The model-derived `u_R - u_B`
           is looked up automatically.
        3. Open Case 2 and enter real round statistics.
        4. Click **Next Round Data** after each round to update the live probability.
        """
    )
    st.caption("Users never need to enter Z-scores or 2-SD units.")
    st.divider()
    st.caption(f"Fighter effects loaded: {len(FIGHTERS):,}")
    st.caption("Model: Model 2 hierarchical | Target: Red-corner win")

# ------------------------------------------------------------
# 4. Shared input helper
# ------------------------------------------------------------
def pair_row(label, key, r_default, b_default, min_v, max_v, step, unit="", key_suffix=""):
    c0, c1, c2 = st.columns([2.2, 1, 1])
    c0.markdown(f"**{label}**" + (f"  \n`{unit}`" if unit else ""))
    r = c1.number_input(
        f"red_{key}", value=float(r_default),
        min_value=float(min_v), max_value=float(max_v),
        step=float(step), key=f"r_{key}{key_suffix}",
        label_visibility="collapsed",
    )
    b = c2.number_input(
        f"blue_{key}", value=float(b_default),
        min_value=float(min_v), max_value=float(max_v),
        step=float(step), key=f"b_{key}{key_suffix}",
        label_visibility="collapsed",
    )
    return float(r), float(b)


tab1, tab2, tab3 = st.tabs(
    ["① Case 1 · Pre-fight", "② Case 2 · Live Simulation", "③ Model 2 Data"]
)

# ============================================================
# TAB 1 — Case 1
# ============================================================
with tab1:
    st.header("Step 1 — Real pre-fight data")
    st.write(
        "Enter the real values for Red and Blue. The app computes Red − Blue, "
        "standardises each predictor, and adds the model-derived fighter contrast."
    )

    h0, h1, h2 = st.columns([2.2, 1, 1])
    h0.markdown("**Field**")
    h1.markdown("**🔴 Red**")
    h2.markdown("**🔵 Blue**")

    st.subheader("Fighters")
    fc1, fc2 = st.columns(2)
    default_red = "Paul Daley" if "Paul Daley" in FIGHTER_U else (FIGHTERS[0] if FIGHTERS else "")
    default_blue = "Dustin Hazelett" if "Dustin Hazelett" in FIGHTER_U else (FIGHTERS[-1] if FIGHTERS else "")
    red_fighter = fc1.selectbox(
        "Red fighter", FIGHTERS,
        index=FIGHTERS.index(default_red) if default_red in FIGHTERS else 0,
        key="red_fighter_select",
    )
    blue_fighter = fc2.selectbox(
        "Blue fighter", FIGHTERS,
        index=FIGHTERS.index(default_blue) if default_blue in FIGHTERS else 0,
        key="blue_fighter_select",
    )

    st.subheader("Physical data")
    r_age, b_age = pair_row("Age", "age", 30, 28, 18, 50, 1, "years")
    r_reach, b_reach = pair_row("Reach", "reach", 72, 71, 50, 90, 0.5, "inch")

    c0, c1, c2 = st.columns([2.2, 1, 1])
    c0.markdown("**Stance**")
    r_stance = c1.selectbox("red_stance", STANCE_OPTIONS, index=0, key="r_stance_sel", label_visibility="collapsed")
    b_stance = c2.selectbox("blue_stance", STANCE_OPTIONS, index=0, key="b_stance_sel", label_visibility="collapsed")

    st.subheader("Form")
    r_win, b_win = pair_row("Pre-fight win rate", "win_rate", 0.55, 0.50, 0.0, 1.0, 0.01, "proportion")
    r_streak, b_streak = pair_row("Win/loss streak", "streak", 2, 0, -20, 20, 1, "losses are negative")
    r_layoff, b_layoff = pair_row("Layoff days", "layoff", 45, 60, 0, 2000, 1, "days")

    st.subheader("Style")
    r_sig_pm, b_sig_pm = pair_row("Sig. strikes landed/min", "sig_pm", 4.0, 3.5, 0.0, 20.0, 0.1, "per min")
    r_td_avg, b_td_avg = pair_row("Takedown average", "td_avg", 0.8, 0.5, 0.0, 15.0, 0.1, "per fight")
    r_grap, b_grap = pair_row("Grappling/striking ratio", "grap", 0.10, 0.08, 0.0, 5.0, 0.01, "ratio")

    col_div, _ = st.columns(2)
    division = col_div.selectbox("Division", DIVISIONS, index=4, key="division_select")

    pre_raw = {
        "Age_Diff": r_age - b_age,
        "Reach_Diff": r_reach - b_reach,
        "Southpaw_Adv_Diff": stance_advantage(r_stance, b_stance),
        "pre_win_rate_diff": r_win - b_win,
        "pre_streak_diff": r_streak - b_streak,
        "pre_layoff_days_diff": r_layoff - b_layoff,
        "pre_sig_landed_pm_diff": r_sig_pm - b_sig_pm,
        "pre_td_avg_diff": r_td_avg - b_td_avg,
        "pre_grappling_to_striking_diff": r_grap - b_grap,
    }

    pre_z = {}
    pre_contrib = {}
    for key, spec in PRE_BY_KEY.items():
        pre_z[key] = standardise(pre_raw[key], spec["mean"], spec["sd"])
        pre_contrib[key] = PRE_COEF[key] * pre_z[key]

    u_red = fighter_u(red_fighter)
    u_blue = fighter_u(blue_fighter)
    u_rb = u_red - u_blue
    div_effect = PRE_U_DIV[division]

    fixed_part = sum(pre_contrib.values())
    eta_pre = PRE_BETA0 + fixed_part + div_effect + u_rb
    p_pre = sigmoid(eta_pre)

    st.session_state["eta_pre"] = float(eta_pre)
    st.session_state["division"] = division
    st.session_state["u_rb"] = float(u_rb)
    st.session_state["red_fighter"] = red_fighter
    st.session_state["blue_fighter"] = blue_fighter

    st.markdown("---")
    st.subheader("Pre-fight result")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Fixed effect", f"{fixed_part:+.3f}")
    m2.metric("Division effect", f"{div_effect:+.3f}")
    m3.metric("Model u_R − u_B", f"{u_rb:+.3f}")
    m4.metric("η_pre", f"{eta_pre:+.3f}")

    st.progress(float(p_pre))
    st.success(f"**Pre-fight P(red win) = {p_pre:.1%}**")

    with st.expander("Advanced — standardisation details"):
        red_vals = {
            "Age_Diff": r_age, "Reach_Diff": r_reach,
            "Southpaw_Adv_Diff": r_stance, "pre_win_rate_diff": r_win,
            "pre_streak_diff": r_streak, "pre_layoff_days_diff": r_layoff,
            "pre_sig_landed_pm_diff": r_sig_pm, "pre_td_avg_diff": r_td_avg,
            "pre_grappling_to_striking_diff": r_grap,
        }
        blue_vals = {
            "Age_Diff": b_age, "Reach_Diff": b_reach,
            "Southpaw_Adv_Diff": b_stance, "pre_win_rate_diff": b_win,
            "pre_streak_diff": b_streak, "pre_layoff_days_diff": b_layoff,
            "pre_sig_landed_pm_diff": b_sig_pm, "pre_td_avg_diff": b_td_avg,
            "pre_grappling_to_striking_diff": b_grap,
        }
        rows = []
        for spec in PRE_SPECS:
            k = spec["key"]
            rows.append({
                "Predictor": spec["label"],
                "Red": str(red_vals[k]),
                "Blue": str(blue_vals[k]),
                "Raw diff": round(pre_raw[k], 6),
                "Mean": round(spec["mean"], 6),
                "SD": round(spec["sd"], 6),
                "Z-score": round(pre_z[k], 4),
                "Beta": round(PRE_COEF[k], 4),
                "Contribution": round(pre_contrib[k], 4),
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True)

        fr = FIGHTER_DF[FIGHTER_DF["fighter"].isin([red_fighter, blue_fighter])].copy()
        if not fr.empty:
            st.caption("Model-derived fighter effects")
            st.dataframe(fr, hide_index=True)
        st.caption(
            f"η_pre = {PRE_BETA0:.4f} + {fixed_part:+.4f} "
            f"+ {div_effect:+.4f} + ({u_red:+.4f} − {u_blue:+.4f})"
        )

# ============================================================
# TAB 2 — Case 2 Live Simulation
# ============================================================
with tab2:
    st.header("Step 2 — Live round-by-round simulation")
    st.write(
        "Enter the real statistics for the current round. Click **Next Round Data** "
        "to commit that round and advance. The final probability updates after every committed round."
    )

    if "sim_round" not in st.session_state:
        st.session_state["sim_round"] = 1
    if "round_history" not in st.session_state:
        st.session_state["round_history"] = []

    current_round = int(st.session_state["sim_round"])
    history = list(st.session_state["round_history"])
    eta_pre_stored = float(st.session_state.get("eta_pre", 0.0))
    division_now = st.session_state.get("division", DIVISIONS[0])
    red_now = st.session_state.get("red_fighter", "Red")
    blue_now = st.session_state.get("blue_fighter", "Blue")

    st.info(
        f"Fight: {red_now} vs {blue_now} | Division: {division_now} | "
        f"η_pre = {eta_pre_stored:+.3f}"
    )

    col_status, col_reset = st.columns([3, 1])
    col_status.subheader(f"Round {current_round} of {MAX_ROUNDS}")
    if col_reset.button("Reset Simulation", key="reset_sim"):
        st.session_state["round_history"] = []
        st.session_state["sim_round"] = 1
        st.rerun()

    if current_round > MAX_ROUNDS:
        st.success("Simulation complete. Reset to run another fight.")
    else:
        suffix = f"_rd{current_round}"
        h0, h1, h2 = st.columns([2.4, 1, 1])
        h0.markdown("**Round statistics**")
        h1.markdown("**🔴 Red**")
        h2.markdown("**🔵 Blue**")

        st.subheader("Striking")
        r_sig_land, b_sig_land = pair_row("Sig. strikes landed", "sig_land", 18, 16, 0, 200, 1, key_suffix=suffix)
        r_sig_att, b_sig_att = pair_row("Sig. strikes attempted", "sig_att", 45, 42, 0, 250, 1, key_suffix=suffix)
        r_head, b_head = pair_row("Head strikes landed", "head", 10, 9, 0, 200, 1, key_suffix=suffix)
        r_body, b_body = pair_row("Body strikes landed", "body", 5, 4, 0, 200, 1, key_suffix=suffix)
        r_clinch, b_clinch = pair_row("Clinch strikes landed", "clinch", 2, 2, 0, 200, 1, key_suffix=suffix)
        r_ground, b_ground = pair_row("Ground strikes landed", "ground", 1, 1, 0, 200, 1, key_suffix=suffix)

        st.subheader("Grappling and control")
        r_td_land, b_td_land = pair_row("Takedowns landed", "td_land", 1, 1, 0, 20, 1, key_suffix=suffix)
        r_td_att, b_td_att = pair_row("Takedowns attempted", "td_att", 2, 2, 0, 30, 1, key_suffix=suffix)
        r_ctrl, b_ctrl = pair_row("Control time", "ctrl", 45, 40, 0, 600, 1, "seconds", key_suffix=suffix)
        r_sub, b_sub = pair_row("Submission attempts", "sub", 0, 0, 0, 10, 1, key_suffix=suffix)

        r_head_ratio = safe_div(r_head, r_sig_land)
        b_head_ratio = safe_div(b_head, b_sig_land)
        r_body_ratio = safe_div(r_body, r_sig_land)
        b_body_ratio = safe_div(b_body, b_sig_land)
        r_clinch_ratio = safe_div(r_clinch, r_sig_land)
        b_clinch_ratio = safe_div(b_clinch, b_sig_land)
        r_ground_ratio = safe_div(r_ground, r_sig_land)
        b_ground_ratio = safe_div(b_ground, b_sig_land)
        r_td_success = safe_div(r_td_land, r_td_att)
        b_td_success = safe_div(b_td_land, b_td_att)
        ctrl_total = r_ctrl + b_ctrl
        r_ctrl_share = safe_div(r_ctrl, ctrl_total)
        b_ctrl_share = safe_div(b_ctrl, ctrl_total)
        r_sig_acc = safe_div(r_sig_land, r_sig_att)
        b_sig_acc = safe_div(b_sig_land, b_sig_att)

        round_raw = {
            "head_ratio_diff": r_head_ratio - b_head_ratio,
            "body_ratio_diff": r_body_ratio - b_body_ratio,
            "clinch_ratio_diff": r_clinch_ratio - b_clinch_ratio,
            "ground_ratio_diff": r_ground_ratio - b_ground_ratio,
            "td_success_diff": r_td_success - b_td_success,
            "ctrl_time_diff": r_ctrl_share - b_ctrl_share,
            "sub_att_diff": r_sub - b_sub,
            "sig_acc_diff": r_sig_acc - b_sig_acc,
        }

        round_z2 = {}
        round_contrib = {}
        for key in IN_KEYS:
            spec = IN_BY_KEY[key]
            round_z2[key] = round_raw[key] / spec["step"]
            round_contrib[key] = IN_GAMMA[key] * round_z2[key]

        eta_round = sum(round_contrib.values())

        c1, c2, c3 = st.columns(3)
        c1.metric("Current round η", f"{eta_round:+.3f}")
        c2.metric("Committed η", f"{sum(h['eta_round'] for h in history):+.3f}")
        c3.metric("η_pre", f"{eta_pre_stored:+.3f}")

        if st.button("Next Round Data", type="primary", key="next_round_btn"):
            history.append({
                "round": current_round,
                "eta_round": float(eta_round),
                "red_sig_landed": r_sig_land,
                "blue_sig_landed": b_sig_land,
                "red_ctrl_sec": r_ctrl,
                "blue_ctrl_sec": b_ctrl,
                "red_sub_att": r_sub,
                "blue_sub_att": b_sub,
                "raw": round_raw,
                "z2": round_z2,
                "contrib": round_contrib,
            })
            st.session_state["round_history"] = history
            st.session_state["sim_round"] = current_round + 1
            st.rerun()

        with st.expander("Advanced — current round calculation"):
            red_vals = {
                "head_ratio_diff": r_head_ratio, "body_ratio_diff": r_body_ratio,
                "clinch_ratio_diff": r_clinch_ratio, "ground_ratio_diff": r_ground_ratio,
                "td_success_diff": r_td_success, "ctrl_time_diff": r_ctrl_share,
                "sub_att_diff": r_sub, "sig_acc_diff": r_sig_acc,
            }
            blue_vals = {
                "head_ratio_diff": b_head_ratio, "body_ratio_diff": b_body_ratio,
                "clinch_ratio_diff": b_clinch_ratio, "ground_ratio_diff": b_ground_ratio,
                "td_success_diff": b_td_success, "ctrl_time_diff": b_ctrl_share,
                "sub_att_diff": b_sub, "sig_acc_diff": b_sig_acc,
            }
            rows = []
            for spec in IN_SPECS:
                k = spec["key"]
                rows.append({
                    "Predictor": spec["label"],
                    "Red value": round(red_vals[k], 4),
                    "Blue value": round(blue_vals[k], 4),
                    "Raw diff": round(round_raw[k], 4),
                    "2-SD step": spec["step"],
                    "2-SD z": round(round_z2[k], 4),
                    "Gamma": round(IN_GAMMA[k], 4),
                    "Contribution": round(round_contrib[k], 4),
                })
            st.dataframe(pd.DataFrame(rows), hide_index=True)

    # ----------------------------------------------------
    # History and live final probability
    # ----------------------------------------------------
    st.markdown("---")
    st.subheader("Live simulation update")

    if history:
        cum = 0.0
        hist_rows = []
        for h in history:
            cum += float(h["eta_round"])
            hist_rows.append({
                "Round": h["round"],
                "Round η": round(float(h["eta_round"]), 4),
                "Cumulative η": round(cum, 4),
                "P(red win)": f"{sigmoid(eta_pre_stored + cum):.2%}",
            })
        st.dataframe(pd.DataFrame(hist_rows), hide_index=True)
    else:
        st.caption("No round has been committed yet. Enter Round 1 data and click **Next Round Data**.")

    committed_eta = sum(float(h["eta_round"]) for h in history)
    eta_final = eta_pre_stored + committed_eta
    p_final = sigmoid(eta_final)

    st.session_state["eta_tactic"] = float(committed_eta)
    st.session_state["eta_final"] = float(eta_final)
    st.session_state["p_final"] = float(p_final)

    m1, m2, m3 = st.columns(3)
    m1.metric("η_pre", f"{eta_pre_stored:+.3f}")
    m2.metric("η_tactic (committed)", f"{committed_eta:+.3f}")
    m3.metric("η_final", f"{eta_final:+.3f}")

    st.progress(float(p_final))
    if p_final >= 0.5:
        st.success(f"🔴 **Live P(red win) = {p_final:.2%}**")
    else:
        st.info(f"🔵 **Live P(blue win) = {1 - p_final:.2%}**")

    st.caption(
        "This is a retrospective/illustrative live update: in-fight statistics are only "
        "available after they have happened."
    )

# ============================================================
# TAB 3 — Model data
# ============================================================
with tab3:
    st.header("Model 2 data and diagnostics")

    st.subheader("Case 1 — M2 posterior coefficients")
    pre_table = pd.DataFrame([
        {
            "Predictor": s["label"],
            "Beta mean": round(s["beta"], 4),
            "Beta SD": round(s["beta_sd"], 4),
            "2.5%": round(s["q2.5"], 4),
            "97.5%": round(s["q97.5"], 4),
            "OR": round(s["or"], 3),
            "Raw mean": round(s["mean"], 6),
            "Raw SD": round(s["sd"], 6),
        }
        for s in PRE_SPECS
    ])
    st.dataframe(pre_table, hide_index=True)
    st.caption(
        f"Intercept = {PRE_BETA0:.4f}; Division SD = {PRE_SIGMA_DIV:.4f} "
        f"(95% CI {PRE_SIGMA_DIV_CI[0]:.4f}–{PRE_SIGMA_DIV_CI[1]:.4f}); "
        f"Fighter contrast SD = {PRE_SIGMA_FIGHTER:.4f} "
        f"(95% CI {PRE_SIGMA_FIGHTER_CI[0]:.4f}–{PRE_SIGMA_FIGHTER_CI[1]:.4f})."
    )

    with st.expander("Fighter effects from Model 2 RDS"):
        if FIGHTER_FILE_OK:
            top = FIGHTER_DF.sort_values("u_mean", ascending=False).head(10).copy()
            bottom = FIGHTER_DF.sort_values("u_mean", ascending=True).head(10).copy()
            top.insert(0, "Group", "Top 10")
            bottom.insert(0, "Group", "Bottom 10")
            st.dataframe(pd.concat([top, bottom]), hide_index=True)
        else:
            st.warning("fighter_effects.csv is unavailable.")

    st.subheader("Case 1 — M2 prediction metrics")
    pre_metrics = pd.DataFrame({
        "Metric": ["Test bouts", "ELPD-LOO ↑", "WAIC ↓", "Test AUC ↑", "Test Brier ↓", "Test log-loss ↓"],
        "M2 Hierarchical": ["493", "-3450.1", "6891.4", "0.7000", "0.2212", "0.6324"],
    })
    st.dataframe(pre_metrics, hide_index=True)

    st.subheader("Case 2 — M2 tactical odds ratios per 2 SD")
    in_table = pd.DataFrame([
        {
            "Predictor": s["label"],
            "OR / 2 SD": s["or"],
            "2.5%": s["or_l"],
            "97.5%": s["or_u"],
            "Gamma = log(OR)": round(IN_GAMMA[s["key"]], 4),
            "2-SD step": s["step"],
            "Natural OR": s["natural_or"],
        }
        for s in IN_SPECS
    ])
    st.dataframe(in_table, hide_index=True)

    st.subheader("Case 2 — M2 model metrics")
    in_metrics = pd.DataFrame({
        "Metric": [
            "Fitting bouts", "Division SD (log-odds)", "WAIC ↓", "LOO-IC ↓",
            "LOO ELPD ↑", "LOO SE", "LOO stacking weight",
            "Maximum Pareto-k", "Problematic Pareto-k",
            "Bayes factor", "p_loo", "Max Rhat", "Min bulk ESS",
            "Min tail ESS", "Divergences", "Max treedepth saturations",
        ],
        "M2 Hierarchical": [
            "5,827",
            f"{IN_SIGMA_DIV:.3f} (95% CI {IN_SIGMA_DIV_CI[0]:.3f}–{IN_SIGMA_DIV_CI[1]:.3f})",
            "4,831.37", "4,831.40", "-2,415.70", "43.93", "0.929",
            "0.259", "0", "NOT COMPUTED (invalid connection)",
            "not reported in v3 PDF", "1.0031", "4,830", "2,615", "0", "0",
        ],
    })
    st.dataframe(in_metrics, hide_index=True)

    st.subheader("Case 2 — M2 classification evidence")
    cls = pd.DataFrame({
        "Metric": [
            "AUC: in-sample", "AUC: PSIS-LOO", "Brier: in-sample",
            "Brier: PSIS-LOO", "AUC: chronological holdout", "Brier: chronological holdout",
        ],
        "M2 Hierarchical": ["0.8921", "0.8935", "0.1307", "0.1298", "0.9254", "0.1133"],
        "Sample": ["5,827", "5,827", "5,827", "5,827", "493 later bouts", "493 later bouts"],
    })
    st.dataframe(cls, hide_index=True)

    st.caption(
        "Bayes factor was NOT COMPUTED in the source report; p_loo was not reported. "
        "This app displays Model 2 only."
    )

st.markdown("---")
st.subheader("Pipeline formula")
st.latex(
    r"""
    \eta_{\text{pre}} = \beta_0 + \sum_{k=1}^{9}\beta_k
    \frac{(R_k-B_k)-\mu_k}{s_k} + u_{\text{div}} + (u_R-u_B)
    """
)
st.latex(
    r"""
    u_R-u_B = E[u_{\text{fighter,R}}] - E[u_{\text{fighter,B}}]
    """
)
st.latex(
    r"""
    \eta_{\text{final}} = \eta_{\text{pre}} + \sum_{\text{committed rounds}}
    \sum_{j=1}^{8}\gamma_j z_j^{(2SD)}
    """
)
st.latex(
    r"""
    P(\text{red win}) = \frac{1}{1+e^{-\eta_{\text{final}}}}
    """
)
