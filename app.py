#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import streamlit as st
import numpy as np
import math

# 設定 Page 標題同 Layout
st.set_page_config(page_title="UFC Bayesian Predictor", page_icon="🥊", layout="wide")

st.title("🥊 UFC Bayesian Fight Prediction Dashboard")
st.markdown("This interactive tool uses our **Bayesian Hierarchical Model** to predict fight outcomes based on pre-fight and in-fight data.")

# 建立兩個 Tabs：Case 1 同 Case 2
tab1, tab2 = st.tabs(["🔮 Case 1: Pre-Fight Prediction", "🥊 Case 2: In-Fight Tactical Analysis"])

# ==========================================
# TAB 1: CASE 1 (PRE-FIGHT MODEL)
# ==========================================
with tab1:
    st.header("Pre-Fight Win Probability")
    st.write("Adjust the fighter attributes below (Red minus Blue differentials) to see the estimated win probability.")

    # 建立兩 Column Layout
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Physical & Form Differentials")
        # 輸入 (假設你已經將 Data Standardize 咗，所以輸入範圍大約 -3 到 3)
        age_diff = st.slider("Age Difference (Years)", min_value=-10.0, max_value=10.0, value=0.0, step=0.5)
        reach_diff = st.slider("Reach Difference (Inches)", min_value=-10.0, max_value=10.0, value=0.0, step=0.5)
        southpaw_adv = st.selectbox("Southpaw Advantage (+2 = Red Southpaw, -2 = Red Orthodox, 0 = Same)", [2, 0, -2], index=1)

    with col2:
        st.subheader("Lagged Form & Style")
        win_rate_diff = st.slider("Pre-fight Win Rate Difference", min_value=-0.5, max_value=0.5, value=0.0, step=0.01)
        streak_diff = st.slider("Win/Loss Streak Difference", min_value=-5.0, max_value=5.0, value=0.0, step=0.5)
        td_avg_diff = st.slider("Takedown Average Difference", min_value=-5.0, max_value=5.0, value=0.0, step=0.1)

    # 填入你 JAGS Model 1 計出嚟嘅 Posterior Mean (唔好用 Z-score，用返原始 Scale 嘅 Effect)
    # 注意：以下數值係示範，請根據你實際 Output 替換
    beta_0 = 0.321
    beta_age = -0.352
    beta_reach = 0.091
    beta_southpaw = 0.043
    beta_winrate = 0.129
    beta_streak = 0.173
    beta_td = 0.133

    # 計算 Log-Odds (eta)
    eta_case1 = (beta_0 + 
                 (beta_age * age_diff) + 
                 (beta_reach * reach_diff) + 
                 (beta_southpaw * southpaw_adv) + 
                 (beta_winrate * win_rate_diff) + 
                 (beta_streak * streak_diff) + 
                 (beta_td * td_avg_diff))

    # 轉做機率
    prob_case1 = 1 / (1 + math.exp(-eta_case1))

    # 顯示結果
    st.markdown("---")
    st.subheader("Prediction Result")
    if prob_case1 > 0.5:
        st.success(f"🔴 **Red Corner Win Probability: {prob_case1*100:.1f}%**")
    else:
        st.info(f"🔵 **Blue Corner Win Probability: {(1-prob_case1)*100:.1f}%**")

# ==========================================
# TAB 2: CASE 2 (IN-FIGHT MODEL)
# ==========================================
with tab2:
    st.header("In-Fight Tactical Impact")
    st.write("Adjust the realized in-fight tactical differentials to see how they influenced the final outcome.")

    col3, col4 = st.columns(2)

    with col3:
        st.subheader("Target & Position")
        head_ratio = st.slider("Head Strike Ratio Diff", min_value=-1.0, max_value=1.0, value=0.0, step=0.05)
        body_ratio = st.slider("Body Strike Ratio Diff", min_value=-1.0, max_value=1.0, value=0.0, step=0.05)
        clinch_ratio = st.slider("Clinch Strike Ratio Diff", min_value=-1.0, max_value=1.0, value=0.0, step=0.05)

    with col4:
        st.subheader("Control & Efficiency")
        td_success = st.slider("Takedown Success Diff", min_value=-1.0, max_value=1.0, value=0.0, step=0.05)
        ctrl_time = st.slider("Control Time Ratio Diff", min_value=-1.0, max_value=1.0, value=0.0, step=0.05)
        sig_acc = st.slider("Strike Accuracy Diff", min_value=-0.5, max_value=0.5, value=0.0, step=0.01)

    # 填入你 JAGS Model Case 2 計出嚟嘅 Posterior Mean (呢度用示範數值)
    gamma_head = 0.15
    gamma_body = 0.05
    gamma_clinch = 0.08
    gamma_td = 0.25
    gamma_ctrl = 0.35
    gamma_acc = 0.20

    # 計算 Log-Odds (無 Intercept)
    eta_case2 = ((gamma_head * head_ratio) + 
                 (gamma_body * body_ratio) + 
                 (gamma_clinch * clinch_ratio) + 
                 (gamma_td * td_success) + 
                 (gamma_ctrl * ctrl_time) + 
                 (gamma_acc * sig_acc))

    prob_case2 = 1 / (1 + math.exp(-eta_case2))

    # 顯示結果
    st.markdown("---")
    st.subheader("Tactical Outcome Impact")
    st.metric(label="Red Corner Win Probability (Based on Tactics)", value=f"{prob_case2*100:.1f}%")

    st.info("💡 **Insight:** Notice how high Control Time and Takedown Success heavily shift the probability in favor of the fighter who dictates the grappling pace.")

