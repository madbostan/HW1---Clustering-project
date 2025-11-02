import streamlit as st
import numpy as np
import joblib

# --- Настройки страницы ---
st.set_page_config(page_title="Кредитные кластеры", page_icon="💳", layout="centered")

st.title("Кластеризация клиентов")
st.caption("Определите, к какому типу пользователей относится клиент по его финансовым характеристикам.")

# --- Загрузка модели и скейлера ---
@st.cache_resource
def load_model_and_scaler():
    model = joblib.load('kmeans_model.joblib')
    scaler = joblib.load('scaler.joblib')
    return model, scaler

kmeans_model, scaler = load_model_and_scaler()

# --- Группировка признаков ---
st.markdown("### Баланс и частота операций")
col1, col2 = st.columns(2)
with col1:
    BALANCE = st.slider("BALANCE (остаток на счете)", 0.0, 20000.0, 1000.0, step=100.0)
    BALANCE_FREQUENCY = st.slider("BALANCE_FREQUENCY (частота обновления баланса)", 0.0, 1.0, 0.9, step=0.01)
with col2:
    CREDIT_LIMIT = st.slider("CREDIT_LIMIT (кредитный лимит)", 100.0, 30000.0, 5000.0, step=500.0)
    TENURE = st.slider("TENURE (срок обслуживания, мес.)", 6, 12, 12)

# --- Покупки ---
with st.expander("Покупки"):
    PURCHASES = st.slider("PURCHASES (общие покупки)", 0.0, 50000.0, 1000.0, step=500.0)
    ONEOFF_PURCHASES = st.slider("ONEOFF_PURCHASES (разовые покупки)", 0.0, 40000.0, 500.0, step=500.0)
    INSTALLMENTS_PURCHASES = st.slider("INSTALLMENTS_PURCHASES (покупки в рассрочку)", 0.0, 20000.0, 300.0, step=500.0)
    PURCHASES_FREQUENCY = st.slider("PURCHASES_FREQUENCY (частота покупок)", 0.0, 1.0, 0.5, step=0.05)
    ONEOFF_PURCHASES_FREQUENCY = st.slider("ONEOFF_PURCHASES_FREQUENCY", 0.0, 1.0, 0.2, step=0.05)
    PURCHASES_INSTALLMENTS_FREQUENCY = st.slider("PURCHASES_INSTALLMENTS_FREQUENCY", 0.0, 1.0, 0.3, step=0.05)
    PURCHASES_TRX = st.number_input("PURCHASES_TRX (число транзакций)", 0, 400, 10, step=1)

# --- Авансы ---
with st.expander("Кэш-авансы"):
    CASH_ADVANCE = st.slider("CASH_ADVANCE (сумма кэш-аванса)", 0.0, 50000.0, 0.0, step=500.0)
    CASH_ADVANCE_FREQUENCY = st.slider("CASH_ADVANCE_FREQUENCY (частота авансов)", 0.0, 1.5, 0.1, step=0.05)
    CASH_ADVANCE_TRX = st.number_input("CASH_ADVANCE_TRX (число авансов)", 0, 120, 0, step=1)

# --- Платежи ---
with st.expander("Платежи и задолженности"):
    PAYMENTS = st.slider("PAYMENTS (сумма платежей)", 0.0, 50000.0, 1000.0, step=500.0)
    MINIMUM_PAYMENTS = st.slider("MINIMUM_PAYMENTS (минимальный платеж)", 0.0, 20000.0, 500.0, step=500.0)
    PRC_FULL_PAYMENT = st.slider("PRC_FULL_PAYMENT (доля полных платежей)", 0.0, 1.0, 0.1, step=0.05)

# --- Сбор признаков ---
inputs = np.array([[
    BALANCE, BALANCE_FREQUENCY, PURCHASES, ONEOFF_PURCHASES,
    INSTALLMENTS_PURCHASES, CASH_ADVANCE, PURCHASES_FREQUENCY,
    ONEOFF_PURCHASES_FREQUENCY, PURCHASES_INSTALLMENTS_FREQUENCY,
    CASH_ADVANCE_FREQUENCY, CASH_ADVANCE_TRX, PURCHASES_TRX,
    CREDIT_LIMIT, PAYMENTS, MINIMUM_PAYMENTS, PRC_FULL_PAYMENT, TENURE
]])

# --- Кнопка ---
if st.button("Определить кластер"):
    scaled_features = scaler.transform(inputs)
    cluster = kmeans_model.predict(scaled_features)[0]

    st.subheader(f"Результат: Клиент относится к кластеру № {cluster}")
    
    if cluster == 0:
        st.success("""
        **Активные пользователи**
        - Совершают частые и крупные покупки  
        - Часто используют кредитный лимит  
        - Склонны погашать задолженность вовремя  
        """)
    else:
        st.info("""
        **Пассивные пользователи**
        - Низкая активность по покупкам  
        - Меньше кредитных транзакций  
        - Реже погашают задолженность полностью  
        """)

st.markdown("---")
st.caption("Модель обучена на 17 признаках из набора данных CC GENERAL.")
