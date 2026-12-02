"""鐵達尼號生存預測 Streamlit 應用程式。"""

from pathlib import Path
import random

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier


CSV_PATH = Path(__file__).resolve().parent / "titanic_cleaned.csv"

# 必須和 titanic_cleaned.csv 的模型欄位順序一致。
FEATURE_COLUMNS = [
    "pclass",
    "age",
    "age_band",
    "sibsp",
    "parch",
    "family_size",
    "fare",
    "fare_per_person",
    "adult_male",
    "alone",
    "sex_female",
    "sex_male",
    "who_child",
    "who_man",
    "who_woman",
    "embarked_C",
    "embarked_Q",
    "embarked_S",
]
TARGET_COLUMN = "survived"


st.set_page_config(page_title="鐵達尼號生存預測", page_icon="🚢", layout="centered")


@st.cache_data
def load_training_data() -> pd.DataFrame:
    """載入先前清理及特徵化的 Titanic CSV。"""
    return pd.read_csv(CSV_PATH)


@st.cache_resource
def train_model() -> RandomForestClassifier:
    """使用處理後資料訓練隨機森林分類器。"""
    data = load_training_data()
    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )
    model.fit(data[FEATURE_COLUMNS], data[TARGET_COLUMN])
    return model


def make_features(
    *,
    pclass: int,
    sex: str,
    age: float,
    sibsp: int,
    parch: int,
    fare: float,
    embarked: str,
) -> pd.DataFrame:
    """將表單輸入轉成和訓練資料相同的數值特徵。"""
    family_size = sibsp + parch + 1

    # 年齡分組邊界與產生 CSV 時的 pandas.cut 相同。
    if age <= 12:
        age_band = 0
    elif age <= 18:
        age_band = 1
    elif age <= 35:
        age_band = 2
    elif age <= 60:
        age_band = 3
    else:
        age_band = 4

    # 原始 who 欄位將未滿 16 歲乘客歸為 child，其餘依性別區分。
    is_child = age < 16
    is_adult_male = sex == "male" and not is_child
    who = "child" if is_child else ("woman" if sex == "female" else "man")

    values = {
        "pclass": pclass,
        "age": age,
        "age_band": age_band,
        "sibsp": sibsp,
        "parch": parch,
        "family_size": family_size,
        "fare": fare,
        "fare_per_person": fare / family_size,
        "adult_male": int(is_adult_male),
        "alone": int(family_size == 1),
        "sex_female": int(sex == "female"),
        "sex_male": int(sex == "male"),
        "who_child": int(who == "child"),
        "who_man": int(who == "man"),
        "who_woman": int(who == "woman"),
        "embarked_C": int(embarked == "C"),
        "embarked_Q": int(embarked == "Q"),
        "embarked_S": int(embarked == "S"),
    }
    return pd.DataFrame([[values[column] for column in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)


st.title("🚢 鐵達尼號生存預測")
st.write("輸入乘客資料，使用隨機森林模型預測其生存可能性。")

if not CSV_PATH.exists():
    st.error(f"找不到訓練資料：{CSV_PATH.name}。請先產生 titanic_cleaned.csv。")
    st.stop()

try:
    model = train_model()
except (KeyError, ValueError) as error:
    st.error(f"載入資料或訓練模型時發生問題：{error}")
    st.stop()

st.subheader("乘客資料")

# 初次載入時設定表單預設值；隨機按鈕會覆寫這些 session state 欄位。
default_inputs = {
    "pclass_input": 3,
    "sex_input": "女性",
    "age_input": 30.0,
    "fare_input": 32.2,
    "sibsp_input": 0,
    "parch_input": 0,
    "port_input": "南安普敦（S）",
}
for key, value in default_inputs.items():
    if key not in st.session_state:
        st.session_state[key] = value

if "prediction_history" not in st.session_state:
    st.session_state["prediction_history"] = []

# 隨機按鈕位於表單外，按下後可直接更新表單欄位。
if st.button("🎲 隨機產生乘客資料"):
    random_pclass = random.choice([1, 2, 3])
    st.session_state["pclass_input"] = random_pclass
    st.session_state["sex_input"] = random.choice(["女性", "男性"])
    st.session_state["age_input"] = float(random.randint(1, 80))
    st.session_state["sibsp_input"] = random.randint(0, 3)
    st.session_state["parch_input"] = random.randint(0, 3)
    st.session_state["port_input"] = random.choice(
        ["南安普敦（S）", "瑟堡（C）", "皇后鎮（Q）"]
    )
    # 依艙等產生合理範圍內的隨機票價。
    fare_ranges = {1: (30.0, 250.0), 2: (10.0, 80.0), 3: (4.0, 70.0)}
    fare_min, fare_max = fare_ranges[random_pclass]
    st.session_state["fare_input"] = round(random.uniform(fare_min, fare_max), 2)

with st.form("passenger_form"):
    col1, col2 = st.columns(2)
    with col1:
        pclass = st.selectbox(
            "艙等", options=[1, 2, 3], format_func=lambda value: f"{value} 等艙", key="pclass_input"
        )
        sex_label = st.selectbox("性別", options=["女性", "男性"], key="sex_input")
        age = st.number_input("年齡", min_value=0.0, max_value=100.0, step=1.0, key="age_input")
        fare = st.number_input("票價（英鎊）", min_value=0.0, step=1.0, key="fare_input")
    with col2:
        sibsp = st.number_input(
            "同行兄弟姊妹／配偶人數", min_value=0, max_value=10, step=1, key="sibsp_input"
        )
        parch = st.number_input(
            "同行父母／子女人數", min_value=0, max_value=10, step=1, key="parch_input"
        )
        port_label = st.selectbox(
            "登船港口",
            options=["南安普敦（S）", "瑟堡（C）", "皇后鎮（Q）"],
            key="port_input",
        )

    submitted = st.form_submit_button("開始預測", type="primary", use_container_width=True)

if submitted:
    sex = "female" if sex_label == "女性" else "male"
    embarked = port_label[-2]
    passenger_features = make_features(
        pclass=pclass,
        sex=sex,
        age=age,
        sibsp=sibsp,
        parch=parch,
        fare=fare,
        embarked=embarked,
    )

    prediction = int(model.predict(passenger_features)[0])
    probabilities = model.predict_proba(passenger_features)[0]
    survived_probability = float(probabilities[list(model.classes_).index(1)])
    result_label = "較可能生存" if prediction == 1 else "較可能未能生存"

    # 將最近一次預測插入紀錄最前方，方便查看先前輸入與結果。
    st.session_state["prediction_history"].insert(
        0,
        {
            "艙等": f"{pclass} 等艙",
            "性別": sex_label,
            "年齡": age,
            "兄弟姊妹／配偶": sibsp,
            "父母／子女": parch,
            "家庭人數": sibsp + parch + 1,
            "票價（英鎊）": fare,
            "登船港口": port_label,
            "預測結果": result_label,
            "生存機率": f"{survived_probability:.1%}",
        },
    )

    st.divider()
    if prediction == 1:
        st.success("模型預測：較可能生存")
    else:
        st.error("模型預測：較可能未能生存")
    st.metric("預測生存機率", f"{survived_probability:.1%}")
    st.caption("此結果來自歷史資料訓練的分類模型，僅供示範與學習。")

with st.expander("模型與欄位處理說明"):
    st.markdown(
        """
        - 模型使用處理後的 Titanic CSV 訓練，演算法為隨機森林分類器。
        - 年齡分組、家庭人數、每人票價及類別指示欄位會由表單輸入自動產生。
        - 生存機率代表模型對輸入資料的估計，不代表真實世界中的確定結果。
        """
    )

st.divider()
st.subheader("預測紀錄")
if st.session_state["prediction_history"]:
    st.dataframe(
        pd.DataFrame(st.session_state["prediction_history"]),
        use_container_width=True,
        hide_index=True,
    )
else:
    st.info("尚無預測紀錄。填寫乘客資料並按下「開始預測」後，紀錄會顯示在這裡。")
