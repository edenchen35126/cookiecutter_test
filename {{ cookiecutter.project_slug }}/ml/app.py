import os
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
# OneHotEncoding 字串轉離散數字
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import matplotlib.pyplot as plt

# 取得目前專案的根目錄
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 組合 data 資料夾中的 Excel 檔案路徑
data_path = os.path.join(BASE_DIR, "data", "raw" ,"化金線自主檢查表_all.csv")

# 使用 pandas 讀取 Excel
df = pd.read_csv(data_path, encoding="big5")

# print(df.head())  # 印出前五列確認

print(df.isnull().sum())
# print(df)

feature = ['歸屬班別','料號','短批','子批','批號','數量','MTO1','MTO2','檢查型態','項目','鎳','金厚下限','金厚上限','鎳厚下限','鎳厚上限','板子類型','電流值1','電流值2',
           '槽次1',"槽次2",'線別']
label = ['金']
#print(df[feature])
#print(df[label])

train_ln = int(len(df)*0.8)
#y_train = df[:train_ln][label]
#y_test = df[train_ln:][label]

val_len = int(train_ln*0.2)
# y_train = df[:(train_ln-val_len)]
# y_val = df[(train_ln-val_len):train_ln]

y_train = df[:train_ln]
y_test = df[train_ln:]

y_train = y_train[label]
#y_val = y_val[label]
y_test = y_test[label]

df = df[feature]

data_train = df[:(train_ln-val_len)]
data_test = df[train_ln:]



df['子批'] = df['子批'].fillna(data_train['子批'].mode()[0])
df['金厚上限'] = df['金厚上限'].fillna(data_train['金厚上限'].mode()[0])
df['槽次2'] = df['槽次2'].fillna(data_train['槽次2'].mode()[0])

#print(df.isnull().sum())


def labelec(df,feature_name,feature):
    labelencoder = LabelEncoder()
    df[f'{feature_name}_Code'] = labelencoder.fit_transform(df['歸屬班別'])

    feature.remove(feature_name)
    feature.append(f'{feature_name}_Code')
    return df , feature

def onehot(df,feature_name,feature):
    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    encoded = ohe.fit_transform(df[[feature_name]])
    df_encoded = pd.DataFrame(encoded, columns=ohe.get_feature_names_out())
    process_feature = ohe.get_feature_names_out()
    df = pd.concat([df, df_encoded], axis=1)
    
    for i in range(len(process_feature)):
        feature.append(process_feature[i])
    feature.remove(feature_name)

    return df , feature

def std_scaler(df,feature_name,feature):
    scaler = StandardScaler()
    df[f'{feature_name}_std_s'] = scaler.fit_transform(df[[feature_name]])

    if "_" in feature_name:
        prefix = feature_name.split("_")[0]
        feature.remove(prefix)
    else:
        feature.remove(feature_name)

    feature.append(f'{feature_name}_std_s')
    return df , feature

def ramdom_forest_model(x_train,y_train):
    rf = RandomForestRegressor(
        random_state=42,
        n_estimators=600,
        oob_score=False,
        min_samples_split = 10,
        min_samples_leaf = 1,
        max_features = 7,
        max_depth = None,
        bootstrap = True
    )

    rf.fit(x_train, y_train)

    return rf



# 文字轉數值
df , feature = labelec(df,'板子類型',feature)
df , feature = labelec(df,'槽次2',feature)
df , feature = labelec(df,'線別',feature)


###

df , feature = labelec(df,'歸屬班別',feature)
df , feature = labelec(df,'料號',feature)
df , feature = labelec(df,'短批',feature)
#df , feature = labelec(df,'子批',feature)
df , feature = labelec(df,'批號',feature)
df , feature = labelec(df,'檢查型態',feature)


###

# df , feature = onehot(df,"歸屬班別",feature)
# df , feature = onehot(df,"子批",feature)
# df , feature = onehot(df,"檢查型態",feature)
# df , feature = onehot(df,"項目",feature)
# df , feature = onehot(df,"金厚下限",feature)
# df , feature = onehot(df,"金厚上限",feature)
# df , feature = onehot(df,"槽次1",feature)
# #print(feature)

# df , feature = std_scaler(df,"數量",feature)
# df , feature = std_scaler(df,"鎳",feature)
# df , feature = std_scaler(df,"鎳厚下限",feature)
# df , feature = std_scaler(df,"鎳厚上限",feature)


# # print(feature)

# # string to num with frequency 
# df["料號_FreqEncoded"] = df["料號"].map(df["料號"].value_counts())
# df["短批"] = df["短批"].astype(str)
# df["短批_FreqEncoded"] = df["短批"].map(df["短批"].value_counts())
# df["批號_FreqEncoded"] = df["批號"].map(df["批號"].value_counts())

# # df["料號_FreqEncoded"] = df["料號"].map(df["料號"].value_counts())
# # df["料號_FreqEncoded"] = df["料號"].map(df["料號"].value_counts())

# df , feature = std_scaler(df,"料號_FreqEncoded",feature)
# df , feature = std_scaler(df,"短批_FreqEncoded",feature)
# df , feature = std_scaler(df,"批號_FreqEncoded",feature)
#print(feature)


# data_train = df[:(train_ln-val_len)]
# data_val = df[(train_ln-val_len):train_ln]
data_train = df[:(train_ln)]
data_test = df[train_ln:]

x_train = data_train[feature]
#x_val = data_val[feature]
x_test = data_test[feature]
#y_train = data_train[label]
print(x_train)
print(y_train)

# reg = LinearRegression().fit(x_train, y_train)
# y_predict = reg.predict(x_test)

# # 5) 建模（GPU 可把 tree_method 換成 'gpu_hist'）
# model = XGBRegressor(
#     objective="reg:squarederror",
#     n_estimators=2000,
#     learning_rate=0.03,
#     max_depth=6,
#     min_child_weight=1.0,
#     subsample=0.8,
#     colsample_bytree=0.8,
#     reg_lambda=1.0,
#     reg_alpha=0.0,
#     tree_method="hist",
#     enable_categorical=True,          # 若無類別欄位也可保留
#     random_state=42,
#     eval_metric="rmse",
#     n_jobs=-1,
#     early_stopping_rounds=100
# )

# # 6) 早停訓練
# model.fit(
#     x_train, y_train,
#     eval_set=[(x_val, y_val)],
#     verbose=False
# )

model = ramdom_forest_model(x_train,y_train)

# 7) 評估
y_predict = model.predict(x_test)

# 計算誤差
mae = mean_absolute_error(y_test, y_predict)
mse = mean_squared_error(y_test, y_predict)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_predict)

print(f"MAE:  {mae:.4f}")
print(f"MSE:  {mse:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R²:   {r2:.4f}")

# 產生索引 (第幾筆資料)
x = np.arange(len(y_test))

plt.figure(figsize=(12, 6))
plt.plot(x, y_predict, label="True (y_test)", color="blue", linewidth=2)
plt.plot(x, y_test, label="Predicted (y_pred)", color="red", linestyle="--", linewidth=2)

plt.title("Prediction vs True Value", fontsize=16)
plt.xlabel("Sample Index", fontsize=14)
plt.ylabel("Value", fontsize=14)
plt.legend()
plt.grid(True)
plt.show()


opt_x_test = x_test.iloc[[-1]]
result = model.predict(opt_x_test)
print("MTO :",opt_x_test[["MTO1","MTO2"]])
print(result)

import optuna
import numpy as np

TARGET = 2  # 目標厚度 μm

mto1_low, mto1_high = 0, 3
mto2_low, mto2_high = 0, 2.5

# ==== 目標函數：只優化 MTO1 / MTO2，其他欄位固定使用 row_Test 的值 ====
def objective(trial: optuna.Trial):
    mto1 = trial.suggest_float("MTO1", mto1_low, mto1_high)
    mto2 = trial.suggest_float("MTO2", mto2_low, mto2_high)

    # 取 row_Test 的第一筆（或你可改成 iloc[-1] 取最後一筆）
    base_row = opt_x_test[feature].iloc[0].copy()

    # 替換 MTO1/MTO2，其餘欄位維持不變
    base_row['MTO1'] = mto1
    base_row['MTO2'] = mto2

    # 建立單筆特徵 DataFrame（欄位順序與訓練一致）
    X_new = pd.DataFrame([base_row], columns=feature)

    # 由已訓練模型推論金厚度
    y_hat = float(model.predict(X_new)[0])

    # 單目標：使預測厚度貼近 TARGET（可改成平方誤差或 Huber）
    loss = abs(y_hat - TARGET)

    # （選配）你也可加入製程風險/成本懲罰，例如偏離名義值：
    # loss += 0.001 * max(0, mto1 - 名義上限) + 0.001 * max(0, 名義下限 - mto1)

    return loss

# ==== 執行最佳化 ====
study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, n_trials=10, show_progress_bar=False)

# ==== 最佳解輸出 ====
best_params = study.best_trial.params
best_row = opt_x_test[feature].iloc[0].copy()
best_row['MTO1'] = best_params['MTO1']
best_row['MTO2'] = best_params['MTO2']

X_best = pd.DataFrame([best_row], columns=feature)
pred_best = float(model.predict(X_best)[0])

print("\n=== Optimization Result ===")
print("Best params:", best_params)                 # {'MTO1': ..., 'MTO2': ...}
print("Predicted thickness:", pred_best)           # 最佳參數下的預測金厚度
print("Abs error to TARGET:", abs(pred_best - TARGET))



# feature = ['歸屬班別','料號_FreqEncoded_std_s','短批_FreqEncoded_std_s','子批','批號_FreqEncoded_std_s','數量','MTO1','MTO2','檢查型態','項目','鎳','金厚下限','金厚上限','鎳厚下限','鎳厚上限','板子類型','電流值1','電流值2',
#            '槽次1',"槽次2",'線別']
# print(df[feature])

# df['Ticket_Code'] = labelencoder.fit_transform(df['Ticket'])
# df['Cabin_Code'] = labelencoder.fit_transform(df['Cabin'])
# df['Embarked_Code'] = labelencoder.fit_transform(df['Embarked'])



# data_train = df[:train_ln]
# data_test = df[train_ln:]

# x_train = data_train[feature]
# y_train = data_train[label]
# print(x_train)
# print("/////////")
# print(y_train)

# reg = LinearRegression().fit(x_train, y_train)

# reg.predict(np.array([[3, 5]]))