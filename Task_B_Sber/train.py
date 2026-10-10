import pandas as pd
import numpy as np
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
import os

# 1. Фиксируем сид (для защиты)
SEED = 42
np.random.seed(SEED)

def main():
    print("Проверяем наличие файлов...")
    if not os.path.exists('train.csv') or not os.path.exists('public_test.csv'):
        print("ОШИБКА: Файлы train.csv и public_test.csv не найдены!")
        return

    print("Загружаем данные...")
    train = pd.read_csv('train.csv')
    test = pd.read_csv('public_test.csv')

    # 2. Функция умной предобработки + Новые крутые фичи (Feature Engineering)
    def preprocess_data(df):
        data = df.copy()
        
        # Замены логичных пропусков на 0
        data.loc[data['has_credit'] == 0, 'loan_amount'] = data.loc[data['has_credit'] == 0, 'loan_amount'].fillna(0)
        data.loc[data['previous_insurance'] == 0, 'insurance_claims'] = data.loc[data['previous_insurance'] == 0, 'insurance_claims'].fillna(0)
        data['mobile_app_usage'] = data['mobile_app_usage'].fillna(0)
        
        # --- НОВЫЕ ПРИЗНАКИ (ДЛЯ ПОВЫШЕНИЯ ТОЧНОСТИ > 97%) ---
        # 1. Доход на одного члена семьи
        data['income_per_family_member'] = data['monthly_income'] / (data['children'] + 1)
        # 2. Отношение кредита к доходу (очень важно для банков и страховых)
        data['loan_to_income'] = data['loan_amount'] / (data['monthly_income'] + 1)
        # 3. Финансовая активность
        data['financial_activity'] = data['number_of_bank_products'] + data['has_credit']
        
        # Категориальные признаки
        cat_cols = ['gender', 'region', 'family_status', 'education', 'employment_type', 'smartphone_brand']
        data[cat_cols] = data[cat_cols].fillna('Missing')
        
        return data

    print("Обрабатываем данные...")
    X_train = preprocess_data(train.drop(['customer_id', 'accepted'], axis=1))
    y_train = train['accepted']
    X_test = preprocess_data(test.drop(['customer_id'], axis=1))

    cat_features = ['gender', 'region', 'family_status', 'education', 'employment_type', 'smartphone_brand']

    # 3. КРОСС-ВАЛИДАЦИЯ (Секретное оружие соревнований)
    # Вместо одной модели обучим 5 на разных кусках данных и усредним результат!
    print("Запускаем ансамбль из 5 моделей (Кросс-валидация)...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    
    test_preds = np.zeros(len(X_test))
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
        print(f"--- Обучаем модель {fold + 1}/5 ---")
        X_tr, y_tr = X_train.iloc[train_idx], y_train.iloc[train_idx]
        X_val, y_val = X_train.iloc[val_idx], y_train.iloc[val_idx]
        
        # Делаем модель глубже и точнее (depth=7)
        model = CatBoostClassifier(
            iterations=1500,
            learning_rate=0.03,
            depth=7,
            cat_features=cat_features,
            eval_metric='F1',
            random_seed=SEED,
            verbose=200,
            early_stopping_rounds=150 # Защита от переобучения
        )
        model.fit(X_tr, y_tr, eval_set=(X_val, y_val))
        
        # Складываем вероятности
        test_preds += model.predict_proba(X_test)[:, 1] / skf.n_splits

    # 4. Превращаем усредненные вероятности в классы (0 или 1)
    print("Формируем финальные предсказания...")
    final_preds = (test_preds > 0.5).astype(int)

    sub = pd.DataFrame({
        'customer_id': test['customer_id'],
        'accepted': final_preds
    })

    filename = f'submission_seed_{SEED}.csv'
    sub.to_csv(filename, index=False)
    print(f"\n🔥 СУПЕР-УСПЕХ! Прокачанный файл {filename} создан.")

if __name__ == '__main__':
    main()
