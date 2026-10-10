import numpy as np
from sklearn.linear_model import LogisticRegression
import os

# 1. Фиксируем сид
SEED = 42
np.random.seed(SEED)

def main():
    print("Проверяем наличие файлов для Задачи А...")
    if not os.path.exists('train.npz') or not os.path.exists('public_test.npz'):
        print("ОШИБКА: Файлы train.npz и public_test.npz не найдены!")
        return

    print("Загружаем данные (аудио-векторы)...")
    train_data = np.load('train.npz', allow_pickle=True)
    test_data = np.load('public_test.npz', allow_pickle=True)

    X_train = train_data['embeddings']
    y_train = train_data['targets']
    X_test = test_data['embeddings']

    # 2. Обучаем модель (Логистическая регрессия летает на эмбеддингах)
    print("Обучаем модель (это займет всего около 10-30 секунд)...")
    
    # max_iter=1000 чтобы алгоритм успел сойтись, n_jobs=-1 включает все ядра процессора
    model = LogisticRegression(max_iter=1000, random_state=SEED, n_jobs=-1, class_weight='balanced')
    model.fit(X_train, y_train)

    # 3. Делаем предсказания
    print("Делаем предсказания эмоций...")
    preds = model.predict(X_test)

    # 4. Сохраняем в требуемом NPZ формате
    filename = f'submission_seed_{SEED}.npz'
    np.savez(filename, embeddings=X_test, targets=preds)
    
    print(f"\n🔥 УСПЕХ! Файл {filename} создан.")

if __name__ == '__main__':
    main()
