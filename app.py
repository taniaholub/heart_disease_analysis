import joblib
import pandas as pd
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent / "models" / "best_heart_model.joblib"
DEFAULT_THRESHOLD = 0.30

FEATURE_PROMPTS = [
    ("age", "Вік пацієнта (років, напр. 54)", float, 18, 110),
    ("sex", "Стать (1 = чоловіча, 0 = жіноча)", int, 0, 1),
    ("cp", "Тип болю в грудях (1: типова стенокардія, 2: атипова, 3: неангінальний, 4: безсимптомний)", int, 1, 4),
    ("trestbps", "Артеріальний тиск у спокої (мм рт. ст., напр. 130)", float, 70, 250),
    ("chol", "Рівень холестерину в крові (мг/дл, напр. 240)", float, 100, 600),
    ("fbs", "Цукор крові натщесерце > 120 мг/дл (1 = так, 0 = ні)", int, 0, 1),
    ("restecg", "Результати ЕКГ у спокої (0 = норма, 1 = аномалія ST-T, 2 = гіпертрофія ЛШ)", int, 0, 2),
    ("thalach", "Максимальна частота серцевих скорочень (уд/хв, напр. 150)", float, 50, 230),
    ("exang", "Стенокардія при фізичному навантаженні (1 = так, 0 = ні)", int, 0, 1),
    ("oldpeak", "Депресія сегмента ST при навантаженні (мм, напр. 1.4)", float, 0.0, 10.0),
    ("slope", "Нахил пікового сегмента ST (1 = висхідний, 2 = плоский, 3 = низхідний)", int, 1, 3),
    ("ca", "Кількість великих судин при флюороскопії (0–3)", float, 0, 3),
    ("thal", "Стан міокарда за сцинтиграфією (3 = норма, 6 = фіксований дефект, 7 = оборотний дефект)", float, 3, 7),
]


def get_patient_data() -> pd.DataFrame:
    print("\n" + "=" * 64)
    print("  СИСТЕМА ПОПЕРЕДНЬОЇ ОЦІНКИ РИЗИКУ СЕРЦЕВО-СУДИННИХ ЗАХВОРЮВАНЬ")
    print("=" * 64)
    print("Введіть клінічні показники пацієнта:\n")

    user_input = {}
    for col, prompt_text, dtype, min_v, max_v in FEATURE_PROMPTS:
        while True:
            raw_val = input(f"• {prompt_text}: ").strip().replace(",", ".")
            try:
                val = dtype(raw_val)
                if not (min_v <= val <= max_v):
                    print(f"  [Помилка] Значення має бути в межах від {min_v} до {max_v}.")
                    continue
                user_input[col] = val
                break
            except ValueError:
                print("  [Помилка] Введіть коректне числове значення.")

    return pd.DataFrame([user_input])


def main():
    if not MODEL_PATH.exists():
        print(f"[Помилка] Файл моделі '{MODEL_PATH}' не знайдено. Спочатку запустіть train_pipeline.py.")
        return

    artifact = joblib.load(MODEL_PATH)
    if isinstance(artifact, dict):
        model_pipeline = artifact.get("pipeline") or artifact.get("model")
        threshold = float(artifact.get("threshold", DEFAULT_THRESHOLD))
    else:
        model_pipeline = artifact
        threshold = DEFAULT_THRESHOLD

    while True:
        patient_df = get_patient_data()
        probability = float(model_pipeline.predict_proba(patient_df)[0][1])

        print("\n" + "-" * 64)
        print(f"Оцінена ймовірність наявності ССЗ: {probability * 100:.1f} % (поріг = {threshold * 100:.1f} %)")
        if probability >= threshold:
            print("ВИСНОВОК: Ризик ССЗ: ВИСОКИЙ (рекомендована консультація кардіолога)")
        else:
            print("ВИСНОВОК: Ризик ССЗ: НИЗЬКИЙ")
        print("-" * 64)

        again = input("\nПеревірити іншого пацієнта? (y/n): ").strip().lower()
        if again != "y":
            break


if __name__ == "__main__":
    main()