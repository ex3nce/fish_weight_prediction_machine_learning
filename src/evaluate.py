"""Оценка сохранённой модели и формирование отчёта."""
import json

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .regression import CONFIG, FEATURES, OUT, ROOT, SOURCE, add_volume, bootstrap_mae, load_data, make_model, metrics

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plots(frame, folder, label):
    paths = []
    x, y = frame.actual_g, frame.predicted_g
    for name in ["residuals", "predictions"]:
        fig, ax = plt.subplots(figsize=(6, 4))
        if name == "residuals":
            ax.scatter(x, frame.residual_g)
            ax.axhline(0, color="grey", linestyle="--")
            ax.set(ylabel="Остаток, г", title=f"{label} — остатки")
        else:
            ax.scatter(x, y)
            bounds = [min(x.min(), y.min()), max(x.max(), y.max())]
            ax.plot(bounds, bounds, "--", color="grey")
            ax.set(ylabel="Прогноз, г", title=f"{label} — прогноз и факт")
        ax.set(xlabel="Фактическая масса, г")
        fig.tight_layout()
        path = folder / f"{label}-{name}.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        paths.append(path)
    return paths


def markdown(frame):
    headers = [str(x) for x in frame.columns]
    def row(values):
        return "| " + " | ".join(f"{x:.3f}" if isinstance(x, float) else str(x) for x in values) + " |"
    return "\n".join([row(headers), row(["---"] * len(headers)),
                      *(row(r) for r in frame.itertuples(index=False, name=None))])


def write_report(data, excluded, checksum, manifest, table, winner, pred, e1, folds, Xtr, ytr, commit):
    reports = ROOT / "reports"
    models = ROOT / "models"
    reports.mkdir(exist_ok=True)
    models.mkdir(exist_ok=True)
    results = table.loc[table.experiment.ne("CV")].set_index("experiment").loc[list(("E0","E1","E2","E3","E4"))].reset_index()
    ci = bootstrap_mae(pred)
    worst = pred.nlargest(5, "absolute_error").drop(columns=["group_id"]).reset_index()
    by_species = pred.groupby("Species").absolute_error.agg(n="size", MAE="mean").reset_index()
    lengths = pd.cut(pred.Length3, [-np.inf, 30, np.inf], labels=["≤30 см", ">30 см"])
    by_length = pred.groupby(lengths, observed=True).absolute_error.agg(n="size", MAE="mean").reset_index()
    bins = pd.cut(e1.actual_g, [-np.inf, 300, np.inf], labels=["≤300 г", ">300 г"])
    spread = e1.groupby(bins, observed=True).residual_g.agg(n="size", mean="mean", std="std").reset_index()
    # Сравниваем разброс коэффициентов Ridge при одинаковом масштабе входов.
    alpha = float(results.loc[results.experiment.eq("E2"), "candidate"].iloc[0].removeprefix("E2-alpha-"))
    coefficients = {}
    for volume in (False, True):
        folds_coefs = []
        for fit, _ in folds:
            pipeline = make_model(Ridge(alpha=alpha), FEATURES, volume=volume).fit(Xtr.iloc[fit], ytr.iloc[fit])
            folds_coefs.append(pipeline.named_steps["regressor"].coef_[:5])
        coefficients["с объёмом" if volume else "без объёма"] = np.std(folds_coefs, axis=0, ddof=1)
    coef_table = pd.DataFrame({"Признак": FEATURES[1:], **coefficients})
    volume_corr = add_volume(Xtr).select_dtypes("number").corr().Volume.drop("Volume")
    volume_corr = volume_corr.rename_axis("Размер").reset_index(name="r")
    invalid = int((~np.isfinite(pred.predicted_g) | (pred.predicted_g <= 0)).sum())
    outside = int((pred.predicted_g > 2000).sum())
    row = results.set_index("experiment").loc[winner]
    cols = ["experiment", "candidate", "cv_mae", "cv_mae_std", "test_mae", "test_mse", "test_r2"]
    report = f"""# Лабораторная №2 — прогноз массы рыбы

Владислав Р., группа 22205. Ветка `lab/02-regression`.

## Данные и разбиение

Источник — [репозиторий задания]({SOURCE}), коммит `{CONFIG['source_commit']}`.
Использован `fish_participant.csv`, SHA256 `{checksum}`. Масса в граммах, размеры в см.
Из демонстрационного holdout все 28 геометрий уже встречаются в participant, поэтому его не оценивали.
По правилу положительной конечной массы исключены строки {excluded}. Индексы с нуля.
Из {len(data)} пригодных строк {manifest.split.eq('train').sum()} оставлены для обучения, {len(pred)} — для теста.
Рыбы одного вида с близкими размерами (до 0,1 см по каждому размеру) сгруппированы без учёта массы.
Тест выделен с seed=42. Внутри обучения — 5 групповых блоков CV. Обработка обучалась заново в каждом блоке.
Разбиение сохраняется в `runs/lab02/split.csv` и приложено к запускам MLflow.

## Эксперименты

E0 — средняя масса. E1 — OLS: вариант источника с log размеров и массы, обычная регрессия и log1p массы.
Исходное удаление строки 13 не повторялось: она имеет положительные согласованные измерения.
После логарифмов прогноз переведён обратно в граммы. E2 — Ridge, пять значений alpha.
E3 — случайный лес, 150 деревьев, три глубины. E4 — тот же Ridge и тот же alpha, добавлен объём.
В каждом из пяти проходов CV заново настраивали обработку и обучали модель на четырёх блоках.
Ошибку считали на пятом. По среднему MAE выбрали настройки, затем обучили выбранный вариант
каждого эксперимента на всех обучающих строках и проверили на одном отложенном тесте.

{markdown(results[cols])}

По среднему MAE на CV выбрана **{winner}** ({row.candidate}) с ошибкой **{row.cv_mae:.1f} г**.
На тесте наименьший MAE у **{results.loc[results.test_mae.idxmin(), 'experiment']}**
({results.test_mae.min():.1f} г). Выбор модели был зафиксирован до теста.
`cv_mae_std` показывает разброс MAE между блоками. MAE — средний абсолютный промах в граммах.
MSE измеряется в г² и сильнее учитывает крупные промахи. R² сравнивает квадраты ошибок
с прогнозом средней массы оцениваемой выборки.
Средние и разбросы всех метрик CV есть в [экспорте MLflow](lab02-mlflow.json).

## Линейная модель и признаки

Остаток — факт минус прогноз. У E1 по CV получились следующие средние остатки и разброс.

{markdown(spread)}

У рыб тяжелее 300 г разброс остатков составил {spread.iloc[-1]['std']:.1f} г,
у остальных — {spread.iloc[0]['std']:.1f} г. На тяжёлых рыбах ошибки сильнее различались по величине.

Корреляция Length1 и Length2 на обучении — {Xtr.Length1.corr(Xtr.Length2):.4f}.
[График остатков E1 по CV](lab02-figures/E1-CV-residuals.png).
Ниже — связь объёма с исходными размерами и разброс коэффициентов Ridge по блокам CV.
Коэффициенты относятся к масштабированным признакам.

{markdown(volume_corr)}

Объём тесно связан с исходными размерами, поскольку рассчитывается из трёх из них.

{markdown(coef_table)}

После добавления объёма разброс коэффициентов снизился у
{int((coef_table['с объёмом'] < coef_table['без объёма']).sum())} из пяти размеров.

В E2 и E4 использовали один и тот же Ridge с одинаковым `alpha`.
Добавление объёма изменило MAE на CV с {results.iloc[2].cv_mae:.1f} до {results.iloc[4].cv_mae:.1f} г.
На тесте MAE изменился с {results.iloc[2].test_mae:.1f} до {results.iloc[4].test_mae:.1f} г,
а MSE — с {results.iloc[2].test_mse:.1f} до {results.iloc[4].test_mse:.1f} г².
MAE снизился, а метрика, которая сильнее учитывает крупные ошибки, выросла.

## Ошибки выбранной модели

![Остатки](lab02-figures/{winner}-residuals.png)

Остаток — фактическая масса минус прогноз. Точки ниже нуля означают завышение массы.

![Прогноз и факт](lab02-figures/{winner}-predictions.png)

Пунктир показывает точный прогноз. Точки выше диагонали — завышенные прогнозы.

Пять крупнейших промахов:

{markdown(worst)}

Самый большой промах у записи {worst.iloc[0].row_id} ({worst.iloc[0].Species}).
Фактическая масса — {worst.iloc[0].actual_g:.0f} г, прогноз — {worst.iloc[0].predicted_g:.1f} г.
Остаток {worst.iloc[0].residual_g:+.1f} г показывает направление ошибки.

MAE по видам:

{markdown(by_species)}

MAE по виду стоит читать вместе с числом рыб `n`. У щуки две записи в тесте,
поэтому один крупный промах может заметно изменить среднее.

MAE по длине:

{markdown(by_length)}

У рыб длиннее 30 см средняя абсолютная ошибка выше. Их средний остаток отрицательный,
то есть на этом тесте модель в среднем завышала их массу.

На тесте неположительных или неконечных прогнозов — {invalid}, выше учебной границы 2000 г — {outside}.
Для рыб длиннее 30 см средний остаток {pred.loc[pred.Length3.gt(30), 'residual_g'].mean():+.1f} г,
для остальных — {pred.loc[pred.Length3.le(30), 'residual_g'].mean():+.1f} г.
По единичной записи нельзя установить причину. Следующий эксперимент — добавить взаимодействие вида
и объёма в линейную модель. Ожидание: меньше MAE по крупным рыбам на CV. Для новой итоговой оценки нужны свежие данные.

## Дополнительное задание

95% бутстрэп-интервал для MAE — **{ci[0]:.1f}–{ci[1]:.1f} г**.
Пересчитали MAE в 2000 повторных выборках тестовых групп. Интервал показывает,
насколько оценка средней ошибки зависит от состава теста. Он относится к MAE модели в целом.

## Воспроизведение

Команды есть в README. Коммит запуска: `{commit}`.
Codex помог подготовить код и документацию. Результаты получены запуском скриптов и проверены тестами.
"""
    (reports / "lab02-report.md").write_text(report, encoding="utf-8")
    figures = reports / "lab02-figures"
    figures.mkdir(exist_ok=True)
    plots(pred, figures, winner)
    plots(e1, figures, "E1-CV")
    card = f"""# Паспорт модели FishGrow

- Модель: {row.candidate}. Выбрана по минимальному среднему MAE на CV.
- Назначение: оценка массы рыбы в граммах по виду и размерам.
- Вход: Species, Length1–Length3, Height, Width. Размеры в сантиметрах.
- На тесте: MAE {row.test_mae:.1f} г, MSE {row.test_mse:.1f} г², R² {row.test_r2:.3f}.
- Ограничения: небольшая выборка, редкие виды и крайние размеры требуют дополнительной проверки.
  Неизвестный вид обрабатывается технически, но качество для него не проверено.
- Файл: `runs/lab02/model.joblib`. Предобработка сохранена вместе с моделью.
  Загружать следует только собственный файл или файл из доверенного источника.
- Источник, разбиение и ошибки описаны в `reports/lab02-report.md`.
"""
    (models / "model-card.md").write_text(card, encoding="utf-8")


def main():
    data, _, checksum = load_data()
    selection = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
    if selection["sha256"] != checksum:
        raise ValueError("CSV отличается от версии, использованной при обучении")
    index = pd.read_csv(OUT / "split.csv")
    test = data.loc[index.loc[index.split.eq("test"), "row_id"]]
    model = joblib.load(OUT / "model.joblib")
    print(json.dumps(metrics(test.Weight, model.predict(test[FEATURES])), indent=2))


if __name__ == "__main__":
    main()
