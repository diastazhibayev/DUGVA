"""Build the local AGI-Coop experiment report from both saved evaluations. No model inference."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from html import escape
import json
import math
from pathlib import Path
from statistics import mean
from zipfile import ZipFile, ZIP_DEFLATED

from scripts.agi_run import OUT, CLIPS

CAMERAS = {"hover": ("cam3", "Зависание", "119 м"), "escort": ("cam4", "Сопровождение", "70 м")}
SIZES = (960, 1280)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def num(n, digits=0):
    return f"{n:,.{digits}f}".replace(",", " ").replace(".", ",")


def pct(n, d=1, digits=1):
    return f"{num(n * 100 / d, digits)}%" if d else "—"


def table(titles, rows):
    head = "".join(f"<th>{t}</th>" for t in titles)
    body = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def reason(row):
    if row["detected"] != "1":
        return "detector"
    if not row["track_id"]:
        return "track"
    if row["consistent"] != "True":
        return "identity"
    if float(row["error_m"]) > 2:
        return "distance"
    return "pass"


def diagnostics(folder, size, summaries):
    stats = {}
    with (folder / f"observations_{size}.csv").open(encoding="utf8", newline="") as src:
        data = list(csv.DictReader(src))
    for key, (prefix, _, _) in CAMERAS.items():
        rows = [r for r in data if r["clip"].startswith(prefix)]
        summary = summaries[key]
        failures = Counter(reason(r) for r in rows)
        assert failures["pass"] == summary["n_strict"]
        assert len(rows) == summary["n_ref"]
        assert failures["detector"] == summary["n_ref"] - summary["tp_det"]
        assert all((reason(r) == "pass") == (r["strict"] == "1") for r in rows)
        assert len(set((r["clip"], r["frame"], r["ref_id"]) for r in rows)) == len(rows)
        pairs = [r for r in rows if r["track_id"]]
        assert len(pairs) == summary["n_pairs"]
        stats[key] = dict(failures=failures, worst=max(pairs, key=lambda r: float(r["error_m"])),
                          classes={}, thresholds={})
        for cls in ("Car", "Truck"):
            group = [r for r in rows if r["ref_class"] == cls]
            errors = [float(r["error_m"]) for r in group if r["error_m"]]
            stats[key]["classes"][cls] = dict(
                n=len(group), strict=sum(int(r["strict"]) for r in group),
                pairs=len(errors), mean_m=mean(errors) if errors else None,
                over2=sum(e > 2 for e in errors))
        for threshold in (.25, .5, 1, 2):
            stats[key]["thresholds"][str(threshold)] = sum(
                r["strict"] == "1" and float(r["error_m"]) <= threshold for r in rows)
    return stats, data


def common_vehicle(data):
    # A deterministic, illustrative example. Do not select by the smallest error.
    tracks = defaultdict(list)
    first = {(r["source_id"], r["ref_id"]): r for r in data if r["clip"].startswith("cam3")}
    for b in data:
        if not b["clip"].startswith("cam4"):
            continue
        a = first.get((b["source_id"], b["ref_id"]))
        if a and all(r["strict"] == "1" and float(r["speed_mps"] or 0) >= 2 for r in (a, b)):
            tracks[(a["clip"], a["ref_id"], a["track_id"], b["track_id"])].append((a, b))
    longest = []
    for pairs in tracks.values():
        run = []
        for a, b in pairs:
            if run and int(run[-1][0]["frame"]) + 1 != int(a["frame"]):
                run = []
            run.append((a, b))
            if len(run) > len(longest):
                longest = run.copy()
    return longest


def link(base, row, caption, size=960):
    name = ("hi_" if size == 1280 else "") + row["clip"]
    return (f'<a href="{base}/clips/{name}/?frame={int(row["frame"])}'
            f'&amp;track={int(row["track_id"])}">{escape(caption)}</a>')


def radial_errors(folder, base, analysis, results):
    rows = []
    for k, (prefix, title, _) in CAMERAS.items():
        zones = [[], [], []]
        for path in sorted((folder / "evaluated_960").glob(prefix + "_*.json")):
            clip = read(path)
            width, height = clip["width"], clip["height"]
            for frame in clip["frames"]:
                for p in frame["points"]:
                    if p["ref_id"] is None:
                        continue
                    left, top, right, bottom = p["bbox"]
                    r = math.hypot(left + right - width, top + bottom - height) / math.hypot(width, height)
                    zones[min(2, int(r*3))].append((p["error"], p["error_h075"]))
        assert sum(map(len, zones)) == results["cameras"][k]["n_pairs"]
        for label, group in zip(("0–⅓", "⅓–⅔", "⅔–1"), zones):
            standard, raised = zip(*group)
            rows.append([title, label, num(len(group)), num(mean(standard), 3), num(mean(raised), 3),
                         num(sum(e > 2 for e in standard)), num(sum(e > 2 for e in raised))])
    worst = max((v["worst"] for v in analysis.values()), key=lambda r: float(r["error_m"]))
    case = link(base, worst, f'кадр {worst["source_id"]}, эталон №{worst["ref_id"]}')
    return ("""<h2>Что меняется ближе к краю кадра?</h2>
            <p>После просмотра максимальной ошибки я разделил пары основного прогона 960 на три группы.
            За единицу принято расстояние от центра изображения до угла. Положение машины определялось
            по центру рамки трекера.</p>"""
            + table(["Камера", "Радиус", "Пар", "Дорога, м", "+0,75 м", "> 2 м до", "> 2 м после"], rows)
            + f"""<p>Наибольшая ошибка при входе 960 — {case}. При переносе плоскости с дороги на высоту
            0,75 м ошибка для этого наблюдения меняется с {num(float(worst['error_m']),3)} м до
            {num(float(worst['error_h075_m']),3)} м. По мере удаления от центра луч идёт более наклонно,
            и выбор высоты сильнее сказывается на расчётном положении. Состав машин в группах различается.</p>""")


def compare_suppression(folder, base, baseline, example):
    """Report this post-hoc experiment separately from the resolution comparison."""
    alternate = read(folder / "nms_960/summary_960.json")
    expected = {**baseline["settings"], "agnostic_nms": True}
    if alternate["settings"] != expected:
        raise ValueError("NMS experiment changed more than suppression")
    rows = []
    for parent, source, mode in [(folder, baseline, "По классам"),
                                  (folder/"nms_960", alternate, "Общий")]:
        audit = read(parent / "validation.json")
        assert audit["exports_checked"]
        for name, record in audit["runs"]["960"].items():
            assert record["seal"] == source["sha256"][name]
        for k, (prefix, title, _) in CAMERAS.items():
            s = source["cameras"][k]
            assert baseline["cameras"][k]["n_ref"] == s["n_ref"]
            duplicates = sum(item["diagnostics"]["extra_duplicate"]
                             for clip, item in audit["runs"]["960"].items() if clip.startswith(prefix))
            rows.append([title, mode, num(s["n_pred"]-s["n_pairs"]), num(duplicates),
                         pct(s["tp_det"], s["n_det"]), pct(s["tp_det"], s["n_ref"]),
                         pct(s["IDF1"]), s["IDSW"], pct(s["n_strict"], s["n_ref"], 2)])
    caption = ["Камера", "Фильтр", "Без пары", "Из них дубли¹", "Точность", "Полнота", "IDF1", "Смены", "Успех"]
    url = f'{base}/clips/nms_{example["clip"]}/?frame={int(example["frame"])}&amp;ref={int(example["ref_id"])}'
    return ("""<h2>Дополнительный опыт с повторными рамками</h2>
        <p>На части машин YOLO выдал несколько рамок под разными названиями. После просмотра первых
        результатов я повторил прогон 960 с общим подавлением перекрывающихся рамок (Shared NMS).
        Рамки всех четырёх классов конкурируют между собой при том же пороге 0,70.</p>"""
        + table(caption, [rows[i] for i in (0, 2, 1, 3)])
        + f"""<p class="note">¹ Возможный дубль — рамка трекера без пары, которая перекрывает уже
        сопоставленный эталон при IoU от 0,50. Гипотеза появилась на этих данных, поэтому перед
        изменением настроек её стоит проверить на другой сцене.
        <a href="{url}">Посмотреть тот же момент с общим фильтром</a>.</p>""")


def report(folder, port):
    base = f"http://127.0.0.1:{port}"
    results = {s: read(folder / f"summary_{s}.json") for s in SIZES}
    joint = read(folder / "matched_both.json")
    analysis = {}
    for size in SIZES:
        analysis[size], data = diagnostics(folder, size, results[size]["cameras"])
        if size == 960:
            run = common_vehicle(data)
    a, b = run[len(run)//2]
    for k in CAMERAS:
        assert all(results[960]["cameras"][k][field] == results[1280]["cameras"][k][field]
                   for field in ("n_frames", "n_ref"))
    series = [(k, s, results[s]["cameras"][k]) for k in CAMERAS for s in SIZES]
    def tag(k, size):
        return f"{CAMERAS[k][1]} · {size}"
    total = sum(s["n_ref"] for _, size, s in series if size == 960)
    frames = sum(s["n_frames"] for _, size, s in series if size == 960)
    instants = len(set(t for _, ids in CLIPS.values() for t in ids))
    assert frames == sum(len(ids) for _, ids in CLIPS.values())
    with (folder / "summary.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(("group", "imgsz", "frames", "references", "detections", "correct_detections",
                         "tracks_per_frame_summed", "matched", "mean_m", "median_m", "p95_m", "rmse_m",
                         "within_2m_matched", "strict", "moving_ref", "moving_strict", "mean_h075_m",
                         "IDF1", "HOTA", "IDSW"))
        for size in SIZES:
            for key, s in {**results[size]["cameras"], **results[size]["clips"]}.items():
                tr = s.get("tracking", s)
                writer.writerow((key, size, *[s[f] for f in (
                    "n_frames", "n_ref", "n_det", "tp_det", "n_pred", "n_pairs", "mean_m", "median_m",
                    "p95_m", "rmse_m", "within_2m", "n_strict")], s["moving"]["n_ref"],
                    s["moving"]["n_strict"], s["h075"]["mean_m"], tr["IDF1"], tr["HOTA"], tr["IDSW"]))
    output = [STYLE, f"""<header><div class="over">AGI-COOP &nbsp; / &nbsp; 04062026_2 &nbsp; / &nbsp; ПИЛОТНЫЙ ТЕСТ</div>
    <h1>Как точно фреймворк находит автомобили на перекрёстке?</h1>
    <p>Лафейетт, штат Индиана. Два дрона, {num(frames)} снимков 4K за {instants} моментов времени.
    Всего {num(total)} эталонных наблюдений. Одно наблюдение — один автомобиль на одном снимке.
    Одни и те же машины встречаются на обоих ракурсах и в соседних кадрах.</p></header>
    <h2>Результат при входе 960 пикселей</h2><div class="cards">"""]
    for k, (_, title, height) in CAMERAS.items():
        s = results[960]["cameras"][k]
        output.append(f"""<article>{title} · около {height}
        <strong>{pct(s['n_strict'],s['n_ref'])}</strong>{num(s['n_strict'])} из {num(s['n_ref'])} наблюдений
        <div class="meter"><i style="width:{100*s['n_strict']/s['n_ref']:.3f}%"></i></div>
        <div>Средняя ошибка при сопоставлении <b>{num(s['mean_m'],3)} м</b></div></article>""")
    output.append("""</div><p>Успех требует, чтобы детектор и трекер нашли один и тот же эталон, ID соответствовал
    закреплённой за ним траектории, а расстояние до центра эталона не превышало 2 м. Пропуск снижает эту долю.
    Лишние рамки учитываются отдельно в точности детектора и в IDF1.</p>""")
    lost = sum(s["n_ref"] - s["n_strict"] for s in results[960]["cameras"].values())
    position = sum(s["n_valid"] - s["n_strict"] for s in results[960]["cameras"].values())
    output.append(f"""<p><b>Что стоит улучшить в первую очередь?</b>
    Из {num(lost)} неудачных наблюдений только в {position} случаях машина прошла проверки обнаружения
    и ID, но оказалась дальше двух метров от эталона. Основные потери приходятся на сопоставление
    рамок и сохранение ID. Координаты измерены в локальной системе с готовой калибровкой камер.
    Точность GPS по этому опыту оценить нельзя.</p>""")
    output.append(f"""<h2>Посмотреть на одном автомобиле</h2>
    <p>Эталон №{int(a['ref_id'])}, исходный кадр {a['source_id']}. Самый длинный непрерывный отрезок,
    где движущееся авто прошло проверку на обоих ракурсах, длится {len(run)} кадров. Ссылки открывают середину отрезка.
    У камер независимая нумерация треков.</p><div class="links">""")
    for k, r in zip(CAMERAS, (a, b)):
        caption = f"{CAMERAS[k][1]} · ID {r['track_id']} · {num(float(r['error_m']),2)} м"
        output.append(link(base, r, caption))
    output.append("""</div><p class="note">Ссылки работают при запущенном Flight review на порту 8788.
    Кнопка Compare переключает вход модели на том же кадре. Эталон и оценку можно сопоставить на локальной карте.</p>""".replace("8788", str(port)))
    output.append("<h2>Обнаружение и сопровождение</h2>")
    output.append(table(["Режим · px", "Кадры", "Эталоны", "Точность", "Полнота", "IDF1", "HOTA", "Смены ID", "Лишние¹"],
        [[tag(k,size), s["n_frames"], num(s["n_ref"]), pct(s["tp_det"], s["n_det"]), pct(s["tp_det"], s["n_ref"]),
          pct(s["IDF1"]), pct(s["HOTA"]), s["IDSW"], num(s["n_pred"]-s["n_pairs"])] for k,size,s in series]))
    output.append("""<p class="note">Точность — доля сопоставленных рамок YOLO. Полнота — доля найденных эталонов.
    IDF1 характеризует правильность присвоения ID, HOTA учитывает качество обнаружения и связи между кадрами.
    Оба показателя усреднены по фрагментам с равными весами. Смены ID суммируются.
    ¹ Число рамок трекера без пары. В него могут попасть видимые автомобили при недостаточном перекрытии рамок
    или неполной разметке.</p>""")
    output.append("<h2>Насколько точны координаты найденных машин?</h2>")
    output.append(table(["Режим · px", "Пар", "Средняя, м", "Медиана, м", "95-й перц., м", "RMSE, м", "> 2 м", "Максимум, м"],
        [[tag(k,size), num(s["n_pairs"]), *[num(s[field],3) for field in ("mean_m","median_m","p95_m","rmse_m")],
          num(s["n_pairs"]-s["within_2m"]),
          link(base, analysis[size][k]["worst"], num(float(analysis[size][k]["worst"]["error_m"]),3),size)]
         for k,size,s in series]))
    output.append("""<p class="note">Только пары «трекер — эталон» на одном кадре, в том числе при смене ID.
    Ошибка — расстояние между центрами в локальных координатах X и Y. Для 95% пар ошибка не больше значения
    в столбце «95-й перц.». RMSE — корень из средней квадратичной ошибки.
    Нажмите на максимальную ошибку, чтобы увидеть соответствующий кадр.</p>""")
    output.append("<h2>Сколько наблюдений проходит всю проверку?</h2>")
    output.append(table(["Режим · px", "≤ 25 см", "≤ 50 см", "≤ 1 м", "≤ 2 м", "Движение, ≤ 2 м", "Из них успешно"],
        [[tag(k,size), *[pct(v,s["n_ref"]) for v in analysis[size][k]["thresholds"].values()],
          pct(s["moving"]["n_strict"],s["moving"]["n_ref"]),
          f'{num(s["moving"]["n_strict"])} / {num(s["moving"]["n_ref"])}'] for k,size,s in series]))
    output.append("""<p class="note">Знаменатель первых четырёх столбцов — все подходящие эталоны. Последние два
    столбца учитывают только движение от 2 м/с по разметке. Скорость оценена по перемещению в окне ±0,5 с
    при наличии хотя бы 0,5 с последовательных данных.</p>
    <h2>На каком этапе теряются наблюдения?</h2>""")
    output.append(table(["Режим · px", "Без детекции", "Без трека¹", "Другой ID", "Ошибка > 2 м", "Успех", "Всего"],
        [[tag(k,size), *[num(analysis[size][k]["failures"][x]) for x in ("detector", "track", "identity", "distance", "pass")],
          num(s["n_ref"])] for k,size,s in series]))
    output.append(f"""<p class="note">Каждый эталон попадает ровно в одну колонку по первому невыполненному условию.
    ¹ Есть совпадение YOLO, но нет сопоставленной рамки BoT-SORT. Колонка «Другой ID» учитывает
    кадры с несогласованным ID, а не число переходов между ID.</p>
    <p>Пример из первого фрагмента — <a href="{base}/clips/cam3_1/?frame=0&amp;track=2">красная машина, ID 2</a>.
    На кадре 000032 максимальное пересечение рамки трека с эталонной рамкой №40 составляет 0,411 по IoU.
    Машину видно, но при пороге 0,50 эта пара не засчитывается. Включите показ эталонных рамок для сравнения.</p>
    """)
    output.append(compare_suppression(folder, base, results[960], a))
    output.append("<h2>Где общий результат скрывает слабое место?</h2>")
    groups = []
    for k, (prefix, title, _) in CAMERAS.items():
        for cls in ("Car", "Truck"):
            subset = analysis[960][k]["classes"][cls]
            groups.append([title, cls, num(subset["n"]), num(subset["pairs"]),
                           num(subset["mean_m"], 3), num(subset["strict"]), pct(subset["strict"], subset["n"])])
    output.append(table(["Камера", "Эталон", "Наблюдения", "Пар", "Средняя, м", "Успешно", "Доля"], groups))
    output.append(f"""<p>В основной проверке 960 крупные машины получают меньше подходящих треков.
    Во всей демоверсии всего семь уникальных машин категории Truck. В неё также входят автобусы
    и другой крупный транспорт. Размер группы ограничивает выводы. Разделение сделано по типу эталона,
    точность распознавания класса здесь не измеряется.
    <a href="{base}/clips/cam4_4/?frame=106&amp;track=186">Посмотреть крупную машину №970</a>.</p>""")
    output.append("<h2>Два ракурса и два размера входа</h2>")
    output.append(table(["Общие пары 960 и 1280", "Пар", "Средняя 960, м", "Средняя 1280, м", "P95 960, м", "P95 1280, м"],
        [[title, num(joint[prefix]["960"]["n_pairs"]),
          *[num(joint[prefix][str(size)][f],3) for f in ("mean_m","p95_m") for size in SIZES]]
         for prefix,title,_ in CAMERAS.values()]))
    output.append("<p>Здесь сравниваются только совпадения по одному эталону, камере и кадру в обоих запусках. "
                  "Это убирает разницу в составе найденных объектов при сравнении ошибок.</p>")
    for size in SIZES:
        overlap = results[size]["cross_view"]
        output.append(f"""<p><b>{size} px.</b> У двух дронов {num(overlap['n_pairs'])} общих пар «момент — машина».
        Расстояние между двумя оценками одного центра в среднем {num(overlap['mean_m'],3)} м,
        95-й перцентиль {num(overlap['p95_m'],3)} м. Это мера согласия камер. Обе используют одну карту.</p>""")
    output.append("<h2>Чувствительность к высоте точки на автомобиле</h2>")
    output.append(table(["Режим · px", "Дорога, м", "+0,75 м", "P95, дорога", "P95, +0,75 м", "Стало точнее"],
        [[tag(k,size), *[num(g[key],3) for key in ("mean_m","p95_m") for g in (s,s["h075"])],
          pct(s["h075_better"],s["n_pairs"])] for k,size,s in series]))
    output.append("""<p>Центр рамки может находиться выше дороги. Для тех же пар пересчитано пересечение луча с
    плоскостью на 0,75 м выше по оси Z карты. Таблица показывает среднюю ошибку и 95-й перцентиль в метрах.
    Высота фиксирована для всех машин. Проверка не меняет выбор пар и основные метрики.</p>
    """)
    output.append(radial_errors(folder, base, analysis[960], results[960]))
    output.append("<h2>Сравнение фрагментов</h2>")
    clip_rows = []
    for clip, (_, indices) in CLIPS.items():
        for size in SIZES:
            s = results[size]["clips"][clip]
            t = s["tracking"]
            name = ("hi_" if size == 1280 else "") + clip
            title = tag("hover" if clip[3]=="3" else "escort",size)
            clip_rows.append([f'<a href="{base}/clips/{name}/">{title}</a>', f"{indices[0]}–{indices[-1]}",
                              num(s["n_ref"]), pct(s["tp_det"],s["n_ref"]), pct(t["IDF1"]), t["IDSW"],
                              num(s["mean_m"],3), pct(s["n_strict"],s["n_ref"])])
    output.append(table(["Режим · px", "Кадры", "Эталоны", "Полнота", "IDF1", "Смены ID", "Ошибка, м", "Успех ≤ 2 м"],clip_rows))
    output.append("""<h2>Условия и ограничения</h2>
    <p>Для видео использованы YOLO11n с весами VisDrone и BoT-SORT без распознавания внешности,
    порог уверенности 0,30, порог NMS 0,70. Трекер начинал каждый фрагмент заново. Данные поступали
    с частотой 10 Гц. Обработка проходила офлайн на CPU с четырьмя потоками при 960 и тремя при 1280.
    Испытание не измеряет производительность в реальном времени.</p>
    <p>Оценивались автомобили всех четырёх выходных классов вместе. Эталоны Car и Truck получены
    проекцией восьми углов размеченных трёхмерных параллелепипедов. Учитывались целые проекции
    с центром в области разметки. Для прогнозов действует та же область. Машины могут быть частично закрыты.
    Для сопоставления рамок нужно отношение площади пересечения к площади объединения (IoU) от 0,50.
    Детектор оценивается по убыванию уверенности, трекер — с приоритетом совпадений в соседних кадрах.
    Для каждого фрагмента выбрано взаимно однозначное соответствие ID с наибольшим суммарным числом совпадений.
    Для успеха обе ветки должны совпасть с одним эталоном. Внутренняя привязка трекера к конкретной сырой рамке
    YOLO этим условием не проверяется.</p>
    <p><b>Границы вывода.</b> Это открытый демонстрационный набор с одного перекрёстка.
    Для проекции в локальные метры использованы готовые параметры камер и плоскость дороги.
    Авторы калибровали камеры с участием размеченных машин и оценивали дорогу по нижним граням их 3D-рамок.
    Воздушные детекции также помогали при разметке. Результат характеризует согласие с разметкой при такой
    калибровке. Абсолютную точность GPS, работу только по полётным журналам или переносимость на другие
    места и дроны предстоит проверить независимо.</p>
    <footer>Источники &nbsp; <a href="https://arxiv.org/abs/2612.06581">Zhu и др., AGI-Coop</a> ·
    <a href="https://doi.org/10.4231/FDXD-GR37">Данные Purdue</a> · <a href="protocol.md">Протокол</a> ·
    <a href="summary.csv">Сводный CSV</a> · <a href="observations_960.csv">Наблюдения 960</a> ·
    <a href="observations_1280.csv">Наблюдения 1280</a></footer></main></body></html>""")
    (folder / "report.html").write_text("\n".join(output), encoding="utf8")
    meta = dict(analysis=analysis, paired_case=dict(hover=a, escort=b, n_consecutive=len(run)))
    (folder / "diagnostics.json").write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding="utf8")
    with ZipFile(folder / "agi_metrics.zip", "w", ZIP_DEFLATED) as archive:
        for file in ("report.html","diagnostics.json","protocol.md","summary.csv","matched_both.json",
                     "geometry_check.json","summary_960.json","summary_1280.json",
                     "observations_960.csv","observations_1280.csv","validation.json",
                     "nms_960/summary_960.json","nms_960/observations_960.csv","nms_960/validation.json"):
            archive.write(folder / file, file)
    print("Report", folder / "report.html", "shared example", a["ref_id"], a["source_id"], len(run))


STYLE = """<!doctype html><html lang="ru"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AGI-Coop · Результаты испытания</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#162f39;background:#f3f6f6;font:16px/1.57 system-ui, sans-serif}
main{background:white;margin:24px auto;max-width:1060px;padding:clamp(18px,4vw,52px);border-radius:14px}
h1,h2{letter-spacing:-.03em;line-height:1.2}h1{font-size:clamp(28px,4vw,43px);margin:16px 0;max-width:830px}
h2{font-size:clamp(21px,3vw,25px);margin:36px 0 14px}p{max-width:880px;margin:12px 0}
.over{color:#12645b;font-size:13px;font-weight:700;letter-spacing:.08em}
.cards{display:grid;gap:15px;grid-template-columns:repeat(auto-fit,minmax(min(100%,310px),1fr))}
article{background:#e7f5ef;color:#115449;padding:20px 24px;border-radius:12px;font-variant-numeric:tabular-nums}
article+article{background:#ecf2fb;color:#204e8d}strong{font-size:42px;display:block;line-height:1.4}
.meter{background:#fff;height:7px;border-radius:7px;margin:16px 0}.meter i{display:block;background:currentColor;border-radius:7px;height:100%}
a{color:#005f75;font-weight:600;text-underline-offset:3px}.links{display:flex;gap:10px;flex-wrap:wrap}
.links a{background:#164652;border-radius:8px;color:#fff;padding:10px 16px;text-decoration:none}
a:hover{color:#ae4515}.links a:hover{background:#17675f}
.scroll{overflow-x:auto}.note,footer{font-size:14px;color:#415b65}table{width:100%;font-size:14px;border-collapse:collapse;
font-variant-numeric:tabular-nums;white-space:nowrap}td,th{text-align:right;padding:9px;border-bottom:1px solid #dae3e7}
td:first-child,th:first-child{text-align:left}th{background:#edf3f5;font-size:13px}
tr:nth-child(even){background:#f7f9fa}tr:hover{background:#ecf7f1}
footer{margin-top:30px;padding:20px 0 0;border-top:1px solid #dae3e7}
@media(max-width:680px){main{margin:0;border-radius:0}body{font-size:15px}}
@media print{body,main{margin:0;padding:0;background:white}h2{break-after:avoid}.scroll{overflow:visible}
table,article{break-inside:avoid}th,td{font-size:9px;padding:3px}}
</style></head><body><main>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8788)
    report(OUT, parser.parse_args().port)
