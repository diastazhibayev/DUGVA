"""Build a standalone, local comparison from experiment_quality.py output."""

import argparse
import json
from pathlib import Path


RESULTS = Path(__file__).resolve().parent / "results"


def build(source: Path, output: Path) -> None:
    data = json.loads(source.read_text(encoding="utf-8"))
    # Keep every run separate. Paired comparisons use only the recorded intersections.
    payload = {"results": data["results"], "paired": data.get("paired", {}), "audit": {}}
    audit_path = source.with_name("quality_audit.json")
    if audit_path.is_file():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))["results"]
        for size in ("960", "1280"):
            keys = (size, size + "_shared_nms")
            if not all(tag in audit and tag in payload["results"] for tag in keys):
                continue
            for tag in keys:
                for scope, row in payload["results"][tag].items():
                    score = audit[tag][scope]
                    if (score["eligible"], score["matches"], score["unmatched"], score["strict_road_2m"]) != (
                        row["eligible"], row["matched"], row["unmatched"], row["raw"]["pass_2m"]
                    ):
                        raise ValueError(f"Audit and geolocation results disagree for {tag}/{scope}")
                payload["audit"][tag] = audit[tag]
    for tag, groups in payload["results"].items():
        for key, group in groups.items():
            if group["matched"] + group["unmatched"] + group["unscored"] != group["output_boxes"]:
                raise ValueError(f"Inconsistent observation counts for {tag}/{key}")
            for layer in ("raw", "raised", "refined", "limited"):
                if layer == "limited" and layer not in group:
                    continue
                if group[layer]["all"]["matched"] != group["matched"]:
                    raise ValueError(f"Different matched denominators for {tag}/{key}/{layer}")
                for subset in ("all", "moving"):
                    for count in ("matched", "steps", "eligible"):
                        if group[layer][subset].get(count) != group["raw"][subset].get(count):
                            raise ValueError(f"Inconsistent {count} for {tag}/{key}/{layer}/{subset}")
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    output.write_text(PAGE.replace("__DATA__", encoded), encoding="utf-8")


PAGE = r"""<!doctype html>
<html lang="ru">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Геолокация автомобилей · AGI-Coop</title>
<style>
*{box-sizing:border-box}
:root{--ink:#112f44;--muted:#4c6373;--edge:#d7e1e5;--good:#00715b;--bad:#ae3e19;--soft:#e9f4f2}
body{margin:0;background:#f4f7f8;color:var(--ink);font:15px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1090px,94%);margin:32px auto 48px}
h1,h2,p{margin:0}h1{font-size:clamp(24px,4vw,36px);letter-spacing:-.035em;line-height:1.14}
h2,summary{font-size:19px;font-weight:680;line-height:1.3;letter-spacing:-.02em}
.brand{font-weight:750;font-size:12px;letter-spacing:.115em;text-transform:uppercase;color:var(--good);margin-bottom:8px}
p,li{color:var(--muted)}p{margin-top:8px}
form,section,details{background:white;border:1px solid var(--edge);border-radius:14px;padding:20px;margin:16px 0}
form{display:grid;grid-template-columns:1.1fr 1.35fr 1.85fr 1fr .8fr 1.7fr;gap:12px}
label{font-weight:600;color:var(--muted);font-size:13px;min-width:0}
select{display:block;font:inherit;font-size:14px;width:100%;margin-top:6px;min-height:42px;border:1px solid #b9cbd1;border-radius:7px;padding:6px;background:white;color:var(--ink)}
:focus-visible{outline:3px solid #058b84;outline-offset:3px}
.banner{background:#14384d;border:none;color:white;padding:22px}
.banner p{color:#d6e4ea}.banner h2{font-size:16px;font-weight:500}
.metrics{display:grid;grid-template-columns:repeat(3,1fr);gap:22px;margin:12px 0}
.metrics div+div{border-left:1px solid #527185;padding-left:22px}
.metrics strong{display:block;font-size:30px;line-height:1.35}
.metrics .good{color:#86ead0}.metrics .bad{color:#ffb596}
.good{color:var(--good)}.bad{color:var(--bad)}
table{width:100%;border-collapse:collapse;margin-top:14px;text-align:right}
th,td{padding:10px 9px;border-bottom:1px solid var(--edge)}
th{text-align:inherit;font-weight:600}thead{color:var(--muted);font-size:13px}
tbody th{font-weight:450}tr>:first-child{text-align:left;padding-left:0}
tr>:last-child{padding-right:0}td{white-space:nowrap}
.quality tr>:nth-child(4){background-color:var(--soft);font-weight:650}
@media(min-width:701px){.quality thead th:not(:first-child):not(:last-child){width:17%}}
.bar{background:linear-gradient(to right,#8ab3bd 0 var(--width),#e5ecee var(--width) 100%) left bottom/100% 3px no-repeat}
.quality tr>:nth-child(4).bar{background-image:linear-gradient(to right,#228973 0 var(--width),#deebe9 var(--width) 100%)}
.note,footer{font-size:13px;color:var(--muted)}summary{cursor:pointer}
ul{padding-left:20px;margin-bottom:0}li+li{margin-top:6px}
#pair p+p{margin-top:12px}
@media(max-width:1060px){
 form{grid-template-columns:repeat(4,1fr)}
 .scope,.layer{grid-row:1;grid-column:span 2}
 .metrics{gap:10px}.metrics div+div{padding-left:12px}
}
@media(max-width:700px){
 body{font-size:14px}main{margin:18px auto}
 form,section,details{padding:14px;margin:12px 0}
 form{grid-template-columns:1fr 1fr;gap:8px}select{font-size:13px}
 .layer{grid-row:auto}
 .metrics{grid-template-columns:1fr;gap:6px}
 .metrics div{display:flex;align-items:center;justify-content:space-between;gap:8px}
 .metrics div+div{border-left:none;border-top:1px solid #527185;padding:5px 0 0}
 .metrics strong{font-size:22px;order:2;white-space:nowrap}
 table,tbody{display:block}thead{position:absolute;clip-path:inset(100%);height:1px;width:1px;overflow:hidden}
 tbody tr{display:block;margin-top:12px}tbody th{display:block;font-weight:650}
 tbody td{display:flex;justify-content:space-between;gap:5px}
 td:before{content:attr(data-title);white-space:normal;text-align:left;color:var(--muted);font-weight:450}
 td,th,tr>:first-child,tr>:last-child{padding:5px 3px}
}
@media print{body{background:white}main{margin:0;width:100%}section,details{break-inside:avoid}.banner{print-color-adjust:exact}}
</style>
<main>
<header>
<div class="brand">AGI-Coop · Проверка на видеозаписях</div>
<h1>Геолокация автомобилей</h1>
<p>Как меняются точность координат и устойчивость траекторий после поправки на высоту и сглаживания?</p>
</header>
<form id="filters">
<label>Вход детектора<select id="size"><option value="960">960 пикс.</option><option value="1280">1280 пикс.</option></select></label>
<label>Подавление рамок<select id="mode"><option value="">По классам</option><option value="_shared_nms">Общее</option></select></label>
<label class="scope">Записи<select id="scope">
<optgroup label="Диагностика · клипы 3 и 4">
<option value="later">Поздние · обе камеры</option>
<option value="later_cam3">Поздние · Hover</option>
<option value="later_cam4">Поздние · Escort</option></optgroup>
<optgroup label="Разработка · клипы 1 и 2">
<option value="development">Разработка · обе камеры</option>
<option value="development_cam3">Разработка · Hover</option>
<option value="development_cam4">Разработка · Escort</option></optgroup>
<optgroup label="Отдельные клипы">
<option>cam3_1</option><option>cam3_2</option><option>cam3_3</option><option>cam3_4</option>
<option>cam4_2</option><option>cam4_3</option><option>cam4_4</option>
</optgroup></select></label>
<label>Автомобили<select id="group"><option value="all">Все</option><option value="moving">От 2 м/с</option></select></label>
<label>Допуск<select id="limit"><option value="0.5">0,5 м</option><option value="1">1 м</option><option value="2">2 м</option></select></label>
<label class="layer">Перед сглаживанием<select id="layer"><option value="refined">Полная поправка</option><option value="limited">Предел 0,25 м</option></select></label>
</form>
<section class="banner" aria-live="polite">
<h2 id="headline"></h2>
<div class="metrics" id="deltas"></div>
<p id="verdict"></p>
</section>
<section id="vision" hidden>
<h2>Детекция и трекинг</h2>
<p id="visionSummary"></p>
<div id="visionTable"></div>
<p class="note">Детекции сопоставляются с эталонами в области оценки при перекрытии рамок (IoU) от 0,5. FP — детекции без пары. Среди них могут быть реальные автомобили без подходящей разметки. FN — эталонные рамки без детекции. Дубли считаются на выходе трекера. У такой рамки нет пары, её лучший эталон по IoU уже занят другим треком, а перекрытие достигает 0,5 или выше.</p>
<p class="note">IDSW показывает, сколько раз трекер сменил идентификатор одного автомобиля. HOTA учитывает и обнаружение, и связь наблюдений между кадрами. IDF1 оценивает сохранение идентичности. Для HOTA и IDF1 выше значит лучше. Эти две оценки усреднены по клипам с одинаковым весом, остальные значения суммируются.</p>
</section>
<section>
<h2>Точность и устойчивость</h2>
<p id="denominator"></p>
<div id="quality" class="quality"></div>
<p class="note">Исходная проекция (raw) использует поверхность дороги. Поправка на высоту (raised) поднимает её на 0,75 м. <span id="layerNote"></span> Сопоставления одинаковые, скрытые рамки тоже учтены. Длина полосы пропорциональна ошибке в пределах строки.</p>
<p class="note">RMSE — среднеквадратическая ошибка. P95 — уровень, который не превышают около 95 % ошибок. Шаг измеряет перемещение за 0,1 с для одной и той же пары трека и эталона. В таблице показана длина разности векторов перемещения. Порог ошибки шага всегда равен 0,5 м.</p>
</section>
<section>
<h2>Сколько наблюдений прошло проверку</h2>
<p id="misses"></p>
<div id="success" class="quality"></div>
<p class="note" id="criterion"></p>
</section>
<section>
<h2>Какие рамки скроет маска</h2>
<p>Сводка по всем скоростям. Маска скрывает только рамки с отметкой review_flag — короткие треки с низкой уверенностью и возможные дубли. Отдельный фильтр по краю кадра выключен. Сопоставления и исходные координаты сохраняются.</p>
<div id="mask"></div>
<p class="note" id="maskNote"></p>
</section>
<details id="paired" hidden>
<summary>Сравнение режимов подавления рамок с полной поправкой (refined)</summary>
<div id="pair"></div>
</details>
<details open>
<summary>Границы эксперимента</summary>
<ul>
<li>Один перекрёсток и две камеры. Hover соответствует cam3, Escort — cam4. Ракурсы частично перекрываются. Одна машина может дать несколько наблюдений на разных кадрах и камерах.</li>
<li>Клипы 1 и 2 использовали при разработке. Клипы 3 и 4 уже изучали, поэтому они дают диагностическую оценку. Высоту выбрали после сравнения вариантов. При калибровке камер авторы AGI-Coop использовали разметку автомобилей. Для независимой проверки абсолютных координат нужен отдельный эталон.</li>
<li>Сглаживание использует до четырёх следующих кадров, то есть до 0,4 с при 10 кадрах в секунду. Маска учитывает весь клип. Результаты относятся к обработке записи.</li>
<li>Подавление пересекающихся рамок (NMS) выполняется отдельно в каждом классе или сразу по всем классам. У каждого запуска свои треки. Суммировать результаты разных запусков нельзя.</li>
</ul>
</details>
<footer>Данные — quality_combined.json<span id="auditSource" hidden> и quality_audit.json</span> · AGI-Coop Demo · Координаты в локальной системе, метры</footer>
</main>
<script type="application/json" id="data">__DATA__</script>
<script>
'use strict';
const $ = id => document.getElementById(id);
const {results, paired, audit} = JSON.parse($('data').textContent);
const fmt = [0,1,2,3,4,5].map(n=>new Intl.NumberFormat('ru-RU',{minimumFractionDigits:n,maximumFractionDigits:n}));
const f = (n,d=0) => n==null?'—':fmt[d].format(n);
const share = (n,total) => total?f(100*n/total,2)+' %':'—';
function change(a,b,d=0,less=true,unit=''){
  if(a==null||b==null)return '—';
  const delta=b-a, color=delta===0?'':(delta<0)===less?'good':'bad';
  const number=(delta===0?'':delta<0?'−':'+')+(delta&&Math.abs(delta)<10**-d?' < '+f(10**-d,d):f(Math.abs(delta),d));
  return '<b class="'+color+'">'+number+unit+'</b>';
}
function table(target, headings, rows){
  $(target).innerHTML='<table><thead><tr>'+headings.map(v=>'<th scope="col">'+v+'</th>').join('')+
    '</tr></thead><tbody>'+rows.map(([title,...cells])=>'<tr><th scope="row">'+title+'</th>'+
    cells.map((v,i)=>'<td data-title="'+headings[i+1]+'">'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
}
function compareVision(size,key){
  const base=audit[size]?.[key], shared=audit[size+'_shared_nms']?.[key];
  $('vision').hidden=$('auditSource').hidden=!(base&&shared);
  if(!base||!shared)return;
  $('visionSummary').textContent='Два режима подавления рамок при входе '+size+' пикселей. Включены все скорости. Кадров — '+
    f(base.frames)+', эталонных наблюдений — '+f(base.eligible)+'. Допуск по координатам, сглаживание и маска на эти оценки не влияют.';
  const counts=[
    ['Лишние детекции (FP)','detector_fp'],['Пропуски детектора (FN)','detector_fn'],
    ['Дубли рамок трекера','duplicate'],['Из них с разными классами','duplicate_other_class'],
    ['Смены идентификатора (IDSW)','id_switches']
  ].map(([name,k])=>[name,f(base[k]),f(shared[k]),change(base[k],shared[k])]);
  const rates=['hota','idf1'].map(k=>[k.toUpperCase(),share(base[k],1),share(shared[k],1),
    change(100*base[k],100*shared[k],2,false,' п. п.')]);
  table('visionTable',['Показатель','По классам','Общее','Изменение при общем подавлении'],[...counts,...rates]);
}
function compareNms(size,key,pass,limit){
  const q=paired[size]?.[key];
  $('paired').hidden=!q;
  if(!q)return;
  const x=q.refined[pass], m=q.matched;
  $('pair').innerHTML='<p>Отдельное сравнение при '+size+' пикселях по всем скоростям. Сопоставили одни и те же эталонные наблюдения по клипу, кадру и автомобилю. В обоих запусках использовали полную поправку и сглаживание (refined). Ограничение 0,25 м и маска выключены.</p>'+
    '<div id="pairs"></div><p id="comparison"></p>';
  table('pairs',['Результат','В обоих','Только по классам','Только общее','Ни в одном'],
    [['Сопоставлено',m],['Успех при '+limit,x]].map(([label,v])=>[label,...[v.both,v.only_base,v.only_shared,v.neither].map(n=>f(n))]));
  const common=q.refined.common_matched;
  $('comparison').textContent='Изменение числа успехов при общем подавлении — '+(x.only_shared>x.only_base?'+':'')+f(x.only_shared-x.only_base)+
    ' из '+f(q.eligible)+'. Для общих пар ('+f(common.n)+') RMSE равна '+f(common.base_rmse_m,5)+' м при подавлении по классам и '+f(common.shared_rmse_m,5)+' м при общем подавлении.';
}
function render(){
  const size=$('size').value;
  for(const o of $('mode').options)o.disabled=!results[size+o.value];
  if(!results[size+$('mode').value])$('mode').value='';
  const key=$('scope').value, row=results[size+$('mode').value][key];
  $('layer').options[1].disabled=!row.limited;
  if(!row.limited)$('layer').value='refined';
  const layers=['raw','raised',$('layer').value], limited=layers[2]==='limited';
  const columns=['Исходная','+0,75 м',limited?'Сглаживание с пределом 0,25 м':'Сглаживание с полной поправкой','Изменение к исходной'];
  $('headline').textContent=(limited?'Поправка до 0,25 м':'Полная поправка')+' и сглаживание по сравнению с исходной проекцией';
  $('layerNote').textContent=limited?
    'В третьем столбце (limited) горизонтальное смещение от исходной проекции ограничили величиной 0,25 м перед сглаживанием. Предел относится только к поправке на высоту. После сглаживания итоговое смещение может быть больше.':
    'В третьем столбце (refined) сглаживание применили после полной поправки на высоту.';
  const pass='pass_'+$('limit').value+'m', visible='visible_'+pass, limit=$('limit').selectedOptions[0].text;
  const group=$('group').value, moving=group==='moving';
  const stats=layers.map(k=>row[k][group]), counts=layers.map(k=>moving?row[k].moving:row[k]);
  const raw=stats[0], last=stats[2], total=raw.eligible??(moving?row.moving_eligible:row.eligible);
  const wins=counts.map(x=>x[pass]), known=total!=null&&wins.every(Number.isFinite);
  const cards=[
    ['RMSE координат',change(raw.rmse_m,last.rmse_m,3,true,' м')],
    ['Ошибки шага свыше 0,5 м',change(raw.step_over_half_m,last.step_over_half_m)],
    ['Успехи при допуске '+limit,known?change(wins[0],wins[2],0,false):'—']
  ];
  $('deltas').innerHTML=cards.map(([title,value])=>'<div><strong>'+value+'</strong>'+title+'</div>').join('');
  const direction=last.rmse_m<raw.rmse_m?'снизилась':last.rmse_m>raw.rmse_m?'выросла':'не изменилась';
  const success= wins[2]>wins[0]?'выросло':wins[2]<wins[0]?'снизилось':'не изменилось';
  $('verdict').textContent=known?'Среднеквадратическая ошибка '+direction+' с '+f(raw.rmse_m,3)+' до '+f(last.rmse_m,3)+' м. При допуске '+limit+' число успешных наблюдений '+success+
     ' ('+f(wins[0])+' → '+f(wins[2])+').':'В этой версии данных для движущихся машин сохранены только ошибки координат и перемещения.';
  $('denominator').textContent='Сопоставлено наблюдений — '+f(raw.matched)+'. Проверено шагов — '+f(raw.steps)+'.'+
    (moving?' Для каждого шага скорость эталона на обоих концах должна быть не ниже 2 м/с.':'');
  const metrics=[['RMSE координат, м','rmse_m'],['P95 ошибки координат, м','p95_m'],['P95 ошибки шага, м','step_p95_m'],['Шаги с ошибкой свыше 0,5 м','step_over_half_m',0]];
  table('quality',['Показатель',...columns],metrics.map(([label,k,d=3])=>[label,...stats.map(s=>f(s[k],d)),change(raw[k],last[k],d)]));
  document.querySelectorAll('#quality tbody tr').forEach((tr,i)=>{
    const values=stats.map(s=>s[metrics[i][1]]), max=Math.max(...values);
    if(max>0)values.forEach((v,j)=>{
      tr.cells[j+1].classList.add('bar');
      tr.cells[j+1].style.setProperty('--width',100*v/max+'%');
    });
  });
  $('success').parentElement.hidden=!known;
  if(known){
    const shown=counts.map(x=>x[visible]);
    $('misses').textContent='Эталонных наблюдений — '+f(total)+'. Без пары осталось '+f(total-raw.matched)+' ('+share(total-raw.matched,total)+'). Пропуски входят в знаменатель доли успехов.';
    const line=(title,values,rate=false)=>[title,...values.map(x=>rate?share(x,total):f(x)),rate?
      change(100*values[0]/total,100*values[2]/total,2,false,' п. п.'):change(values[0],values[2],0,false)];
    table('success',['При допуске '+limit,...columns],[line('Успехи',wins),line('Доля успехов',wins,true),
      line('Видно после маски',shown),line('Доля после маски',shown,true)]);
    $('criterion').textContent='Успех требует совпадения детекции и трека с эталоном, согласованного идентификатора и ошибки координат не более '+limit+
      '. Число успешных наблюдений, скрытых маской после сглаживания, — '+f(wins[2]-shown[2])+'.';
  }
  const mask=[['Без пары',row.unmatched,row.hidden_unmatched],['С парой',row.matched,row.hidden_matched],
              ['Вне оценки',row.unscored,row.hidden_unscored],['Все рамки',row.output_boxes,row.flagged_all]];
  table('mask',['Рамки','До маски','Скрыто','Осталось','Доля скрытых'],
    mask.map(([label,n,h])=>[label,f(n),f(h),h==null?'—':f(n-h),h==null?'—':share(h,n)]));
  $('maskNote').textContent='Отсутствие пары само по себе не доказывает ложную детекцию. У рамок вне оценки нет решения о совпадении с эталоном.'+
    (row.flagged_all==null?' Прочерк означает, что в исходной сводке нет данных.':'');
  compareVision(size,key);
  compareNms(size,key,pass,limit);
}
$('filters').addEventListener('change',render);
if(results['1280_shared_nms']){
  $('size').value='1280';
  $('mode').value='_shared_nms';
}
render();
</script>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RESULTS / "quality_combined.json")
    parser.add_argument("--output", type=Path, default=RESULTS / "quality_report.html")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must differ")
    build(args.input, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
