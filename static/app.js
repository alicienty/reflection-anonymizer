'use strict';
const $ = id => document.getElementById(id);
const labels = {PERSON:'ИМЯ',PHONE:'ТЕЛЕФОН',ORG:'ОРГАНИЗАЦИЯ',OCCUPATION:'ПРОФЕССИЯ'};
let spans = [], busy = false, revision = 0, processed = false;
function message(text=''){ $('message').textContent=text; }
function controls(){
  const ready=processed && $('reviewed').checked && $('result').value.trim() && !busy;
  $('download').disabled=!ready; $('copy').disabled=!ready;
  $('detect').disabled=busy || !$('source').value.trim();
  $('detect').textContent=busy?'Обрабатываем на компьютере…':'Найти личные сведения';
}
function invalidate(){
  revision++; spans=[]; processed=false; $('result').value=''; $('reviewed').checked=false;
  $('count').textContent=`${$('source').value.length} / 6000`;
  render(); controls(); message();
}
function rebuild(){
  let cursor=0, output='';
  for(const span of spans.filter(s=>s.enabled).sort((a,b)=>a.start-b.start)){
    output+=$('source').value.slice(cursor,span.start)+span.replacement; cursor=span.end;
  }
  $('result').value=output+$('source').value.slice(cursor);
  $('reviewed').checked=false; controls();
  $('total').textContent=`Замен: ${spans.filter(s=>s.enabled).length}`;
}
function render(){
  $('entities').replaceChildren();
  if(!spans.length){const p=document.createElement('p');p.className='empty';p.textContent=processed?'Личные сведения не найдены. Проверьте текст вручную.':'После обработки здесь появятся найденные фрагменты.';$('entities').append(p);}
  spans.forEach(s=>{
    const row=document.createElement('div');row.className='entity';
    const check=document.createElement('input');check.type='checkbox';check.checked=s.enabled;check.setAttribute('aria-label',`Заменить ${s.text}`);
    check.onchange=()=>{s.enabled=check.checked;rebuild();};
    const text=document.createElement('span');text.textContent=s.text;
    const kind=document.createElement('small');kind.textContent=labels[s.type]+(s.group?` · группа ${s.group.split('_').pop()}`:'')+(s.warning?` · ${s.warning}`:'');text.append(kind);
    const replacement=document.createElement('input');replacement.type='text';replacement.value=s.replacement;replacement.maxLength=100;replacement.setAttribute('aria-label',`Метка для ${s.text}`);
    replacement.oninput=()=>{s.replacement=replacement.value;rebuild();};
    row.append(check,text,replacement);$('entities').append(row);
  });
  $('total').textContent=`Замен: ${spans.filter(s=>s.enabled).length}`;
}
$('replacementMode').onchange=()=>{
  if(!processed)return;
  for(const s of spans)s.replacement=$('replacementMode').value==='natural'?(s.natural_replacement||s.tag_replacement||s.replacement):(s.tag_replacement||s.replacement);
  render();rebuild();message('Формат изменён. Результат пересобран из списка замен; проверьте его заново.');
};
$('source').oninput=invalidate;
$('result').oninput=()=>{$('reviewed').checked=false;controls();};
$('reviewed').onchange=controls;
$('detect').onclick=async()=>{
  if(processed && !confirm('Повторный поиск заменит ручные правки результата. Продолжить?'))return;
  busy=true;processed=false;$('reviewed').checked=false;$('result').value='';spans=[];render();controls();message();
  const current=revision;
  try{
    const response=await fetch('/api/detect',{method:'POST',headers:{'Content-Type':'application/json','X-Local-Token':document.querySelector('meta[name=local-token]').content},body:JSON.stringify({text:$('source').value})});
    const data=await response.json();if(!response.ok)throw Error(data.error);
    if(current!==revision){message('Текст изменился во время обработки. Запустите поиск снова.');return;}
    spans=data.spans.map(s=>({...s,tag_replacement:s.replacement,replacement:$('replacementMode').value==='natural'?(s.natural_replacement||s.replacement):s.replacement,enabled:true}));processed=true;render();rebuild();
    message('Поиск завершён. Проверьте замены и итоговый текст.');
  }catch(error){message(error.message || 'Не удалось связаться с приложением.');}
  finally{busy=false;controls();}
};
$('manual').onsubmit=event=>{
  event.preventDefault();if(busy)return;
  const value=$('manualText').value, type=$('manualType').value, source=$('source').value;
  if(!value.trim())return;
  if(processed && !confirm('Добавление замены пересоберёт результат и заменит ручные правки в правом поле. Продолжить?'))return;
  const replacement=`[${labels[type]}_${1+Math.max(0,...spans.filter(s=>s.type===type).map(s=>Number((s.tag_replacement||s.replacement).match(/_(\d+)\]$/)?.[1])||0))}]`;
  let cursor=0, found=0;
  while((cursor=source.indexOf(value,cursor))!==-1){
    const end=cursor+value.length;
    if(!spans.some(s=>cursor<s.end && end>s.start)){spans.push({start:cursor,end,text:value,type,replacement,tag_replacement:replacement,enabled:true});found++;}
    cursor=end;
  }
  if(!found){message('Новых совпадений нет: проверьте точное написание или пересечения с другими заменами.');return;}
  processed=true;spans.sort((a,b)=>a.start-b.start);render();rebuild();$('manualText').value='';message(`Добавлено фрагментов: ${found}.`);
};
$('clear').onclick=()=>{
  if(($('source').value || $('result').value) && !confirm('Очистить исходный текст и результат?'))return;
  $('source').value='';$('manualText').value='';invalidate();
};
$('example').onclick=()=>{
  if($('source').value && !confirm('Заменить текущий текст вымышленным примером?'))return;
  $('source').value='После встречи с Анной Петровой я заметила, что мне легко поддерживать разговор о смене профессии. Анна работает в компании «Северный маяк» и учится в университете «Новые горизонты». Её телефон: +7 (999) 123-45-67. Ей 32 года, она живёт в Москве. Я почувствовала интерес к работе с профессиональными переходами.';invalidate();
};
$('download').onclick=()=>{
  const url=URL.createObjectURL(new Blob([$ ('result').value],{type:'text/plain;charset=utf-8'}));
  const link=document.createElement('a');link.href=url;link.download='reflection-anonymized.txt';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);message('Скачан только итоговый текст.');
};
$('copy').onclick=async()=>{try{await navigator.clipboard.writeText($('result').value);message('Итоговый текст скопирован.');}catch{message('Выделите итоговый текст и скопируйте его вручную.');}};
fetch('/api/health').then(r=>r.json()).then(data=>{$('status').textContent=data.ready?`Локальные модели готовы · ${data.model} + ${data.ner}`:data.error;}).catch(()=>{$('status').textContent='Не удалось проверить локальную модель. Перезапустите приложение.';});
controls();
