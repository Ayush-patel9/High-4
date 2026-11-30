(() => {
  'use strict';
  const data=window.HIGH4_FINAL, $=id=>document.getElementById(id);
  if(!data?.datasets){$('missing').hidden=false;return;}
  const labels={pca_ridge:'PCA + Ridge',decision_tree:'Decision Tree',random_forest:'Random Forest',adaboost:'AdaBoost',gradient_boosting:'Gradient Boosting',hist_gradient_boosting:'Histogram Gradient Boosting',xgboost:'XGBoost',lightgbm_l1:'LightGBM L1',moving_average:'Moving average',seasonal_naive:'Seasonal naive · lag 14',series_average:'Series average'};
  const esc=x=>String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const num=x=>x==null?'—':Number(x).toLocaleString('en-US',{maximumFractionDigits:2});
  const pct=x=>x==null?'—':(100*x).toFixed(2)+'%';
  const dec=x=>x==null?'—':x.toFixed(4);
  function table(head,rows){return '<table><thead><tr>'+head.map(x=>'<th scope="col">'+esc(x)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map((x,i)=>'<'+(i?'td':'th scope="row"')+'>'+esc(x)+'</'+(i?'td':'th')+'>').join('')+'</tr>').join('')+'</tbody></table>';}
  for(const [k,v] of Object.entries(labels).filter(([k])=>data.datasets.m5.models[k]))$('model').add(new Option(v,k));
  $('model').value='lightgbm_l1';
  function state(){const d=data.datasets[$('dataset').value], split=$('split').value, key=$('model').value;return {d,split,key,m:d.models[key].splits[split]};}
  function lineChart(rows){
    if(!rows.length)return '<p class="chart-empty">Daily aggregation is omitted for the in-sample training diagnostic.</p>';
    const w=760,h=260,p=38,max=Math.max(1,...rows.flatMap(x=>[x.actual_units,x.predicted_sales]));
    const points=field=>rows.map((x,i)=>`${p+i*(w-2*p)/Math.max(1,rows.length-1)},${h-p-x[field]*(h-2*p)/max}`).join(' ');
    return `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Daily actual and predicted total sales"><line x1="${p}" y1="${h-p}" x2="${w-p}" y2="${h-p}" stroke="#ccd4c8"/><text x="${p}" y="18" font-size="12" fill="#5a645a">${esc(num(max))} sales</text><polyline fill="none" stroke="#234e39" stroke-width="2" points="${points('actual_units')}"/><polyline fill="none" stroke="#a65035" stroke-width="2" points="${points('predicted_sales')}"/><text x="${p}" y="${h-9}" font-size="12">${esc(rows[0].group)}</text><text x="${w-p}" y="${h-9}" text-anchor="end" font-size="12">${esc(rows.at(-1).group)}</text></svg>`;
  }
  function render(){
    const {d,split,key,m}=state();
    $('context').textContent=`Fit labels through ${d.fit_through} · ${num(d.training_sample_rows)} shared fit rows · ${split==='test'?d.test_start+' to '+d.end:split==='validation'?d.validation_start+' to '+d.validation_end:'in-sample fit subset'} · ${num(m.rows)} scored rows · ${num(d.excluded_test_series)} test-only series excluded`;
    $('metrics').innerHTML=[['Forecast WAPE',pct(m.wape),'Series/day absolute error'],['Stocking NSC',dec(m.nsc),'Continuous q = y_hat'],['Mean observed sales',num(m.mean_sales),'Sales per scored row'],['Zero-sales rows',pct(m.zero_fraction),'Observed zeros retained']].map(([label,value,detail])=>`<article><p>${esc(label)}</p><strong>${esc(value)}</strong><small>${esc(detail)}</small></article>`).join('');
    const rows=Object.entries(d.models).map(([k,v])=>{const s=v.splits[split];return [labels[k],pct(v.splits.training_sample.wape),pct(v.splits.validation.wape),pct(v.splits.test.wape),dec(s.nsc),dec(s.operational_nsc),num(s.shortage),num(s.excess)];});
    $('comparison').innerHTML=table(['Model','Training sample','Validation','Test','NSC · selected split','Operational NSC','Shortage · q=y_hat','Excess · q=y_hat'],rows);
    $('operational').innerHTML=table(['Model','Quantity rule','Shortage','Excess','Stock cost','NSC'],Object.entries(d.models).map(([k,v])=>{const s=v.splits[split];return [labels[k],s.stocking_policy,num(s.operational_shortage),num(s.operational_excess),num(2*s.operational_shortage+s.operational_excess),dec(s.operational_nsc)];}));
    if(split!=='training_sample')$('comparison').innerHTML+='<h3>Simple baselines · selected partition</h3>'+table(['Baseline','WAPE','NSC'],Object.entries(d.baselines).map(([k,v])=>[labels[k],pct(v[split].wape),dec(v[split].nsc)]));
    const daily=m.analysis?.date||[];
    $('chart').innerHTML=lineChart(daily);
    $('daily-table').innerHTML=table(['Date','Actual sales','Forecast sales','Row WAPE'],daily.map(r=>[r.group,num(r.actual_units),num(r.predicted_sales),pct(r.wape)]));
    const efficiency=Object.entries(d.models).map(([k,v])=>[labels[k],num(v.training_seconds),num(v.splits[split].inference_seconds),(v.model_bytes/1048576).toFixed(3),pct(v.splits[split].wape)]);
    $('efficiency-table').innerHTML=table(['Model','Fit seconds','Predict seconds','Model MB','WAPE'],efficiency);
    const max=Math.max(...Object.values(d.models).map(v=>v.training_seconds));
    $('efficiency').innerHTML='<svg viewBox="0 0 600 255" role="img" aria-label="Fit seconds by model">'+Object.entries(d.models).map(([k,v],i)=>`<text x="0" y="${20+i*29}" font-size="11">${esc(labels[k])}</text><rect x="190" y="${8+i*29}" width="${340*v.training_seconds/max}" height="16" rx="3" fill="#63856b"/>`).join('')+'</svg>';
    const groups=m.analysis?.[$('group').value]||[];
    $('errors').innerHTML=groups.length?table(['Group','Rows','Actual sales','WAPE','Absolute error','Share of total error','Bias'],groups.map(r=>[r.group,num(r.rows),num(r.actual_units),pct(r.wape),num(r.absolute_error),pct(r.absolute_error/m.absolute_error),pct(r.bias)])):'<p class="chart-empty">Group diagnostics are available for validation and test.</p>';
    $('calibration').innerHTML=table(['Forecast bin','Rows','Mean actual','Mean forecast'],(m.analysis?.calibration||[]).map(r=>[r.group,num(r.rows),num(r.actual_mean),num(r.forecast_mean)]));
  }
  for(const id of ['dataset','split','model','group'])$(id).addEventListener('change',render);
  $('download').addEventListener('click',()=>{
    const {d,split}=state();const head=['dataset','model','partition','wape','nsc_q_equal_yhat','operational_nsc','shortage','excess','rows','fit_seconds'];
    const rows=Object.entries(d.models).map(([k,v])=>{const s=v.splits[split];return [$('dataset').value,k,split,s.wape,s.nsc,s.operational_nsc,s.shortage,s.excess,s.rows,v.training_seconds];});
    const url=URL.createObjectURL(new Blob([[head,...rows].map(r=>r.join(',')).join('\n')],{type:'text/csv'}));const a=document.createElement('a');a.href=url;a.download='high4-comparison.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  });
  render();
})();
