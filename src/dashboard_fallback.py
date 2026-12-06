"""Plotly fallback dashboard (single self-contained HTML, 4 pages, region/category filters).

This is NOT the Power BI report. It renders the same results (from outputs/ and powerbi/data/)
so they stay viewable where Power BI Desktop is unavailable. All numbers come from the CSV/parquet
files produced by the pipeline; the browser only re-aggregates them when filters change.
"""
from __future__ import annotations

import json

import pandas as pd
from plotly.offline import get_plotlyjs

import config as cfg

HTML = r"""<!doctype html><html><head><meta charset="utf-8"><title>Retail Forecasting Dashboard (Plotly fallback)</title>
<style>
body{font-family:Segoe UI,Arial,sans-serif;margin:0;background:#F4F1EA;color:#1B1B1B}
header{background:#1F3A5F;color:#fff;padding:12px 24px}header h1{margin:0;font-size:20px}
header small{color:#C8A02B}
nav{display:flex;gap:6px;padding:10px 24px;background:#fff;border-bottom:1px solid #ddd;flex-wrap:wrap;align-items:center}
nav button{border:0;padding:8px 14px;background:#eee;border-radius:5px;cursor:pointer;font-weight:600}
nav button.on{background:#C8A02B;color:#fff}nav label{margin-left:18px;font-size:13px}
select,input[type=date]{padding:4px}
.page{display:none;padding:14px 24px}.page.on{display:block}
.kpis{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:12px}
.kpi{background:#fff;border-radius:6px;padding:10px 16px;min-width:150px;border:1px solid #e3e3e3}
.kpi b{display:block;font-size:22px;color:#1F3A5F}.kpi span{font-size:12px;color:#666}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(480px,1fr));gap:12px}
.card{background:#fff;border:1px solid #e3e3e3;border-radius:6px;padding:6px}
table{border-collapse:collapse;width:100%;font-size:12px}th,td{padding:4px 8px;border-bottom:1px solid #eee;text-align:right}th{background:#1F3A5F;color:#fff}
td:first-child,th:first-child{text-align:left}.note{font-size:12px;color:#666;padding:6px 24px}
</style></head><body>
<header><h1>Retail Sales &amp; Demand Forecasting <small>| Plotly fallback for the Power BI report | SYNTHETIC DEMO DATA</small></h1></header>
<nav>
<button class="on" data-p="p1">1 Executive Overview</button><button data-p="p2">2 Demand Forecasting</button>
<button data-p="p3">3 Category &amp; Promotion</button><button data-p="p4">4 Inventory Planning</button>
<label>Region <select id="fRegion"></select></label><label>Category <select id="fCat"></select></label>
<label>From <input type="date" id="fFrom"></label><label>To <input type="date" id="fTo"></label>
</nav>
<div id="p1" class="page on"><div class="kpis" id="k1"></div><div class="grid">
<div class="card"><div id="c_cat"></div></div><div class="card"><div id="c_reg"></div></div>
<div class="card"><div id="c_daily"></div></div><div class="card"><div id="c_month"></div></div>
<div class="card"><div id="c_top"></div></div></div></div>
<div id="p2" class="page"><div class="kpis" id="k2"></div><div class="grid">
<div class="card"><div id="c_avp"></div></div><div class="card"><div id="c_fut"></div></div>
<div class="card"><div id="c_fcat"></div></div><div class="card"><div id="c_models"></div></div>
<div class="card"><div id="c_imp"></div></div></div></div>
<div id="p3" class="page"><div class="kpis" id="k3"></div><div class="grid">
<div class="card"><div id="c_cat_units"></div></div><div class="card"><div id="c_promo"></div></div>
<div class="card"><div id="c_season"></div></div><div class="card"><div id="c_prod_perf"></div></div></div></div>
<div id="p4" class="page"><div class="kpis" id="k4"></div><div class="grid">
<div class="card"><div id="c_inv_status"></div></div><div class="card"><div id="c_inv_cat"></div></div>
<div class="card" style="grid-column:1/-1"><div id="c_inv_table"></div></div></div></div>
<div class="note">The date filter applies to the sales history (pages 1 and 3). Forecast and inventory pages are fixed windows
(test 2025-11-16 to 2025-12-31, forecast 2026-01-01 to 2026-01-16, inventory snapshot 2025-12-31).</div>
<script>__PLOTLY__</script>
<script>
const D = __DATA__;
const fmt=(x,d=0)=>x.toLocaleString('en-IN',{maximumFractionDigits:d});
const M=v=>fmt(v/1e6,1)+'M';
const S=D.sales, N=S.date.length;
const regions=['All',...D.regions], cats=['All',...D.categories];
for(const [id,list] of [['fRegion',regions],['fCat',cats]])document.getElementById(id).innerHTML=list.map(x=>`<option>${x}</option>`).join('');
document.getElementById('fFrom').value=D.dates[0];document.getElementById('fTo').value=D.dates[D.dates.length-1];
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>{document.querySelectorAll('nav button').forEach(x=>x.classList.remove('on'));
 b.classList.add('on');document.querySelectorAll('.page').forEach(p=>p.classList.remove('on'));document.getElementById(b.dataset.p).classList.add('on');render();});
['fRegion','fCat','fFrom','fTo'].forEach(i=>document.getElementById(i).onchange=render);
const lay=(t,e={})=>Object.assign({title:{text:t,font:{size:14}},margin:{l:55,r:15,t:40,b:40},height:320,font:{family:'Segoe UI'},colorway:['#C8A02B','#1F3A5F','#3E8E7E','#D1495B','#6C5B7B']},e);
const kpi=(id,items)=>document.getElementById(id).innerHTML=items.map(([l,v])=>`<div class="kpi"><b>${v}</b><span>${l}</span></div>`).join('');
const sum=a=>a.reduce((x,y)=>x+y,0);
function group(rows,key,val){const m={};rows.forEach(r=>{const k=key(r);m[k]=(m[k]||0)+val(r)});return m}
function salesRows(){const rg=fRegion.value,ct=fCat.value,f=fFrom.value,t=fTo.value,out=[];
 for(let i=0;i<N;i++){const d=D.dates[S.date[i]];if(d<f||d>t)continue;
  if(rg!='All'&&D.regions[S.region[i]]!=rg)continue;if(ct!='All'&&D.categories[S.cat[i]]!=ct)continue;
  out.push({d,region:D.regions[S.region[i]],cat:D.categories[S.cat[i]],promo:S.promo[i],units:S.units[i],rev:S.rev[i],profit:S.profit[i],gross:S.gross[i],sd:S.sd[i]})}return out}
const flt=(x)=>(fRegion.value=='All'||x.region==fRegion.value)&&(fCat.value=='All'||x.category==fCat.value);
function render(){
 const R=salesRows(),rev=sum(R.map(r=>r.rev)),units=sum(R.map(r=>r.units)),prof=sum(R.map(r=>r.profit));
 const yrs=group(R,r=>r.d.slice(0,4),r=>r.rev),ys=Object.keys(yrs).sort();
 const y25=sum(salesRowsRange('2025-01-01','2025-12-31').map(r=>r.rev)),y24=sum(salesRowsRange('2024-01-01','2024-12-31').map(r=>r.rev));
 const growth=y24>0?fmt((y25/y24-1)*100,1)+'%':'n/a';
 kpi('k1',[['Total Revenue (INR)',M(rev)],['Total Units Sold',M(units)],['Total Profit (INR)',M(prof)],['Avg Selling Price',fmt(rev/Math.max(units,1),1)],['Sales growth 2025 vs 2024',growth],['Profit margin',fmt(prof/Math.max(rev,1)*100,1)+'%']]);
 const bc=group(R,r=>r.cat,r=>r.rev),br=group(R,r=>r.region,r=>r.rev);
 Plotly.react('c_cat',[{type:'bar',orientation:'h',y:Object.keys(bc),x:Object.values(bc),marker:{color:'#C8A02B'}}],lay('Revenue by category'));
 Plotly.react('c_reg',[{type:'bar',x:Object.keys(br),y:Object.values(br),marker:{color:'#1F3A5F'}}],lay('Revenue by region'));
 const dd=group(R,r=>r.d,r=>r.rev),dk=Object.keys(dd).sort();
 const roll=dk.map((_,i)=>sum(dk.slice(Math.max(0,i-6),i+1).map(k=>dd[k]))/Math.min(i+1,7));
 Plotly.react('c_daily',[{x:dk,y:dk.map(k=>dd[k]),name:'Daily',line:{width:1}},{x:dk,y:roll,name:'7-day avg',line:{color:'#D1495B'}}],lay('Daily revenue'));
 const mm=group(R,r=>r.d.slice(0,7),r=>r.rev),mk=Object.keys(mm).sort();
 Plotly.react('c_month',[{type:'bar',x:mk,y:mk.map(k=>mm[k]),marker:{color:'#3E8E7E'}}],lay('Monthly revenue'));
 const tp=Object.entries(D.prodRev).filter(([k,v])=>(fRegion.value=='All'||v.region==fRegion.value)&&(fCat.value=='All'||v.cat==fCat.value));
 const byP=group(tp,e=>e[1].name,e=>e[1].rev),top=Object.entries(byP).sort((a,b)=>b[1]-a[1]).slice(0,10).reverse();
 Plotly.react('c_top',[{type:'bar',orientation:'h',y:top.map(x=>x[0]),x:top.map(x=>x[1]),marker:{color:'#1F3A5F'}}],lay('Top 10 products by revenue (full history)',{margin:{l:190,r:15,t:40,b:40}}));
 // page 2
 const T=D.test.filter(flt),F=D.future.filter(flt);
 const td=group(T,r=>r.date,r=>r.actual),tk=Object.keys(td).sort();
 const mdl=['lightgbm','random_forest','moving_average','seasonal_naive'];
 const traces=[{x:tk,y:tk.map(k=>td[k]),name:'Actual',line:{color:'#000',width:3}}].concat(mdl.map(m=>{const g=group(T,r=>r.date,r=>r[m]);return{x:tk,y:tk.map(k=>g[k]),name:m,line:{dash:m=='lightgbm'?'solid':'dot'}}}));
 Plotly.react('c_avp',traces,lay('Actual vs predicted units (test window)'));
 const fd=group(F,r=>r.date,r=>r.forecast_units),fk=Object.keys(fd).sort();
 const hist=group(T,r=>r.date,r=>r.actual);
 Plotly.react('c_fut',[{x:tk.slice(-30),y:tk.slice(-30).map(k=>hist[k]),name:'Actual (last 30d)',line:{color:'#000'}},{x:fk,y:fk.map(k=>fd[k]),name:'Forecast (next 16d)',line:{color:'#C8A02B',width:3}}],lay('Next 16 days forecast'));
 const fc=group(F,r=>r.category,r=>r.forecast_units);
 Plotly.react('c_fcat',[{type:'bar',x:Object.keys(fc),y:Object.values(fc),marker:{color:'#6C5B7B'}}],lay('16-day forecast by category (units)'));
 const test=D.metrics.filter(m=>m.split=='test'),val=D.metrics.filter(m=>m.split=='validation');
 Plotly.react('c_models',[{type:'bar',name:'MAE (test)',x:test.map(m=>m.model),y:test.map(m=>m.MAE)},{type:'bar',name:'RMSLE (test)',x:test.map(m=>m.model),y:test.map(m=>m.RMSLE)}],lay('Model comparison (store-product-day level)',{barmode:'group'}));
 const imp=D.importance.slice(0,12).reverse();
 Plotly.react('c_imp',[{type:'bar',orientation:'h',y:imp.map(x=>x.feature),x:imp.map(x=>x.gain_pct),marker:{color:'#3E8E7E'}}],lay('LightGBM feature importance (% gain)',{margin:{l:150,r:15,t:40,b:40}}));
 const best=test.find(m=>m.model=='LightGBM'),vb=val.find(m=>m.model=='LightGBM');
 kpi('k2',[['Selected model','LightGBM'],['Test MAE',best.MAE],['Test RMSLE',best.RMSLE],['Validation MAE',vb.MAE],['Validation RMSLE',vb.RMSLE],['Forecast units (next 16d)',fmt(sum(F.map(r=>r.forecast_units)))]]);
 // page 3
 const pu=group(R,r=>r.cat,r=>r.units);
 Plotly.react('c_cat_units',[{type:'bar',x:Object.keys(pu),y:Object.values(pu),marker:{color:'#EDAE49'}}],lay('Units by category'));
 const pr=R.filter(r=>r.promo==1),np=R.filter(r=>r.promo==0);
 const apu=a=>sum(a.map(r=>r.units))/Math.max(sum(a.map(r=>r.sd)),1);
 const upl=apu(np)>0?(apu(pr)/apu(np)-1)*100:0;
 Plotly.react('c_promo',[{type:'bar',x:['Non-promo','Promo'],y:[apu(np),apu(pr)],marker:{color:['#8D99AE','#D1495B']}}],lay('Avg units per store-day'));
 const disc=sum(R.map(r=>r.gross-r.rev)),gross=sum(R.map(r=>r.gross));
 kpi('k3',[['Promo revenue share',fmt(sum(pr.map(r=>r.rev))/Math.max(rev,1)*100,1)+'%'],['Promotional uplift (units/store-day)',fmt(upl,1)+'%'],['Discount given (INR)',M(disc)],['Discount rate',fmt(disc/Math.max(gross,1)*100,1)+'%']]);
 const mo=group(R,r=>+r.d.slice(5,7),r=>r.units),avg=sum(Object.values(mo))/12;
 Plotly.react('c_season',[{x:Object.keys(mo),y:Object.keys(mo).map(k=>mo[k]/avg),type:'scatter',mode:'lines+markers'}],lay('Seasonality index by month (1.0 = average month)'));
 const pp=Object.entries(D.prodRev).filter(([k,v])=>(fRegion.value=='All'||v.region==fRegion.value)&&(fCat.value=='All'||v.cat==fCat.value));
 const pm={};pp.forEach(([k,v])=>{const o=pm[v.name]||(pm[v.name]={rev:0,profit:0,cat:v.cat});o.rev+=v.rev;o.profit+=v.profit});
 const ks=Object.keys(pm);
 Plotly.react('c_prod_perf',[{type:'scatter',mode:'markers',x:ks.map(k=>pm[k].rev),y:ks.map(k=>pm[k].profit/pm[k].rev*100),text:ks,marker:{size:9,color:ks.map(k=>D.categories.indexOf(pm[k].cat)),colorscale:'Portland'}}],lay('Product performance: revenue vs margin %',{xaxis:{title:'Revenue'},yaxis:{title:'Margin %'}}));
 // page 4
 const I=D.inventory.filter(flt);
 kpi('k4',[['Current inventory (units)',fmt(sum(I.map(r=>r.current_inventory)))],['Forecast demand 16d',fmt(sum(I.map(r=>r.forecast_demand_16d)))],['Suggested reorder qty',fmt(sum(I.map(r=>r.suggested_reorder_qty)))],['Stockout-risk SKUs',I.filter(r=>r.status=='STOCKOUT_RISK').length],['At-risk SKUs',I.filter(r=>r.status=='AT_RISK').length],['Excess units',fmt(sum(I.map(r=>r.excess_units)))]]);
 const st=group(I,r=>r.status,()=>1);
 Plotly.react('c_inv_status',[{type:'pie',labels:Object.keys(st),values:Object.values(st),hole:.45}],lay('Store-product status'));
 const ic=group(I,r=>r.category+' | '+r.region,r=>r.suggested_reorder_qty);
 const cats2=D.categories,regs2=D.regions;
 Plotly.react('c_inv_cat',cats2.map(c=>({type:'bar',name:c,x:regs2,y:regs2.map(g=>ic[c+' | '+g]||0)})),lay('Suggested reorder qty by category and region',{barmode:'stack'}));
 const risk=I.filter(r=>r.status=='STOCKOUT_RISK').sort((a,b)=>a.days_of_cover-b.days_of_cover).slice(0,15);
 document.getElementById('c_inv_table').innerHTML='<h4 style="margin:6px">Highest stockout risk (lowest days of cover)</h4><table><tr><th>Store</th><th>Product</th><th>Region</th><th>On hand</th><th>Avg daily forecast</th><th>Days of cover</th><th>Reorder qty</th></tr>'+risk.map(r=>`<tr><td>${r.store_id}</td><td>${r.product_name}</td><td>${r.region}</td><td>${r.current_inventory}</td><td>${fmt(r.avg_daily_forecast,1)}</td><td>${r.days_of_cover}</td><td>${r.suggested_reorder_qty}</td></tr>`).join('')+'</table>';
}
function salesRowsRange(f,t){const rg=fRegion.value,ct=fCat.value,out=[];for(let i=0;i<N;i++){const d=D.dates[S.date[i]];if(d<f||d>t)continue;
 if(rg!='All'&&D.regions[S.region[i]]!=rg)continue;if(ct!='All'&&D.categories[S.cat[i]]!=ct)continue;out.push({rev:S.rev[i]})}return out}
render();
</script></body></html>"""


def main() -> None:
    sales = pd.read_parquet(cfg.CLEAN_PARQUET)
    prods = pd.read_csv(cfg.PRODUCTS_CSV)
    sales["gross"] = sales.revenue / (1 - sales.discount_percentage.clip(upper=90) / 100)
    sales = sales.merge(prods[["product_id", "product_name"]].rename(columns={"product_name": "pname"}), on="product_id")
    regions, cats = sorted(sales.region.astype(str).unique()), sorted(prods.category.unique())
    dates = sorted(sales.date.dt.strftime("%Y-%m-%d").unique())
    agg = (sales.assign(date=sales.date.dt.strftime("%Y-%m-%d"))
           .groupby(["date", "region", "category", "promotion_flag"], observed=True)
           .agg(units=("units_sold", "sum"), rev=("revenue", "sum"), profit=("profit", "sum"),
                gross=("gross", "sum"), sd=("units_sold", "size")).reset_index())
    d_i = {d: i for i, d in enumerate(dates)}
    sales_json = {
        "date": agg.date.map(d_i).tolist(), "region": agg.region.astype(str).map(regions.index).tolist(),
        "cat": agg.category.astype(str).map(cats.index).tolist(), "promo": agg.promotion_flag.tolist(),
        "units": agg.units.tolist(), "rev": agg.rev.round(0).tolist(), "profit": agg.profit.round(0).tolist(),
        "gross": agg.gross.round(0).tolist(), "sd": agg.sd.tolist()}
    pr = sales.groupby(["pname", "region", "category"], observed=True).agg(rev=("revenue", "sum"), profit=("profit", "sum")).reset_index()
    prod_rev = {f"{i}": {"name": r.pname, "region": str(r.region), "cat": str(r.category), "rev": round(r.rev), "profit": round(r.profit)}
                for i, r in enumerate(pr.itertuples())}

    test = pd.read_csv(cfg.PBI_DATA / "fact_forecast_test.csv")
    test = test.groupby(["date", "region", "category"], as_index=False).sum(numeric_only=True).round(1)
    fut = pd.read_csv(cfg.OUT / "forecast_16d_store_product.csv")
    fut = fut.groupby(["date", "region", "category"], as_index=False).forecast_units.sum().round(1)
    inv = pd.read_csv(cfg.PBI_DATA / "fact_inventory.csv").merge(prods[["product_id", "product_name"]], on="product_id")
    inv = inv[["store_id", "product_name", "region", "category", "current_inventory", "forecast_demand_16d", "avg_daily_forecast",
               "suggested_reorder_qty", "days_of_cover", "excess_units", "status"]].round(1)
    data = {"dates": dates, "regions": regions, "categories": cats, "sales": sales_json, "prodRev": prod_rev,
            "test": test.to_dict("records"), "future": fut.to_dict("records"),
            "metrics": pd.read_csv(cfg.OUT / "model_comparison.csv").to_dict("records"),
            "importance": pd.read_csv(cfg.OUT / "feature_importance.csv").head(15).to_dict("records"),
            "inventory": inv.to_dict("records")}
    html = HTML.replace("__PLOTLY__", get_plotlyjs()).replace("__DATA__", json.dumps(data, separators=(",", ":")))
    (cfg.OUT / "dashboard_fallback.html").write_text(html, encoding="utf-8")
    print("wrote dashboard_fallback.html", round(len(html) / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
