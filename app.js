const {books,figs,code,stats}=data
const $=s=>document.querySelector(s), main=$('main'), modal=$('dialog')
const pad=n=>String(n).padStart(2,'0')
const esc=s=>s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
const alg=['标签解码','分层划分','特征标准化','随机过采样','主成分分析 PCA','类别权重','候选模型','模型训练与比较','公共计算流程']
const hints=['将七列独热标签转为类别编号，再统计各类频数。先检查每个元素是否为0或1，再检查每行是否恰好有一个1。','先分出测试集，再按剩余样本量换算验证比例。两次划分均按类别分层。','只计算训练集均值和标准差，在验证集和测试集复用同一组参数。','只复制训练集中的少数类样本。验证集和测试集保留原始类别比例。','标准化后取三个主成分，比较它们各自解释的方差比例。','按类别频数的倒数计算权重。与过采样同时使用时要留意采样后的类别频数。','构造四条分类流水线，比较特征缩放、惩罚系数、树数和学习率的作用。','在相同验证集上计算宏平均 F₁，保存得分最高的模型。','查看标签转换、数据划分、采样、模型定义及独立测试的共同实现。']
const rows=books.flatMap(b=>b.items.map(p=>({...p,b})))
const nav={home:'首页',learn:'原理图解',code:'算法源码',results:'实验结果',projects:'项目目录',files:'下载'}
const arrow=' <span aria-hidden="true">→</span>'
const icons=['M3 5Q8 3 12 6Q16 3 21 5V20Q16 18 12 21Q8 18 3 20ZM12 6V21','M7 7L2 12 7 17M17 7L22 12 17 17M14 3L10 21','M3 3V21H22M8 16V11M13 16V5M18 16V8','M3 15V20H21V15M12 3V15M7 10L12 15 17 10']
function home(){
 return `<div class="hero"><div class="tag"><i></i> 第 06 章　 /　项目 06</div><h1>不平衡工业缺陷分类</h1><p>从 1,941 条钢板缺陷记录出发，探索七类缺陷的识别与评价。</p><div class="actions"><a class="btn" href="#learn">开始学习${arrow}</a><a class="outline" download href="project06.zip">↓　下载项目源码</a></div></div>
 <div class="heading"><h2>章节资源</h2><a href="#projects">全书项目目录${arrow}</a></div><div class="quick">${[['learn','原理图解','26 幅漫画与专业图'],['code','算法源码','8 个独立算法'],['results','实验结果','4 种分类模型对比'],['files','资料下载','源程序与实验报告']].map(([id,t,s],j)=>`<a href="#${id}"><svg viewBox="0 0 24 24"><path d="${icons[j]}"/></svg><div><b>${t}</b><small>${s}</small></div><em>›</em></a>`).join('')}</div>
 <div class="heading"><h2>图解精选</h2><div id="choices"><button class="on">全部</button><button>原理漫画</button><button>专业图解</button></div></div><div id="gallery">${gallery(0)}</div>`
}
function gallery(i){
 return [[1,13,16,20,5,24],[1,5,11,16,19,23],[4,6,13,15,20,24]][i].map(n=>`<a href="#learn/${n}"><img src="fig${n}.webp" alt=""><div><small>图 6.${n}</small> ${figs[n-1].title.replace('（原理漫画）','')}</div></a>`).join('')
}
function list(items){
 return items.map(({n,b,title,intro})=>`<details><summary><small>${b.title.split('技术')[0]}　/　项目 ${pad(n)}</small>${esc(title)}</summary><p>${esc(intro)}</p>${b.key==='industrial'&&n===6?'<a href="#learn">打开示范章 →</a>':''}</details>`).join('')||'<p>没有匹配的项目，请尝试其他关键词。</p>'
}
function catalog(){
 return `<h1>全书项目目录</h1><p>共 21 个项目。展开项目可查看内容简介，第 6 项提供完整的示范资源。</p><a class="btn" href="#learn">第 6 章　不平衡工业缺陷分类 →</a><input id="filter" placeholder="搜索项目名称或内容" aria-label="筛选项目"><section id="listing">${list(rows)}</section>`
}
const chapters={learn:'原理图解',code:'算法源码',results:'实验结果',files:'资源下载'}
function chapter(view){
 return `<a href="#home">工业人工智能技术及应用开发实战</a>　/　第 6 章<h1>不平衡工业缺陷分类</h1><div class="tabs">${Object.entries(chapters).map(([k,v])=>`<a class="${view===k?'on':''}" href="#${k}">${v}</a>`).join('')}</div>`
}
function picture(url,description){
 return `<button class="zoom" data-img="${url}" aria-label="放大图像"><img src="${url}" alt="${esc(description)}"></button>`
}
function reader(view,n){
 const pics=view==='learn', names=pics?figs.map(x=>x.title):alg
 if(!names[n])n=0
 const f=figs[n], c=code[n],file=c?.file
 const summary=c&&stats['独立算法/'+file.slice(0,-3)+'/summary.json']
 return chapter(view)+`<div class="reader"><aside>${names.map((t,i)=>`<a href="#${view}/${i+1}" class="${n===i?'on':''}">${pad(i+1)}　${t}</a>`).join('')}</aside><article>
 <h2>${pics?'图 6.'+(n+1):n===8?'项目 06':'算法 '+pad(n+1)}　${names[n]}</h2>
 ${pics?picture('fig'+(n+1)+'.webp',f.title)+'<p>'+esc(f.body||'图6.2中，同一处划痕被复制多次。若原图用于训练而副本用于测试，模型只需认出见过的划痕，就可能取得虚高的测试成绩。应先按工件划分数据，再在训练集内复制样本。')+'</p>':`<p>${hints[n]}</p>${n<8?'<p>解压完整项目包，进入 cases/case_06_imbalanced_fault_classification，在 PowerShell 中运行</p><pre>python algorithms/'+file+' --config configs/public.yaml</pre>':''}<div class="bar"><b>${file}</b><button id="copy">复制代码</button><a download href="${file}">下载 .py</a></div><pre class="syntax">${c.html}</pre>${summary?'<h3>运行结果</h3><pre>'+esc(JSON.stringify(summary,null,2))+'</pre>':''}<a href="#files">完整程序与运行说明 →</a>`}
 <div class="steps">${n>0?'<a href="#'+view+'/'+n+'">← 上一项</a>':''}${n+1<names.length?'<a href="#'+view+'/'+(n+2)+'">下一项 →</a>':''}</div></article></div>`
}

function results(){
 const test=stats['evaluation.json'],models=Object.values(stats['models/metadata.json'].validation_metrics)
 return chapter('results')+`<article><h2>验证集选模</h2><p>在 1,164 条训练样本上进行类别补偿，用 388 条验证样本比较宏平均 F₁。每个类别对该指标贡献相同。</p>
 ${models.map((m,i)=>`<div class="metric"><b>${['逻辑回归','RBF 支持向量机','随机森林','直方图梯度提升'][i]}</b><div><div style="width:${100*m.f1_macro}%;background:${i===2?'#008979':'#4381ed'}"></div></div>${m.f1_macro.toFixed(4)}</div>`).join('')}
 <h2>独立测试集 · 随机森林</h2><p>随机森林的验证集宏平均 F₁ 最高。固定模型后，在 389 条未参与训练和选模的测试样本上计算下列指标。</p><div class="quick">${['accuracy','balanced_accuracy','precision_macro','f1_macro'].map((k,i)=>`<div>${['准确率','平衡准确率','宏平均精确率','宏平均 F₁'][i]}<h2>${test[k].toFixed(4)}</h2></div>`).join('')}</div>
 <p>平衡准确率比总体准确率高约 1.36 个百分点。各类召回率等权平均后得分上升，说明样本数较多的类别整体上拉低了总体准确率。结合混淆矩阵逐行查看误判去向。</p>
 <div class="plots">${['confusion_matrix','class_distribution','pca_projection','model_comparison'].map((x,i)=>picture(x+'.png',['混淆矩阵','类别分布','PCA 投影','模型比较'][i])).join('')}</div><a href="results.zip" download>下载实验报告与原始图表 ↓</a></article>`
}
function files(){
 return chapter('files')+`<article><h2>项目 06　钢板缺陷多分类与不平衡学习</h2><div class="actions"><a class="btn" href="project06.zip" download>下载源码与配置 ↓</a><a class="btn" href="results.zip" download>下载实验结果 ↓</a></div><h3>数据与运行环境</h3><p>数据来自 <a href="https://archive.ics.uci.edu/dataset/198/steel+plates+faults" target="_blank" rel="noopener">UCI Steel Plates Faults ↗</a>。原始数据需联网获取，源码包不含数据集或模型权重。实验结果包可离线阅读。</p><h3>运行步骤</h3><p>在 Python 3.11 环境中解压源码包，进入包含 cases 的目录，用 PowerShell 执行以下命令。</p><pre>python -m pip install numpy pandas matplotlib scikit-learn joblib PyYAML
$case = "cases/case_06_imbalanced_fault_classification"
python "$case/data/download_data.py"
python "$case/data/check_data.py" --config "$case/configs/public.yaml"
python "$case/run_case.py" --config "$case/configs/public.yaml"</pre><p>随机种子为 20261028。结果写入项目目录下的 output/public。若已备好数据，可将 Faults.NNA 和 Faults27x7_var 放入 datasets/external/SteelPlatesFaults，跳过下载命令。</p></article>`
}
function render(){
 modal.close()
 const [id,num]=location.hash.slice(1).split('/'),v=nav[id]?id:'home'
 $('nav').innerHTML=Object.entries(nav).map(([k,t])=>`<a class="${k===v?'on':''}" href="#${k}">${t}</a>`).join('')
 main.innerHTML=({home,projects:catalog,files,results}[v]||(()=>reader(v,Number(num||1)-1)))()
 if(v==='projects'&&num){
 const item=document.querySelectorAll('details')[Number(num)-1]
 if(item){item.open=true;requestAnimationFrame(()=>item.scrollIntoView({block:'center'}))}
 }
 if($('#filter'))$('#filter').oninput=e=>$('#listing').innerHTML=list(rows.filter(r=>(r.title+r.intro).toLowerCase().includes(e.target.value.trim().toLowerCase())))
 if($('#choices'))$('#choices').onclick=e=>{
  if(e.target.tagName!=='BUTTON')return
  const tabs=[...$('#choices').children]
  tabs.forEach(t=>t.classList.toggle('on',t===e.target))
  $('#gallery').innerHTML=gallery(tabs.indexOf(e.target))
 }
 if($('#copy'))$('#copy').onclick=async e=>{
  try{await navigator.clipboard.writeText($('.syntax').textContent);e.target.textContent='已复制'}
  catch{window.getSelection().selectAllChildren($('.syntax'));e.target.textContent='请按 Ctrl+C'}
 }
 document.querySelectorAll('.zoom').forEach(t=>t.onclick=()=>{
  $('dialog section').innerHTML='<img src="'+t.dataset.img+'" alt="放大查看">'
  modal.showModal()
 })
 if($('aside .on'))$('aside').scrollTop=$('aside .on').offsetTop-90
 window.scrollTo(0,0)
}
$('.close').onclick=()=>modal.close()
modal.onclick=e=>{if(e.target===modal||e.target.closest('a'))modal.close()}
$('#search').onclick=()=>{
 $('dialog section').innerHTML='<input id="query" placeholder="搜索图解、算法、项目…" aria-label="资源搜索"><div id="matches"></div>'
 modal.showModal()
 const items=[...alg.map((t,i)=>['算法',t,'#code/'+(i+1)]),...figs.map((f,i)=>['图解',f.title,'#learn/'+(i+1)]),...rows.map(r=>['项目',r.title,'#projects/'+r.n,r.n])]
 const q=$('#query');q.focus()
 q.oninput=()=>{
  $('#matches').innerHTML=items.filter(x=>x[1].toLowerCase().includes(q.value.trim().toLowerCase())).map(([type,t,url,n])=>`<a href="${url}" data-no="${n||0}"><small>${type}</small>　${esc(t)}</a>`).join('')||'未找到相关资源'
 }
 q.oninput()
}
$('#search').title='搜索资源'
window.addEventListener('keydown',e=>{if(e.key==='/'&&!modal.open&&e.target.tagName!=='INPUT'){e.preventDefault();$('#search').click()}})
window.onhashchange=render
render()

