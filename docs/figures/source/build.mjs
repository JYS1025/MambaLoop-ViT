// Fresh editable originals. Run with the pinned paper-figure checkout, see ../README.md.
import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';

const [repo, destination] = process.argv.slice(2);
if (!repo || !destination) throw Error('Usage: node build.mjs PAPER_FIGURE_REPO NEW_OUTPUT_DIRECTORY');
const engine = path.resolve(repo, 'ports/claude/paper-figure/scripts/figure.mjs');
const {Figure} = await import(pathToFileURL(engine));
const books = JSON.parse(await fs.readFile(path.join(repo, 'skills/paper-figure/assets/color-books.json')));
const {colors, neutral} = books.books.find(book => book.id === 'sage-lavender');
const {sage, steel, lavender} = colors;
const quiet = {fill: neutral.surface, stroke: neutral.stroke};
const white = {fill: '#FFFFFF', stroke: '#354553'};
const ink = '#1B2A38', dark = '#354553', accent = lavender.accent;
const font = 'Arial', serif = 'Times New Roman';
const root = path.resolve(destination);
await fs.mkdir(root);

function makeDiagram(variant) {
  const gru = variant === 'gru', guided = variant === 'architecture';
  const model = gru || guided ? 'Qwen3.5-2B' : 'Qwen2.5-VL-3B';
  const title = guided ? 'Question-guided Bi-Mamba' : gru ? 'GRU control' : 'Bi-Mamba proposal';
  const gateName = gru ? 'GRU gate  (c)' : 'Bi-Mamba gate  (c)';
  const layers = gru || guided ? ['0–11','12–19','20–23'] : ['0–15','16–19','20–31'];
  const fig = new Figure({
    width:672, height:472, publicationWidthMm:177.8, font, title:title + ' · ' + model,
    notes:'The initial pass is ungated. The same ViT group is used on every pass. ' +
      (guided ? 'The question guides the proposal and enters the frozen language model. '
              : 'The question enters only the frozen language model. ') + 'Patch IDs are illustrative. ' +
      (gru ? 'Each patch has an independent state across the two gate calls at K=3.'
           : 'Each direction scans one image with fresh state. Backward features are realigned before fusion.')
  });
  const pt = value => fig.pt(value);
  const run = (text, size, style={}) => ({text, size:pt(size), bold:false, ...style});
  const word = (text, size=9.7) => run(text, size, {bold:true});
  const small = (text, size=8.7) => run(text, size, {color:dark});
  const math = (text, size=12.2, italic=false) => run(text,size,{font:serif,italic});
  const variable = (text, size) => math(text,size,true);
  const suffix = (text, size=12.2, italic=true) => ({...math(text,size,italic),subscript:true});
  const sym = (base, index, size=12.2) => [
    variable(base,size), suffix(index,size,/^[a-zA-Zθ]$/.test(index))
  ];
  const scriptH = size => sym('H','t',size);
  const delta = size => sym('Δ','t',size);
  const gate = size => sym('G','t',size);
  const nextH = (s=12.2) => [variable('H',s),suffix('t',s),suffix('+1',s,false)];
  const lines = (...rows) => rows.flatMap((row,index) => {
    const items = Array.isArray(row) ? [...row] : [row];
    if (index < rows.length-1) items[items.length-1] = {...items.at(-1),breakLine:true};
    return items;
  });
  const block = (id, text, x,y,w,h, family, opts={}) => {
    const node = fig.add(id,text,x,y,w,h,{
      geometry:'roundRect',fill:family.fill,stroke:family.stroke,strokeWidth:1.05,
      size:pt(9.6),pad:0,padY:0,color:ink,...opts
    });
    if (node.text) node.text.style.wrap='none';
    return node;
  };
  const label = (id,text,x,y,w,h,opts={}) => {
    const node = fig.label(id,text,x,y,w,h,{size:pt(9),padY:0,color:ink,...opts});
    node.text.style.wrap='none';
  };
  const arrow = (a,b,opts={}) => {
    fig.connect(a+'-to-'+b,a,b,{color:dark,width:1.9,...opts});
  };
  const down = {fromSide:'bottom',toSide:'top'};
  const heading = (id,text,y,width=500) =>
    label('heading.'+id,'('+id+')  '+text,9,y,width,23,{bold:true,size:pt(11.8),align:'left'});
  const divider = (id,y) => fig.path(id,[[8,y],[664,y]],{color:'#B9C5CF',width:0.9});

  function grid(id,x,cy,width,palette) {
    const side=width/3, height=id==='gates'?23:side, y=cy-height, gap=0.4;
    block(id,null,x,y,width,height*2,palette,{geometry:'rect',strokeWidth:0.9});
    const group=[id];
    for (let i=0;i<6;i++) {
      const key=id+'.patch'+(i+1), selected=i===1;
      block(key,id==='gates'?sym('g',String(i+1),12.2):String(i+1),x+(i%3)*side+gap,y+Math.floor(i/3)*height+gap,
            side-2*gap,height-2*gap,palette,{
        geometry:'rect',fill:selected ? palette.accent : palette.fill,strokeWidth:0.65,
        color:selected ? '#FFFFFF' : ink,bold:true,size:pt(8.8)
      });
      group.push(key);
    }
    fig.group(id+'.grid',group);
  }

  // (a) Numbered patches illustrate correspondence, not native token packing.
  heading('a','Looped vision encoder',5,226);
  label('backbone',model+'   ·   '+title,225,6,291,22,
        {align:'left',size:pt(9.5),color:dark});
  grid('image',9,72,54,steel);
  label('image.name','Image',5,91,62,17,{size:pt(8.5),color:dark});
  const y = guided ? 44 : 42, height = 144 - 2*y;
  block('pre',lines(word('Early'),word('ViT'),small(layers[0])),78,y,51,height,quiet);
  block('first',lines(word('First pass'),[...sym('F','θ',12.2), small('  ·  '+layers[1])],
                      small('Ungated')),155,y,86,height,sage);
  const passes = guided ? [variable('K',11.3),math(' = 2',11.3)]
                        : [variable('K',11.3),math(' − 1 ',11.3),small('times',9)];
  block('repeat',lines(word('Refinement (b)',9.4),passes),268,y,103,height,lavender);
  block('post',lines(word('Late'),word('ViT'),small(layers[2])),399,y,52,height,quiet);
  block('merge','Merger',467,52,60,40,quiet,{bold:true});
  block('llm',lines(word('Frozen'),word('LLM')),544,45,65,54,quiet);
  block('question',[word('Question ',9.2),variable('q',11.5)],530,5,93,24,steel);
  block('answer',[variable('ŷ',14)],627,55,35,34,steel);
  label('answer.name','Answer',616,91,55,17,{size:pt(8.5),color:dark});
  for (const [a,b] of [['image','pre'],['pre','first'],['first','repeat'],['repeat','post'],
                       ['post','merge'],['merge','llm'],['llm','answer']]) arrow(a,b);
  arrow('question','llm',{...down,width:1.6});
  if (guided) {
    arrow('question','repeat',{...down,kind:'elbow',width:1.45,arrowLength:'sm'});
    block('retained',[variable('X',10.8)],132,99.5,20,17,steel,{strokeWidth:0.9});
    arrow('pre','retained',{kind:'elbow',fromSide:'bottom',toSide:'left',width:1.35});
    arrow('retained','repeat',{kind:'elbow',fromSide:'right',toSide:'bottom',width:1.35,arrowLength:'sm'});
  }
  for(const [index,cx,state] of [['0',142,'X'],['1',254.5,'H'],['K',385,'Y']]) {
    label('transition.'+index,guided?[variable(state)]:sym('H',index,12.2),cx-13,47,26,20);
  }
  divider('line.a',guided?119:115);

  // (b) The gate acts on the realized difference. Direct is a separately fitted control.
  if (guided) {
    heading('b','Candidate and update',121,225);
    label('iteration',[word('Direct control   '),variable('C'),math(' = '),variable('H'),
          math(' + '),variable('s'),math('('),variable('H'),math(')'),variable('D'),
          small('    ·    '),variable('s'),small(' is patch RMS',9)],239,120,423,23,{align:'right',color:dark});
    block('state',[variable('X, H, q',13)],9,177,64,38,steel);
    block('proposal',lines([word('Proposal '),variable('P')],
          [variable('D',11.5),math(' = 0.2 tanh(',11.5),variable('WP',11.5),math(')',11.5)]),
          87,172,124,48,lavender);
    block('candidate',lines(word('Loop candidate',10),
          [variable('C'),math(' = '),...sym('F','θ'),math('('),variable('X'),math(' + '),
           variable('s'),math('('),variable('X'),math(')'),variable('D'),math(')')],
          small('Shared 12–19')),225,167,136,58,sage);
    block('difference',[variable('Δ'),math(' = '),variable('C'),math(' − '),variable('H')],375,177,82,38,steel);
    block('carry',[small('Identity  ',9),variable('H',11.5)],254,139,76,23,quiet);
    block('context',[variable('H, P')],122,239,54,30,steel);
    block('gate',gateName,344,236,144,36,lavender,{bold:true,size:pt(10.1),strokeWidth:1.3});
    block('next',[variable('Y',14)],614,177,46,38,steel);
    arrow('proposal','candidate',{width:2.1});
    arrow('candidate','difference',{width:2.1});
    arrow('state','context',{kind:'elbow',fromSide:'bottom',toSide:'left',width:1.65});
    arrow('proposal','context',{...down,width:1.65});
    arrow('context','gate',{width:1.65});
    label('current.name','State and proposal',184,228,152,20,{color:dark,size:pt(9.0)});
    label('gate.symbol',[variable('G',13)],487,228,22,21,{color:accent});
    label('update',[variable('Y',13),math(' = ',13),variable('H',13),math(' + ',13),variable('G',13),
          run(' ⊙ ',12,{font:'DejaVu Sans'}),variable('Δ',13)],523,229,141,26);
    label('broadcast','One scalar per patch',523,255,141,18,{color:dark,size:pt(8.9)});
  } else {
    heading('b','One refinement step',121,325);
    label('iteration',[variable('t'),math(' = 1, …, '),variable('K'),math(' − 1')],474,120,188,23,
          {align:'right',color:dark});
    block('state',scriptH(14),18,175,62,38,steel);
    block('carry','Identity',287,139,76,23,quiet,{size:pt(8.9)});
    block('proposal',lines(word('Shared ViT proposal',10.4),
         [...delta(),math(' = '),...sym('F','θ'),math('('),...scriptH(),
          math(') − '),...scriptH()]),111,167,165,54,sage);
    block('difference',delta(13),301,177,48,34,steel);
    block('gate',gateName,253,236,144,36,lavender,{bold:true,size:pt(10.1),strokeWidth:1.3});
    block('next',nextH(14),577,175,78,38,steel);
    arrow('proposal','difference',{width:2.1});
    arrow('state','gate',{kind:'elbow',fromSide:'bottom',toSide:'left',width:1.65});
    label('current.name','Current state',86,228,126,20,{color:dark,size:pt(9.0)});
    label('gate.symbol',gate(),396,228,28,21,{color:accent});
    label('update',[...nextH(13),math(' = ',13),...scriptH(13),math(' + ',13),...gate(13),
                    run(' ⊙ ',12,{font:'DejaVu Sans'}),...delta(13)],445,229,218,26);
    label('broadcast','One scalar per token',444,255,220,18,{color:dark,size:pt(8.9)});
  }
  const [mul,add,top] = guided ? [498,558,182] : [411,494,180];
  block('multiply','•',mul,top,28,28,white,{size:pt(16.0),bold:true,strokeWidth:1.5});
  block('add','+',add,top,28,28,white,{size:pt(16.0),strokeWidth:1.5});
  arrow('state','proposal',{width:2.1});
  arrow('difference','multiply',{width:2.1});
  arrow('state','carry',{kind:'elbow',fromSide:'top',toSide:'left',width:1.75});
  arrow('carry','add',{kind:'elbow',fromSide:'right',toSide:'top',width:1.75});
  arrow('difference','gate',{...down,width:1.65});
  arrow('gate','multiply',{kind:'elbow',fromSide:'right',toSide:'bottom',color:accent,width:2.05});
  arrow('multiply','add',{width:2.1});
  arrow('add','next',{width:2.1});
  divider('line.b',286);

  if (!gru) {
    // (c) Keep patch IDs aligned, reverse the lower scan's arrows only.
    heading('c','Bidirectional Mamba-2 gate',292,335);
    label('scope',guided?'Width 128   ·   Independent scans per image':'Independent scans per image and step',325,293,337,22,
          {color:dark,align:'right',size:pt(9.1)});
    if (guided) {
      block('concat',[variable('H, Δ, P')],8,373,58,36,steel);
      block('project',lines(word('Project',8.8),[math('+ '),variable('P')],word('LN',8.8)),78,362,57,58,lavender);
      block('raster',lines(word('Raster',8.8),word('order',8.8)),147,370,52,42,quiet);
      arrow('concat','project',{width:1.6});
      arrow('project','raster',{width:1.6});
    } else {
      block('concat',[math('[',12.2),...scriptH(12.2),math(', ',12.2),...delta(12.2),math(']',12.2)],
            8,373,56,36,steel);
      block('raster',lines(word('Raster',8.8),word('order',8.8)),77,370,52,42,quiet);
      block('project',lines(word('Linear',9),word('LN',9),
            [variable('d',12.2),suffix('g',12.2),math(' = 128',10.6)]),142,363,57,56,lavender);
      arrow('concat','raster',{width:1.6});
      arrow('raster','project',{width:1.6});
    }
    for (const [id,cy] of [['forward',357],['backward',425]]) {
      const forward=id==='forward';
      block(id,null,219,cy-29,178,58,lavender);
      label(id+'.label',forward?'Mamba-2 forward':'Mamba-2 backward',
            220,cy-27,176,22,{size:pt(9.8),bold:true});
      const members=[id,id+'.label'];
      for (let i=0;i<6;i++) {
        const key=id+'.token'+(i+1), selected=i===1;
        block(key,String(i+1),226+i*29,cy-1,19,21,steel,{
          geometry:'rect',strokeWidth:0.85,fill:selected?steel.accent:steel.fill,
          color:selected?'#FFFFFF':ink,bold:true,size:pt(8.9)
        });
        members.push(key);
      }
      for (let i=1;i<=5;i++) {
        const a=id+'.token'+i,b=id+'.token'+(i+1);
        const source=forward?a:b,target=forward?b:a;
        arrow(source,target,{width:1.3,fromSide:forward?'right':'left',toSide:forward?'left':'right'});
        members.push(source+'-to-'+target);
      }
      fig.group(id+'.strip',members);
      arrow(guided?'raster':'project',id,{kind:'elbow',width:1.5});
    }
    if (guided) {
      block('fuse',lines(word('Align',8.9),word('Fuse',8.9)),417,370,45,42,lavender);
      block('readout','Linear',472,373,43,36,lavender,{bold:true,size:pt(8.7)});
      block('native',lines(word('Native',8.6),word('order',8.6)),525,370,47,42,quiet);
      block('sigmoid',[variable('σ',13.5)],582,376,22,30,lavender);
      arrow('native','sigmoid',{width:1.3});
    } else {
      block('fuse',lines(word('Align',8.9),word('Concat',8.9),word('Linear',8.9)),417,362,55,58,lavender);
      block('readout',lines(word('Linear',8.75),word('Sigmoid',8.35)),485,370,51,42,lavender);
      block('native',lines(word('Native',8.9),word('order',8.9)),549,370,52,42,quiet);
    }
    grid('gates',614,391,51,lavender);
    label('gates.symbol',guided?[variable('G',13)]:gate(13),610,340,59,25,{color:accent});
    label('gates.shape',[variable('N',11.2),math(' × 1',11.2)],610,416,59,23);
    arrow('forward','fuse',{kind:'elbow',width:1.5});
    arrow('backward','fuse',{kind:'elbow',width:1.5});
    arrow('fuse','readout',{width:guided?1.3:1.6});
    arrow('readout','native',{width:guided?1.3:1.6});
    arrow(guided?'sigmoid':'native','gates',{width:guided?1.3:1.6});
  } else {
    // (c) A single token at K=3. State travels horizontally, scalar outputs vertically.
    heading('c','Per-token GRU across depth',292,340);
    label('scope',[variable('K',11.7),math(' = 3',11.7),small('    ·    Two gate calls',9.1)],352,293,310,22,
          {align:'right',color:dark});
    grid('patch',16,382,63,steel);
    label('patch.name','Patch 2',9,407,77,20,{size:pt(9),bold:true});
    label('patch.detail','One token',8,426,79,18,{size:pt(8.4),color:dark});
    fig.path('patch.guide',[[95,341],[95,444]],{color:'#BDC8D1',width:0.8,dashed:true});
    block('initial',[...sym('s','0'),math(' = 0')],111,367,52,32,steel);
    for (const [i,x] of [[1,184],[2,347]]) {
      const n=String(i);
      block('input'+n,sym('z',n),x+23,322,36,24,steel);
      block('cell'+n,lines(word('GRUCell',9.6),small('Shared',8.3)),x,363,82,40,lavender);
      block('memory'+n,sym('s',n,12.7),x+100,367,36,32,lavender);
      block('head'+n,[word('Linear',9),run(' → ',10.5),variable('σ',12)],x+21,423,97,30,lavender);
      block('scalar'+n,sym('g',n,12.7),x+133,423,29,30,steel);
      arrow('input'+n,'cell'+n,{...down,width:1.6});
      arrow('cell'+n,'memory'+n,{width:1.8,color:accent});
      arrow('memory'+n,'head'+n,{kind:'elbow',fromSide:'bottom',toSide:'top',width:1.5});
      arrow('head'+n,'scalar'+n,{width:1.65,color:accent});
    }
    arrow('initial','cell1',{width:1.8,color:accent});
    arrow('memory1','cell2',{width:1.8,color:accent});
    fig.path('detail.rule',[[520,333],[520,453]],{color:'#BDC8D1',width:0.85});
    label('definition.input','Gate input',530,330,134,21,{bold:true,size:pt(9.3)});
    label('definition.z',[...sym('z','t',12.2),math(' = LN(',12.2),variable('W',12.2),
           suffix('in',12.2,false),math('[',12.2),...sym('h','t',12.2),math(', ',12.2),
           ...sym('δ','t',12.2),math('])',12.2)],524,350,146,27);
    label('definition.state','State width',529,388,136,19,{size:pt(9.3),bold:true});
    label('definition.width','128 per patch',529,407,136,19,{size:pt(9.0),color:dark});
    label('definition.reset','Reset per image',528,429,138,19,{size:pt(8.8),color:dark});
  }
  return fig;
}

for (const variant of ['bimamba','gru','architecture']) {
  const fig = makeDiagram(variant);
  await fig.export(path.join(root,variant+'.raw.pptx'));
}
