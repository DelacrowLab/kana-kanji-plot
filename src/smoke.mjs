import fs from 'node:fs/promises';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { pathToFileURL } from 'node:url';
import { setTimeout as delay } from 'node:timers/promises';

const chrome = process.argv[2];
const html = path.resolve(process.argv[3]);
const work = path.resolve(process.argv[4]);
await fs.mkdir(work, { recursive: true });
const profile = await fs.mkdtemp(path.join(work, 'chrome-'));
const downloads = path.join(profile, 'downloads');
await fs.mkdir(downloads);

const processChrome = spawn(chrome, [
  '--headless=new', '--disable-gpu', '--disable-extensions', '--no-first-run',
  '--no-default-browser-check', '--remote-debugging-port=0', `--user-data-dir=${profile}`,
  '--window-size=1280,860', 'about:blank',
], { stdio: 'ignore', windowsHide: true });

async function eventually(action, explanation) {
  for (let count = 0; count < 100; count++) {
    try {
      const result = await action();
      if (result) return result;
    } catch {
      // Chrome may still be starting, navigating, or completing the download.
    }
    await delay(100);
  }
  throw new Error(explanation);
}

async function readDownload(character, extension) {
  const name = `筆順プロット-${character}-U${Array.from(character, ch => ch.codePointAt(0).toString(16).toUpperCase()).join('-')}.${extension}`;
  return eventually(async () => {
    const bytes = await fs.readFile(path.join(downloads, name));
    // Chrome may create the destination before the final bytes have been written.
    if (extension === 'zip') return bytes.length >= 22 && bytes.readUInt32LE(bytes.length - 22) === 0x06054b50 && bytes;
    const complete = extension === 'svg'
      ? bytes.toString('utf8').trimEnd().endsWith('</svg>')
      : bytes.subarray(-8, -4).toString('ascii') === 'IEND';
    return complete && bytes;
  }, `Download did not finish: ${name}`);
}

let connection;
try {
  const portFile = path.join(profile, 'DevToolsActivePort');
  const port = await eventually(async () => (await fs.readFile(portFile, 'utf8')).split('\n')[0], 'Chrome debug port unavailable');
  const tab = await eventually(async () => {
    const entries = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
    return entries.find(entry => entry.type === 'page');
  }, 'Chrome tab unavailable');
  connection = new WebSocket(tab.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    connection.addEventListener('open', resolve, { once: true });
    connection.addEventListener('error', reject, { once: true });
  });

  const pending = new Map();
  const browserErrors = [];
  let sequence = 0;
  connection.addEventListener('message', event => {
    const response = JSON.parse(event.data);
    if (response.method === 'Runtime.exceptionThrown') {
      browserErrors.push(response.params.exceptionDetails.text);
    }
    const waiter = pending.get(response.id);
    if (!waiter) return;
    clearTimeout(waiter.timer);
    pending.delete(response.id);
    if (response.error) waiter.reject(new Error(response.error.message));
    else waiter.resolve(response.result);
  });

  function cdp(method, params = {}, timeout = 120000) {
    const id = ++sequence;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error(`${method} timed out`)), timeout);
      pending.set(id, { resolve, reject, timer });
      connection.send(JSON.stringify({ id, method, params }));
    });
  }

  async function run(expression, userGesture = false, timeout) {
    const response = await cdp('Runtime.evaluate', { expression, returnByValue: true, userGesture, awaitPromise: true }, timeout);
    if (response.exceptionDetails) {
      throw new Error(response.exceptionDetails.exception?.description ?? response.exceptionDetails.text);
    }
    return response.result.value;
  }

  await cdp('Runtime.enable');
  await cdp('Page.enable');
  await cdp('Emulation.setFocusEmulationEnabled', {enabled: true});
  await cdp('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: downloads });
  await cdp('Page.navigate', { url: pathToFileURL(html).href });
  await eventually(() => run(`document.readyState === 'complete' && !!document.querySelector('#every button')`), 'App unavailable or UI failed to start');

  const tested = await run(`(() => {
    const assert = (want, message) => { if (!want) throw new Error(message); };
    const input = document.getElementById('character');
    const preview = document.getElementById('preview');
    const svg = document.getElementById('export');
    const png = document.getElementById('export-png');
    const ctx = document.createElement('canvas').getContext('2d');
    const data = JSON.parse(document.getElementById('glyph-data').textContent);
    const meta = document.getElementById('metadata');
    const enter = value => { input.value = value; input.dispatchEvent(new InputEvent('input', {bubbles: true})); };
    const markers = id => preview.querySelector('g[id="' + id + '"]');

    const chooseGroup = key => {
      const group = document.getElementById('catalog-group');
      group.click();
      document.querySelector('#categories [data-group=' + key + ']').click();
    };
    assert(document.title === '筆順プロット' && !document.querySelector('header, h1'), 'title mismatch');
    assert(document.getElementById('tone').value === '25', 'default opacity');
    const background = document.querySelector('#save input[type="checkbox"][role="switch"]');
    assert(background && !background.checked && background.getAttribute('aria-label').includes('透明'),
      'expected a transparent background switch, initially off');
    assert(dotSize.valueAsNumber === (Number(dotSize.min) + Number(dotSize.max)) / 2 && pointPercent() === 100, 'slider midpoint');
    const toolSections = [...document.querySelectorAll('#tools-slot > section')];
    assert(toolSections.at(-1).id === 'stroke-panel', 'stroke list must be last');
    assert(document.getElementById('every') && groupSelect.textContent.includes('全て'), 'initial catalog');
    const clear = document.getElementById('clear-character');
    const empty = () => !input.value && !meta.textContent && !preview.querySelector('path') &&
      !document.querySelector('#rows tr') && svg.disabled && png.disabled && clear?.hidden;
    assert(empty(), 'start with an empty input and no glyph heading');
    enter('木　心');
    assert(!clear.hidden && preview.querySelectorAll('path').length === 2, 'clear button for multi-letter input');
    clear.click();
    assert(empty() && document.activeElement === input, 'clear all and return focus to input');
    enter('abc');
    clear.click();
    assert(empty() && !status.classList.contains('is-error'), 'clear invalid input');
    const sheet = preview.closest('.sheet');
    assert(getComputedStyle(sheet).backgroundImage === 'none', 'white preview');
    const saveTop = png.getBoundingClientRect().top;
    background.click();
    assert(background.checked && getComputedStyle(sheet).backgroundImage.includes('gradient'), 'transparency preview');
    assert(png.getBoundingClientRect().top === saveTop, 'switch moved the export buttons');
    document.querySelector('[data-paper="transparent"]').click();
    assert(background.checked, 'transparent label must not undo the selection');
    document.querySelector('[data-paper="white"]').click();
    assert(!background.checked && getComputedStyle(sheet).backgroundImage === 'none', 'white preview not restored');
    assert([png,svg].every(button => button.querySelector('.save-format svg')), 'missing save icon');
    assert(document.querySelector('#stroke-panel .heading small').textContent === '240 × 240', 'coordinate dimensions');
    chooseGroup('common');
    const common = Array.from(data.collections.common.characters);
    assert(common.length === 2136 && new Set(common).size === 2136 && grid.childElementCount === 2136, 'common catalog coverage');
    enter('木');
    assert(grid.id === 'common' && grid.childElementCount === 2136, 'educational member left common catalog');
    document.getElementById('next').click();
    assert(grid.id === 'common' && meta.textContent === common[common.indexOf('木')+1], 'common catalog navigation');
    enter('𠮟');
    assert(grid.id === 'common' && !document.getElementById('prev').disabled, 'supplementary member left common catalog');
    enter('あ');
    assert(grid.id === 'hiragana', 'input outside common catalog');
    chooseGroup('jis1');
    assert(grid.childElementCount === 2965 && grid.firstElementChild.textContent === '亜' &&
      grid.lastElementChild.textContent === '腕', 'JIS level-one order or coverage');
    enter('剥');
    assert(grid.id === 'jis1' && preview.querySelector('path').getAttribute('d') === data.glyphs['剥'].outline, 'JIS glyph variant');
    document.getElementById('next').click();
    assert(meta.textContent === data.collections.jis1.characters.split('剥')[1][0], 'JIS navigation');
    chooseGroup('jis2');
    assert(grid.childElementCount === 3390 && grid.firstElementChild.textContent === '弌' &&
      grid.lastElementChild.textContent === '熙', 'JIS level-two coverage and order');
    enter('弌');
    document.getElementById('next').click();
    assert(meta.textContent === '丐' && grid.id === 'jis2', 'JIS level-two navigation');
    enter('熙');
    assert(document.getElementById('next').disabled, 'JIS level-two last character');
    chooseGroup('jis1');
    enter('𠮟');
    assert(grid.id === 'joyo' && meta.textContent === '𠮟', 'common-use variant');
    chooseGroup('every');
    const completeGrid = document.getElementById('every');
    assert(completeGrid.childElementCount === Object.keys(data.glyphs).length, 'incomplete all-character catalog');
    completeGrid.lastElementChild.click();
    assert(completeGrid.isConnected && completeGrid.id === 'every' && document.getElementById('next').disabled, 'all filter or navigation lost');
    chooseGroup('grade1');
    enter('きゃく');
    assert(meta.textContent === 'きゃく' && preview.viewBox.baseVal.width === 572, 'three-character frame');
    const paths = [...preview.querySelectorAll('path')];
    assert(paths.length === 3 && paths[1].transform.baseVal.getItem(0).matrix.f > paths[0].transform.baseVal.getItem(0).matrix.f, 'small kana baseline');
    assert(new Set([...preview.querySelectorAll('[id]')].map(node => node.id)).size === preview.querySelectorAll('[id]').length, 'duplicate SVG IDs');
    let seen = 0;
    let dots = 0;
    let oddPositionCount = 0;
    for (const [character, glyph] of Object.entries(data.glyphs)) {
      enter(character);
      assert(!svg.disabled && meta.textContent.includes(character), 'failed to display ' + character);
      assert(preview.querySelector('path').getAttribute('d') === glyph.outline, 'incorrect outline');
      const sizes = new Set([...preview.querySelectorAll('circle')].map(dot => dot.getAttribute('r')));
      assert(sizes.size === 1, 'mixed marker sizes in ' + character);
      const outline = new Path2D(glyph.outline);
      const checkDisk = (x,y,r) => {
        assert(r > 0 && r <= 4 && ctx.isPointInPath(outline,x,y), 'invalid disk ' + character);
        for (let i=0; i<128; i++) {
          const theta = i*Math.PI/64;
          assert(ctx.isPointInPath(outline, x+r*Math.cos(theta), y+r*Math.sin(theta)), 'disk outside actual Bézier path ' + character);
        }
      };
      for (const role of ['始点', '終点']) {
        assert(markers(role).children.length === glyph.strokes.length, 'incorrect circles for ' + character);
        assert(getComputedStyle(markers(role).firstElementChild).fill === 'rgb(224, 24, 35)', 'marker is not red');
        for (const [index,circle] of [...markers(role).children].entries()) {
          const x = circle.cx.baseVal.value, y = circle.cy.baseVal.value, r = circle.r.baseVal.value;
          checkDisk(x,y,r);
          const original = glyph.originalPoints?.[2*index+(role==='終点'?1:0)];
          if (original) checkDisk(original[0],original[1],r);
        }
        dots += markers(role).children.length;
      }
      const rendered = [...preview.querySelectorAll('circle')];
      assert(rendered.length % 2 === 0, 'odd number of plotted endpoints: ' + character);
      const positions = new Set(rendered.map(dot => [dot.cx.baseVal.value, dot.cy.baseVal.value].join(',')));
      if (positions.size % 2) oddPositionCount++;
      seen++;
    }
    assert(seen === 6540 && dots === 158110, 'coverage mismatch');
    assert(!document.getElementById('align-contacts'), 'obsolete alignment switch');
    for (const [ch, stroke, side, x, y] of [
      ['症', 1, 1, 128.79, 68.31], ['王', 2, 0, 119.69, 59.09],
      ['王', 2, 1, 119.69, 180.96], ['買', 3, 1, 99.5, 79.5],
      ['買', 4, 1, 138, 79.5], ['買', 8, 0, 71, 118.5], ['買', 9, 0, 71, 139],
    ]) {
      enter(ch);
      const dot = markers(side ? '終点' : '始点').children[stroke-1];
      assert(+dot.getAttribute('cx') === x && +dot.getAttribute('cy') === y, 'junction coordinates ' + ch);
      const cell = rows.querySelectorAll('tr')[stroke-1].cells[1+side];
      assert(cell.textContent === [x,y].map(v => v.toFixed(1)).join(', '), 'junction table ' + ch);
    }
    for (const [raw, normalized] of [['か\\u3099','が'],['ﾊﾟ','パ'],['ｳﾞ','ヴ'],['  あ  ','  あ  ']]) {
      enter(raw);
      assert(meta.textContent === normalized, 'normalization failed for ' + raw);
    }
    for(const [index,c] of [...'木引漢茨囲臓'].entries()){
      const grade='grade'+(index+1);
      chooseGroup(grade);
      assert(!document.getElementById(grade).hidden, 'grade tab failed: '+grade);
      [...document.getElementById(grade).children].find(b=>b.textContent===c).click();
      assert(meta.textContent===c && preview.querySelectorAll('circle').length===2*data.glyphs[c].strokes.length,'grade selection failed: '+c);
    }
    chooseGroup('joyo');
    assert(document.getElementById('joyo').childElementCount === 1110, 'missing supplementary glyphs');
    reading.value = 'うつ';
    reading.dispatchEvent(new Event('input'));
    assert([...grid.children].some(button => button.textContent === '鬱'), 'reading filter failed');
    reading.value = 'zz';
    reading.dispatchEvent(new Event('input'));
    assert(grid.childElementCount === 0 && !document.getElementById('no-results').hidden, 'no results state');
    enter('𠮟');
    assert(meta.textContent === '𠮟' && grid.childElementCount === 1110 && markers('始点').children.length === 5, 'supplementary input failed');
    const position = Array.from(data.groups.joyo).indexOf('𠮟');
    document.getElementById('next').click();
    assert(meta.textContent === Array.from(data.groups.joyo)[position+1], 'non-BMP navigation failed');
    document.getElementById('prev').click();
    assert(meta.textContent === '𠮟', 'non-BMP backwards navigation failed');
    for (const c of Object.keys(data.glyphs)) {
      assert(normalizeInput(c) === c, 'catalog character folded: ' + c);
    }
    for (const c of data.groups.hiragana + data.groups.katakana) {
      assert(normalizeInput(c.normalize('NFD')) === c, 'decomposed kana mismatch: ' + c);
    }
    enter('ｶﾞはﾟｷｬｰ');
    assert(meta.textContent === 'ガぱキャー' && preview.querySelectorAll('path').length === 5, 'mixed-width kana lookup');
    enter('神');
    assert(status.textContent.includes('神') && !preview.querySelector('path') && svg.disabled, 'unlisted variant silently substituted');
    enter('叱剥頬');
    assert(meta.textContent === '叱剥頬' && preview.querySelectorAll('path').length === 3, 'input variants failed');
    chooseGroup('grade6');
    const sixth = document.getElementById('grade6');
    const tabStops = () => [...sixth.children].filter(button => button.tabIndex === 0);
    assert(tabStops().length === 1, 'grade catalog needs one tab stop');
    tabStops()[0].focus();
    document.activeElement.dispatchEvent(new KeyboardEvent('keydown', {key: 'Home', bubbles: true}));
    document.activeElement.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowRight', bubbles: true}));
    assert(document.activeElement === sixth.children[1] && tabStops()[0] === sixth.children[1], 'arrow navigation');
    assert(input.placeholder === '1〜8文字' && !input.hasAttribute('maxlength') && input.getAttribute('aria-label') && !document.querySelector('label[for="character"]'), 'compact, accessible character input');
    enter('');
    chooseGroup('every');
    appendMode.click();
    const tap = ch => [...grid.children].find(button => button.textContent === ch).click();
    tap('人'); tap('人');
    assert(input.value === '' && !preview.querySelector('path'), 'undo last character to empty');
    tap('人'); tap('木'); tap('人');
    assert(input.value === '人木人', 'nonconsecutive duplicates allowed');
    tap('心'); tap('𠮟');
    assert(input.value === '人木人心𠮟' && meta.textContent === input.value && preview.viewBox.baseVal.width === 904, 'append five characters');
    tap('𠮟');
    assert(input.value === '人木人心' && meta.textContent === input.value && preview.viewBox.baseVal.width === 738, 'undo fifth character');
    enter('人木');
    tap('𠮟'); tap('𠮟');
    assert(input.value === '人木', 'undo supplementary character');
    tap('人'); enter('人'); tap('人');
    assert(input.value === '人人', 'manual input clears previous catalog click');
    appendMode.click(); tap('人'); tap('人');
    assert(input.value === '人', 'replace mode preserves repeated selection');
    assert(document.querySelector('footer').textContent.includes('DelacrowLab') &&
      document.querySelector('#credits').textContent.includes('DelacrowLab'), 'missing HTML credit');
    enter('あおいうえお');
    assert(preview.querySelectorAll('path').length === 6, 'six letters accepted');
    enter(' 木　');
    assert(preview.viewBox.baseVal.width === 489 && preview.querySelector('path').getCTM() &&
      preview.querySelector('path').transform.baseVal.getItem(0).matrix.e === 83 &&
      !prev.parentElement.hidden && !svg.disabled, 'single letter and outer spaces');
    next.click();
    assert(input.value.startsWith(' ') && input.value.endsWith('　') && input.value !== ' 木　', 'navigation keeps spaces');
    enter('木  木　木');
    const xs = [...preview.querySelectorAll('path')].map(path => path.transform.baseVal.getItem(0).matrix.e);
    assert(xs.length === 3 && Math.abs(xs[1]-xs[0]-332) < 0.001 && Math.abs(xs[2]-xs[1]-332) < 0.001, 'space widths');
    enter('森 木木　森木人心 ');
    appendMode.click();
    tap('𠮟');
    const eight = '森 木木　森木人心 𠮟';
    assert(input.value === eight && preview.viewBox.baseVal.width === 1734 &&
      classification.textContent.startsWith('8文字') && document.querySelectorAll('.row-group').length === 8 &&
      [...document.querySelectorAll('.row-group')].at(-1).textContent === '8文字目　𠮟', 'eight letters with spaces');
    tap('𠮟');
    assert(input.value === '森 木木　森木人心 ', 'undo keeps trailing space');
    tap('𠮟');
    appendMode.click();
    chooseGroup('grade6');
    appendMode.click();
    sixth.children[1].click();
    assert(status.classList.contains('is-error'), 'append limit warning');
    appendMode.click();
    assert(!status.classList.contains('is-error') && !sixth.hidden && meta.textContent === eight, 'stale append warning');
    enter('森');
    assert(meta.textContent === '森' && document.querySelectorAll('#rows tr').length === 12 && !document.getElementById('grade1').hidden && document.getElementById('grade1').children.length === 80, 'grade 1 lookup failed');
    document.querySelector('#rows button[value="12"]').click();
    assert(preview.querySelectorAll('circle').length === 2 && markers('始点').firstChild.id === '始点-12', 'single stroke filter failed');
    document.querySelector('#rows button[value="2"]').click();
    assert(markers('始点').firstChild.id === '始点-2', 'stroke switch failed');
    meta.click();
    assert(!document.querySelector('#rows [aria-pressed="true"]') && markers('始点').children.length === 12, 'outside click must clear stroke selection');
    for (const invalid of ['麒麟龘','ab','あおいうえおかきく','あおい　うえお かきく',' 　','', '<b>']) {
      enter(invalid);
      assert(svg.disabled && png.disabled && !preview.querySelector('path'), 'invalid input was displayed: ' + invalid);
    }
    enter('あ');
    input.dispatchEvent(new CompositionEvent('compositionstart', {bubbles:true}));
    enter('n');
    assert(meta.textContent === 'あ', 'IME preview changed before composition ended');
    input.value = 'ん';
    input.dispatchEvent(new CompositionEvent('compositionend', {bubbles:true}));
    assert(meta.textContent === 'ん' && document.querySelectorAll('#rows tr').length === 1, 'IME commit was not displayed');
    chooseGroup('katakana');
    assert(!document.getElementById('katakana').hidden, 'katakana catalog did not open');
    [...document.getElementById('katakana').children].find(b => b.textContent === 'パ').click();
    assert(meta.textContent === 'パ' && document.querySelectorAll('#rows tr').length === 3, 'catalog selection failed');
    document.getElementById('show-starts').click();
    assert(markers('始点').getAttribute('display') === 'none' && !markers('終点').hasAttribute('display'), 'start/end switches interfere');
    const tone = document.getElementById('tone');
    for (const level of [0,100,37]) {
      tone.value = level;
      tone.dispatchEvent(new Event('input'));
      assert(Number(getComputedStyle(markers('文字')).fillOpacity) === level/100, 'glyph opacity mismatch');
      assert(getComputedStyle(markers('終点')).fillOpacity === '1', 'opacity affected markers');
      assert(document.getElementById('tone-value').value === level+'%', 'slider label mismatch');
    }
    return {characters:seen,circles:dots,oddPositionCount};
  })()`, false, 420000);

  await run(`document.getElementById('export').click()`, true);
  const file = (await readDownload('パ', 'svg')).toString('utf8');
  const exported = await run(`(() => {
    const xml = new DOMParser().parseFromString(${JSON.stringify(file)}, 'image/svg+xml');
    const root = xml.documentElement;
    const starts = xml.getElementById('始点');
    const ends = xml.getElementById('終点');
    if (root.localName !== 'svg' || root.getAttribute('width') !== '1200') throw new Error('invalid SVG');
    if (xml.getElementById('背景')?.getAttribute('fill') !== '#fff') throw new Error('missing default white background');
    if (xml.getElementById('文字').children.length !== 1 || starts.children.length !== 3 || ends.children.length !== 3) throw new Error('incorrect exported layers');
    if (starts.hasAttribute('display') || ends.hasAttribute('display')) throw new Error('preview switches altered SVG');
    if (xml.getElementById('文字').getAttribute('fill-opacity') !== '0.37') throw new Error('SVG opacity mismatch');
    if (starts.getAttributeNS('http://www.inkscape.org/namespaces/inkscape', 'groupmode') !== 'layer') throw new Error('missing layer attributes');
    if (starts.lastElementChild.getAttribute('cx') !== ends.lastElementChild.getAttribute('cx') || starts.lastElementChild.getAttribute('cy') !== ends.lastElementChild.getAttribute('cy')) throw new Error('semivoicing circle endpoints do not coincide');
    return [starts.children.length, ends.children.length];
  })()`);
  await fs.writeFile(path.join(work, 'affinity-test-pa.svg'), file);
  await run(`document.querySelector('[data-paper="transparent"]').click(); document.getElementById('export-png').click()`, true);
  const pngBytes = await readDownload('パ', 'png');
  const pngVerified = await run(`(async () => {
    const image = new Image();
    image.src = 'data:image/png;base64,' + ${JSON.stringify(pngBytes.toString('base64'))};
    await image.decode();
    if (image.width !== 1200 || image.height !== 1200) throw new Error('incorrect PNG size');
    const canvas = document.createElement('canvas');
    canvas.width = image.width; canvas.height = image.height;
    const context = canvas.getContext('2d');
    context.drawImage(image,0,0);
    const pick = (x,y) => [...context.getImageData(Math.round(x*5),Math.round(y*5),1,1).data];
    const [sx,sy,ex,ey] = DATA.glyphs['パ'].strokes[0];
    if (pick(0,0)[3] !== 0 || Math.abs(pick(sx,sy)[3]-94)>1) throw new Error('PNG background, glyph opacity or hidden start incorrect');
    if (pick(ex,ey).join(',') !== '224,24,35,255') throw new Error('missing red end in PNG');
    return true;
  })()`);

  await run(`(() => { chooseCharacter('森'); document.querySelector('#rows button[value="12"]').click(); document.getElementById('export').click(); })()`,true);
  await run(`document.getElementById('export-png').click()`,true);
  for (const ext of ['svg','png']) {
    const bytes = await readDownload('森', ext);
    if(ext==='svg' && (bytes.toString('utf8').match(/<circle /g)||[]).length!==24) throw new Error('kanji SVG omitted a stroke');
    if(ext==='png' && bytes.readUInt32BE(16)!==1200) throw new Error('invalid kanji PNG dimensions');
    if(ext==='png'){
      await run(`(async()=>{const im=new Image();im.src='data:image/png;base64,'+${JSON.stringify(bytes.toString('base64'))};await im.decode();const canvas=document.createElement('canvas');canvas.width=canvas.height=1200;const ctx=canvas.getContext('2d');ctx.drawImage(im,0,0);const alpha=(s)=>{const [,,x,y]=DATA.glyphs['森'].strokes[s];return ctx.getImageData(Math.round(x*5),Math.round(y*5),1,1).data[3]};if(alpha(11)!==255||Math.abs(alpha(0)-94)>1)throw new Error('PNG selection did not match selected kanji stroke');})()`);
    }
  }
  await run(`(() => { chooseCharacter('臓'); document.getElementById('show-starts').click(); document.getElementById('export').click(); })()`,true);
  await run(`document.getElementById('export-png').click()`,true);
  for (const ext of ['svg','png']) {
    const bytes = await readDownload('臓', ext);
    if (ext==='svg') {
      const matches=await run(`(() => {
        const doc=new DOMParser().parseFromString(${JSON.stringify(bytes.toString('utf8'))},'image/svg+xml');
        const g=DATA.glyphs['臓'];
        return doc.getElementById('文字').firstElementChild.getAttribute('d')===g.outline &&
          ['始点','終点'].every((role,k)=> {
            const circles=[...doc.getElementById(role).children];
            return circles.length===g.strokes.length && circles.every((dot,i)=>
              Number(dot.getAttribute('cx'))===g.strokes[i][2*k] && Number(dot.getAttribute('cy'))===g.strokes[i][2*k+1]);
          });
      })()`);
      if (!matches) throw new Error('incorrect grade 6 SVG layers');
    } else if (bytes.readUInt32BE(16)!==1200 || bytes.readUInt32BE(20)!==1200) throw new Error('invalid grade 6 PNG');
  }
  await run(`(async () => {
    chooseCharacter('木木木');
    const size = document.getElementById('dot-size'), color = document.getElementById('dot-color');
    size.value = '150'; size.dispatchEvent(new Event('input'));
    color.value = '#256599'; color.dispatchEvent(new Event('input'));
    document.querySelector('#rows button[value="5"]').click();
    const white = document.querySelector('[data-paper="white"]');
    white.click();
    const readSvg = async visible => new DOMParser().parseFromString(
      await makeExportSvg('木木木', visible).text(), 'image/svg+xml');
    const full = await readSvg(false), shown = await readSvg(true);
    if (full.documentElement.getAttribute('width') !== '2860' || !full.getElementById('背景')
        || full.querySelectorAll('circle').length !== 24 || shown.querySelectorAll('circle').length !== 2
        || shown.getElementById('始点-2-1').getAttribute('r') !== '6'
        || shown.getElementById('筆順の始点と終点').getAttribute('fill') !== '#256599') {
      throw new Error('run export, marker settings or selected stroke mismatch');
    }
    document.querySelector('[data-paper="transparent"]').click();
    if ((await readSvg(false)).getElementById('背景')) throw new Error('SVG background should be transparent');
    const letterToggle = document.getElementById('show-letter');
    if (!letterToggle.checked) throw new Error('letter should start visible');
    tone.value = '68'; tone.dispatchEvent(new Event('input'));
    letterToggle.click();
    if (tone.value !== '68' || tone.disabled || getComputedStyle(preview.querySelector('[id="文字"]')).display !== 'none')
      throw new Error('letter toggle changed opacity control');
    for (const visibleOnly of [false,true]) {
      const xml = await readSvg(visibleOnly);
      if (xml.getElementById('文字').getAttribute('display') !== 'none' ||
          xml.querySelectorAll('circle').length !== (visibleOnly ? 2 : 24)) throw new Error('hidden glyph export');
    }
    tone.value = '41'; tone.dispatchEvent(new Event('input'));
    if (getComputedStyle(preview.querySelector('[id="文字"]')).display !== 'none') throw new Error('slider revealed glyph');
    letterToggle.click();
    if (getComputedStyle(preview.querySelector('[id="文字"]')).fillOpacity !== '0.41' ||
        preview.querySelector('[id="文字"]').hasAttribute('display')) throw new Error('restored opacity');
    size.value = '100'; color.value = '#e01823'; tone.value = '25'; tone.dispatchEvent(new Event('input'));
  })()`);
  await run(`(() => {
    chooseCharacter('𠮟鬱頰');
    document.querySelector('[data-paper="white"]').click();
    document.getElementById('export').click();
  })()`, true);
  const joyoSvg = (await readDownload('𠮟鬱頰', 'svg')).toString('utf8');
  if ((joyoSvg.match(/<circle /g) || []).length !== 100 || !joyoSvg.includes('id="背景"')) {
    throw new Error('Mixed supplementary SVG export failed');
  }
  await run(`document.querySelector('[data-paper="transparent"]').click(); document.getElementById('export-png').click();`, true);
  const joyoPng = await readDownload('𠮟鬱頰', 'png');
  if (joyoPng.readUInt32BE(16) !== 2860 || joyoPng.readUInt32BE(20) !== 1200) throw new Error('Supplementary PNG dimensions');
  await run(`(async () => {
    const image = new Image();
    image.src = 'data:image/png;base64,' + ${JSON.stringify(joyoPng.toString('base64'))};
    await image.decode();
    const ctx = document.createElement('canvas').getContext('2d');
    ctx.drawImage(image,0,0);
    if (ctx.getImageData(0,0,1,1).data[3] !== 0) throw new Error('Supplementary PNG transparency');
  })()`);
  const expectedPaths = await run(`(() => {
    chooseCharacter('剥剝攝きゃ');
    document.querySelector('[data-paper="white"]').click();
    document.getElementById('export').click();
    return Array.from('剥剝攝きゃ', c => DATA.glyphs[c].outline);
  })()`, true);
  const mixedSvg = (await readDownload('剥剝攝きゃ', 'svg')).toString('utf8');
  if (!mixedSvg.includes('width="4520"') || expectedPaths[0] === expectedPaths[1] || !expectedPaths.every(d => mixedSvg.includes('d="' + d + '"'))) {
    throw new Error('Variant outlines in JIS SVG');
  }
  await run(`document.getElementById('export-png').click()`, true);
  const mixedPng = await readDownload('剥剝攝きゃ', 'png');
  if (mixedPng.readUInt32BE(16) !== 4520 || mixedPng.readUInt32BE(20) !== 1200) throw new Error('JIS PNG dimensions');
  // Start a fresh download burst after the ten single-file export checks.
  await delay(1500);
  await run(`(() => {
    chooseCharacter('鬱木');
    document.querySelector('[data-paper="transparent"]').click();
    tone.value = '62'; tone.dispatchEvent(new Event('input'));
    if (showLetter.checked) showLetter.click();
    document.querySelector('#rows button[value="20"]').click();
    if (pngPair.checked) throw new Error('single PNG should be the default');
    pngPair.click();
    document.getElementById('export-png').click();
  })()`, true);
  const archive = await readDownload('鬱木', 'zip');
  if (archive.readUInt16LE(archive.length - 12) !== 2) throw new Error('ZIP entry count');
  const archived = new Map();
  let at = 0;
  while (archive.readUInt32LE(at) === 0x04034b50) {
    const size = archive.readUInt32LE(at + 18), length = archive.readUInt16LE(at + 26);
    const name = archive.toString('utf8', at + 30, at + 30 + length);
    const start = at + 30 + length + archive.readUInt16LE(at + 28);
    archived.set(name, archive.subarray(start, start + size));
    at = start + size;
  }
  await run(`if (showLetter.checked || tone.value !== '62' || selectedStroke !== 20) throw Error('pair changed preview'); pngPair.click();`);
  for (const [letter, label] of [[false,'文字なし'], [true,'文字あり']]) {
    await run(`if (showLetter.checked !== ${letter}) showLetter.click(); document.getElementById('export-png').click();`, true);
    const single = await readDownload('鬱木','png');
    if (!archived.get('鬱木-' + label + '.png')?.equals(single)) throw Error('PNG pair differs from single export: ' + label);
    await fs.rename(path.join(downloads,'筆順プロット-鬱木-U9B31-6728.png'),path.join(work,label + '.png'));
  }
  if (archived.get('鬱木-文字あり.png').equals(archived.get('鬱木-文字なし.png'))) throw Error('identical PNG variants');
  await run(`(async () => {
    chooseCharacter('木 木　木木木木木木');
    const xml = new DOMParser().parseFromString(await makeExportSvg(activeCharacter, false).text(), 'image/svg+xml');
    const first = xml.getElementById('字形-1'), last = xml.getElementById('字形-8');
    if (xml.documentElement.getAttribute('width') !== '8255' || xml.querySelectorAll('path').length !== 8 ||
        xml.querySelectorAll('circle').length !== 64 ||
        Math.abs(last.transform.baseVal.getItem(0).matrix.e - first.transform.baseVal.getItem(0).matrix.e - 1411) > 0.001 ||
        last.getAttribute('transform') !== xml.getElementById('始点-8-1').getAttribute('transform'))
      throw new Error('eight-letter SVG spacing or numbering');
    const bitmap = await createImageBitmap(await renderPng(makeExportSvg(activeCharacter, true)));
    if (bitmap.width !== 8255 || bitmap.height !== 1200) throw new Error('eight-letter PNG spacing');
    bitmap.close();
  })()`);
  for (const [name, width, height] of [['desktop',1280,860],['mobile',390,844]]) {
    await cdp('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: false });
    if (!await run(`document.documentElement.scrollWidth <= innerWidth`)) throw new Error(`horizontal overflow at ${name} size`);
    const screenshot = await cdp('Page.captureScreenshot', { format: 'png' });
    await fs.writeFile(path.join(work, `kana-tool-${name}.png`), Buffer.from(screenshot.data, 'base64'));
  }
  if (browserErrors.length) throw new Error(browserErrors.join('\n'));
  console.log(JSON.stringify({ ...tested, exported, pngVerified }));
} finally {
  connection?.close();
  processChrome.kill();
}

